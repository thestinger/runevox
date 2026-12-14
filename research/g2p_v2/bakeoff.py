#!/usr/bin/env python3
"""
RuneVox G2P v2 — Phase 1 Head-to-Head Architecture Bake-Off & Shared Core Utilities.

Evaluates three arbitrary-length-generalizing architectures on identical frozen splits:
  - A: LocalAttn-Transducer (bounded local self-attn + DWConv + stateless monotonic RNN-T)
  - B: ConvBiGRU-LocAttn    (DWConv + 2L BiGRU + location-aware monotonic GRU decoder)
  - C: ConvBiGRU-CTC        (dilated DWConv + 2L BiGRU + 3x frame folded-stress CTC)

All models use:
  - Exact 74-token reversible folded-stress vocabulary (44 base + 30 stressed vowels; 0 orphans)
  - Zero unbounded positional embeddings (arbitrary length 2..64+ chars)
  - Identical stem-disjoint 90/5/5 split + safe-junction synthetic compound augmentation
  - Evaluation on:
      1) val_stem_disjoint (ALL + LONG>=12)  [primary OOV headline metric]
      2) val_ultralong_compounds (24..60 chars from unseen test words only)
      3) real-world tech/medical OOV probes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import struct
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]


def default_scratch_root() -> Path:
    return Path(os.environ.get("RUNEVOX_SCRATCH", "/scratch/runevox"))


def default_lexicon_path() -> Path:
    env_lex = os.environ.get("RUNEVOX_LEXICON")
    if env_lex:
        return Path(env_lex)
    scratch = default_scratch_root()
    candidates = [
        REPO_ROOT / "data/runevox_v7/android/lexicon-v2.bin",
        scratch / "archive/legacy-data/runevox_v7/android/lexicon-v2.bin",
        REPO_ROOT / "data/mb_istft/native-performance-v160/service/assets/lexicon.bin",
        scratch / "archive/legacy-data/mb_istft/native-performance-v160/service/assets/lexicon.bin",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


# Productive affixes matching runevox-runtime/src/english/pronounce.rs + Latinate derivational suffixes
PREFIXES = (
    "counter", "electro", "micro", "multi", "super", "under", "inter", "trans",
    "hyper", "ultra", "infra", "intra", "extra", "macro", "proto", "quasi",
    "retro", "semi", "anti", "auto", "meta", "mini", "mono", "nano", "omni",
    "over", "para", "poly", "post", "pseudo", "tele", "bio", "dis", "mis",
    "non", "out", "pre", "sub", "de", "re", "un",
)
SUFFIXES = (
    "ization", "isation", "ational", "fulness", "ousness", "iveness", "ability",
    "ibility", "ication", "ically", "ation", "ition", "ative", "itive", "ingly",
    "edly", "ness", "ment", "less", "able", "ible", "ical", "ious", "eous",
    "ally", "ity", "ize", "ise", "ify", "ism", "ist", "ian", "ing", "est",
    "ous", "ive", "ful", "al", "ic", "er", "ed", "es", "ly", "s",
)

VOWELS = set("AIOWYiuæɑɔɛɜɪʊʌ")
BAD_SEAM_DIGRAPHS = {
    "th", "sh", "ch", "ph", "gh", "wh", "ng", "ck", "qu", "kn", "wr", "gn",
    "ps", "pn", "rh", "sc", "sk", "sp", "st", "tr", "dr", "ts", "dg", "dj",
}
ASCII_VOWELS = set("aeiouy")


def _is_alpha_word(key: str) -> bool:
    return len(key) >= 2 and all(("a" <= c <= "z" or "A" <= c <= "Z" or c == "'") for c in key)


def atomic_write_text(path: Path, text: str) -> None:
    """Writes UTF-8 text via a unique temp file in `path.parent` and atomically replaces `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _unpack6(buf: bytes, count: int) -> list[int]:
    expected_bytes = (count * 6 + 7) // 8
    if len(buf) != expected_bytes:
        raise ValueError(
            f"invalid 6-bit packed phone length: got {len(buf)} bytes, expected {expected_bytes} for {count} phones"
        )
    out: list[int] = []
    acc = 0
    bits = 0
    for byte in buf:
        acc |= byte << bits
        bits += 8
        while bits >= 6 and len(out) < count:
            out.append(acc & 0x3F)
            acc >>= 6
            bits -= 6
    if len(out) != count:
        raise ValueError(f"truncated 6-bit packed phone stream: got {len(out)}, expected {count}")
    if acc != 0:
        raise ValueError("nonzero padding bits in 6-bit packed phone stream")
    return out


def _take_bytes(buf: bytes, pos: int, n: int, label: str) -> tuple[bytes, int]:
    end = pos + n
    if n < 0 or end > len(buf):
        raise ValueError(f"truncated {label}: need {n} bytes at offset {pos}, len={len(buf)}")
    return buf[pos:end], end


def _read_u8(buf: bytes, pos: int, label: str) -> tuple[int, int]:
    if pos >= len(buf):
        raise ValueError(f"truncated {label} at offset {pos}, len={len(buf)}")
    return buf[pos], pos + 1


def _read_u16(buf: bytes, pos: int, label: str) -> tuple[int, int]:
    raw, end = _take_bytes(buf, pos, 2, label)
    return struct.unpack("<H", raw)[0], end


def _validate_offsets(offsets: tuple[int, ...], payload_len: int, label: str) -> None:
    if not offsets or offsets[0] != 0 or offsets[-1] != payload_len:
        raise ValueError(
            f"invalid {label} offset table: first={offsets[0] if offsets else None}, "
            f"last={offsets[-1] if offsets else None}, payload_len={payload_len}"
        )
    for i in range(len(offsets) - 1):
        if offsets[i] > offsets[i + 1]:
            raise ValueError(f"non-monotonic {label} offsets at index {i}: {offsets[i]} > {offsets[i + 1]}")


def _read_goslex1(data: bytes) -> list[tuple[str, str]]:
    if len(data) < 12:
        raise ValueError("truncated GOSLEX1 header")
    n = struct.unpack_from("<I", data, 8)[0]
    entries_start = 12 + (n + 1) * 4
    if entries_start > len(data):
        raise ValueError("truncated GOSLEX1 offset table")
    offsets = struct.unpack_from(f"<{n + 1}I", data, 12)
    _validate_offsets(offsets, len(data) - entries_start, "GOSLEX1")
    seen: dict[str, str] = {}
    for i in range(n):
        e = data[entries_start + offsets[i] : entries_start + offsets[i + 1]]
        klen, pos = _read_u16(e, 0, "GOSLEX1 key length")
        key_bytes, pos = _take_bytes(e, pos, klen, "GOSLEX1 key")
        key = key_bytes.decode("utf-8")
        vtype, pos = _read_u8(e, pos, "GOSLEX1 value kind")
        ipa = None
        if vtype == 0:
            vlen, pos = _read_u16(e, pos, "GOSLEX1 value length")
            val_bytes, pos = _take_bytes(e, pos, vlen, "GOSLEX1 value")
            ipa = val_bytes.decode("utf-8")
        elif vtype == 1:
            cnt, pos = _read_u16(e, pos, "GOSLEX1 POS count")
            for _ in range(cnt):
                oklen, pos = _read_u16(e, pos, "GOSLEX1 POS key length")
                okey_bytes, pos = _take_bytes(e, pos, oklen, "GOSLEX1 POS key")
                okey = okey_bytes.decode("utf-8")
                otype, pos = _read_u8(e, pos, "GOSLEX1 POS option kind")
                if otype == 0:
                    pass
                elif otype == 1:
                    ovlen, pos = _read_u16(e, pos, "GOSLEX1 POS value length")
                    oval_bytes, pos = _take_bytes(e, pos, ovlen, "GOSLEX1 POS value")
                    oval = oval_bytes.decode("utf-8")
                    if okey == "DEFAULT":
                        ipa = oval
                else:
                    raise ValueError(f"invalid GOSLEX1 POS option kind {otype} in entry {i}")
        else:
            raise ValueError(f"invalid GOSLEX1 value kind {vtype} in entry {i}")
        if pos != len(e):
            raise ValueError(f"trailing bytes in GOSLEX1 entry {i}: consumed {pos}, len={len(e)}")
        if ipa and _is_alpha_word(key):
            lk = key.lower()
            if lk not in seen:
                seen[lk] = ipa
    return list(seen.items())


def _read_goslex2(data: bytes) -> list[tuple[str, str]]:
    if len(data) < 16:
        raise ValueError("truncated GOSLEX2 header")
    entry_count, block_size, phone_count, pos_count = struct.unpack_from("<IHBB", data, 8)
    if entry_count == 0 or entry_count > 1_000_000:
        raise ValueError(f"invalid GOSLEX2 entry_count: {entry_count}")
    if block_size == 0 or block_size > 256:
        raise ValueError(f"invalid GOSLEX2 block_size: {block_size}")
    if phone_count == 0 or phone_count > 64:
        raise ValueError(f"invalid GOSLEX2 phone_count: {phone_count}")
    if pos_count > 127:
        raise ValueError(f"invalid GOSLEX2 pos_count: {pos_count}")
    pos = 16
    phone_alphabet: list[str] = []
    for _ in range(phone_count):
        clen, pos = _read_u8(data, pos, "GOSLEX2 phone length")
        if clen == 0 or clen > 4:
            raise ValueError(f"invalid GOSLEX2 phone symbol length: {clen}")
        p_bytes, pos = _take_bytes(data, pos, clen, "GOSLEX2 phone symbol")
        ch = p_bytes.decode("utf-8")
        if len(ch) != 1:
            raise ValueError(f"GOSLEX2 phone entry must be one scalar char, got {ch!r}")
        if phone_alphabet and ch <= phone_alphabet[-1]:
            raise ValueError("GOSLEX2 phone alphabet must be strictly sorted and unique")
        phone_alphabet.append(ch)
    pos_tags: list[str] = []
    for _ in range(pos_count):
        tlen, pos = _read_u8(data, pos, "GOSLEX2 POS tag length")
        if tlen == 0 or tlen > 32:
            raise ValueError(f"invalid GOSLEX2 POS tag length: {tlen}")
        t_bytes, pos = _take_bytes(data, pos, tlen, "GOSLEX2 POS tag")
        tag_str = t_bytes.decode("utf-8")
        if pos_tags and tag_str <= pos_tags[-1]:
            raise ValueError("GOSLEX2 POS table must be strictly sorted and unique")
        pos_tags.append(tag_str)
    default_pos_id = pos_tags.index("DEFAULT") if "DEFAULT" in pos_tags else -1

    block_count = (entry_count + block_size - 1) // block_size
    blocks_start = pos + (block_count + 1) * 4
    if blocks_start > len(data):
        raise ValueError("truncated GOSLEX2 block offset table")
    offsets = struct.unpack_from(f"<{block_count + 1}I", data, pos)
    _validate_offsets(offsets, len(data) - blocks_start, "GOSLEX2")

    def decode_phones(ids: list[int]) -> str:
        chars: list[str] = []
        for pid in ids:
            if pid >= phone_count:
                raise ValueError(f"GOSLEX2 phone id {pid} out of range (phone_count={phone_count})")
            chars.append(phone_alphabet[pid])
        return "".join(chars)

    seen: dict[str, str] = {}
    prev_global_key: bytes | None = None
    for bi in range(block_count):
        blk = data[blocks_start + offsets[bi] : blocks_start + offsets[bi + 1]]
        cnt = min(block_size, entry_count - bi * block_size)
        cur = 0
        key_bytes = b""
        prev_phones: list[int] = []
        for j in range(cnt):
            if j == 0:
                klen, cur = _read_u8(blk, cur, "GOSLEX2 first key length")
                key_bytes, cur = _take_bytes(blk, cur, klen, "GOSLEX2 first key")
            else:
                hdr, cur = _read_u8(blk, cur, "GOSLEX2 key header")
                if hdr == 0xFF:
                    lcp, cur = _read_u8(blk, cur, "GOSLEX2 key lcp")
                    suf, cur = _read_u8(blk, cur, "GOSLEX2 key suffix len")
                else:
                    lcp, suf = hdr >> 4, hdr & 0x0F
                if lcp > len(key_bytes):
                    raise ValueError(
                        f"GOSLEX2 key prefix len {lcp} exceeds previous key len {len(key_bytes)} (block {bi}, entry {j})"
                    )
                suf_bytes, cur = _take_bytes(blk, cur, suf, "GOSLEX2 key suffix")
                key_bytes = key_bytes[:lcp] + suf_bytes
            if not key_bytes or len(key_bytes) > 255:
                raise ValueError(f"invalid GOSLEX2 key length {len(key_bytes)} (block {bi}, entry {j})")
            if prev_global_key is not None and key_bytes <= prev_global_key:
                raise ValueError(
                    f"GOSLEX2 keys must be strictly sorted by UTF-8 bytes (block {bi}, entry {j})"
                )
            prev_global_key = key_bytes
            key = key_bytes.decode("utf-8")

            tag, cur = _read_u8(blk, cur, "GOSLEX2 value tag")
            ipa: str | None = None
            if (tag & 0x80) == 0:
                if tag == 0x7F:
                    vlcp, cur = _read_u8(blk, cur, "GOSLEX2 value lcp")
                    vsuf, cur = _read_u8(blk, cur, "GOSLEX2 value suffix len")
                else:
                    vlcp, vsuf = (tag >> 4) & 0x07, tag & 0x0F
                if vlcp > len(prev_phones):
                    raise ValueError(
                        f"GOSLEX2 value prefix len {vlcp} exceeds previous phone len {len(prev_phones)} (block {bi}, entry {j})"
                    )
                if vlcp + vsuf > 254:
                    raise ValueError(
                        f"GOSLEX2 phone length {vlcp + vsuf} exceeds maximum 254 (block {bi}, entry {j})"
                    )
                nbytes = (vsuf * 6 + 7) // 8
                packed, cur = _take_bytes(blk, cur, nbytes, "GOSLEX2 packed phones")
                suf_ids = _unpack6(packed, vsuf)
                prev_phones = prev_phones[:vlcp] + suf_ids
                ipa = decode_phones(prev_phones)
            else:
                opt_count = tag & 0x7F
                if opt_count == 0:
                    raise ValueError(f"empty GOSLEX2 POS map (block {bi}, entry {j})")
                seen_pos_ids: set[int] = set()
                next_default: list[int] = []
                for _ in range(opt_count):
                    pos_id, cur = _read_u8(blk, cur, "GOSLEX2 POS id")
                    if pos_id >= pos_count:
                        raise ValueError(f"GOSLEX2 POS id {pos_id} out of range (pos_count={pos_count})")
                    if pos_id in seen_pos_ids:
                        raise ValueError(f"duplicate GOSLEX2 POS id {pos_id} (block {bi}, entry {j})")
                    seen_pos_ids.add(pos_id)
                    olen, cur = _read_u8(blk, cur, "GOSLEX2 POS phone len")
                    if olen != 0xFF:
                        if olen > 254:
                            raise ValueError(
                                f"GOSLEX2 POS phone length {olen} exceeds maximum 254 (block {bi}, entry {j})"
                            )
                        nbytes = (olen * 6 + 7) // 8
                        packed, cur = _take_bytes(blk, cur, nbytes, "GOSLEX2 POS packed phones")
                        ids = _unpack6(packed, olen)
                        decoded = decode_phones(ids)
                        if pos_id == default_pos_id:
                            next_default = ids
                            ipa = decoded
                prev_phones = next_default

            if ipa and _is_alpha_word(key):
                lk = key.lower()
                if lk not in seen:
                    seen[lk] = ipa
        if cur != len(blk):
            raise ValueError(f"trailing bytes in GOSLEX2 block {bi}: consumed {cur}, len={len(blk)}")
    return list(seen.items())


def _read_json_lexicon(data: bytes) -> list[tuple[str, str]]:
    obj = json.loads(data.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("JSON lexicon root must be an object")
    seen: dict[str, str] = {}
    # Sort keys by UTF-8 byte order to match GOSLEX1/GOSLEX2 canonical key order exactly.
    for key in sorted(obj, key=lambda s: s.encode("utf-8")):
        val = obj[key]
        ipa: str | None = None
        if isinstance(val, str):
            ipa = val
        elif isinstance(val, dict):
            default_val = val.get("DEFAULT")
            if isinstance(default_val, str):
                ipa = default_val
        if ipa and _is_alpha_word(key):
            lk = key.lower()
            if lk not in seen:
                seen[lk] = ipa
    return list(seen.items())


def read_lexicon(path: Path | str) -> list[tuple[str, str]]:
    """Reads `(word, ipa)` training pairs from `GOSLEX2\\0`, `GOSLEX1\\0`, or Misaki JSON."""
    data = Path(path).read_bytes()
    if data.startswith(b"GOSLEX2\0"):
        return _read_goslex2(data)
    if data.startswith(b"GOSLEX1\0"):
        return _read_goslex1(data)
    return _read_json_lexicon(data)


def fold_ipa(ipa: str) -> list[str]:
    out = []
    i = 0
    n = len(ipa)
    while i < n:
        if ipa[i] in ("ˈ", "ˌ"):
            assert i + 1 < n and ipa[i + 1] not in ("ˈ", "ˌ"), f"orphan stress in {ipa}"
            out.append(ipa[i : i + 2])
            i += 2
        else:
            out.append(ipa[i])
            i += 1
    return out


def unfold_ipa(tokens: list[str]) -> str:
    return "".join(tokens)


def strip_stress(ipa: str) -> str:
    return ipa.replace("ˈ", "").replace("ˌ", "")


def edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ca = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ca == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def canonical_stem(word: str) -> str:
    w = word.replace("'s", "").replace("'", "")
    changed = True
    while changed and len(w) >= 6:
        changed = False
        for p in PREFIXES:
            if w.startswith(p) and len(w) - len(p) >= 4:
                w = w[len(p) :]
                changed = True
                break
        for s in SUFFIXES:
            if w.endswith(s) and len(w) - len(s) >= 4:
                stem = w[: -len(s)]
                if len(stem) >= 4 and stem[-1] == stem[-2]:
                    stem = stem[:-1]
                w = stem
                changed = True
                break
    return w


def _pairs_fingerprint(pairs: list[tuple[str, str]]) -> str:
    h = hashlib.sha256()
    for w, ipa in sorted(pairs):
        h.update(w.encode("utf-8"))
        h.update(b"\t")
        h.update(ipa.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def build_splits(pairs: list[tuple[str, str]], out_dir: Path, seed: int = 42):
    out_dir.mkdir(parents=True, exist_ok=True)
    split_file = out_dir / "splits_v1.json"
    expected_fp = _pairs_fingerprint(pairs)
    if split_file.exists():
        cached = json.loads(split_file.read_text(encoding="utf-8"))
        meta = cached.get("meta")
        if isinstance(meta, dict):
            if meta.get("pairs_sha256") != expected_fp or meta.get("seed") != seed:
                raise ValueError(
                    f"Cached {split_file} does not match supplied lexicon/seed "
                    f"(cached seed={meta.get('seed')}, requested seed={seed}); "
                    "use a fresh --out directory or remove the stale splits_v1.json"
                )
        else:
            cached_pairs = [
                (w, ipa)
                for key in ("sd_train", "sd_dev", "sd_test")
                for w, ipa in cached.get(key, [])
            ]
            if _pairs_fingerprint(cached_pairs) != expected_fp:
                raise ValueError(
                    f"Cached {split_file} does not match supplied lexicon; "
                    "use a fresh --out directory or remove the stale splits_v1.json"
                )
        return cached

    rng = random.Random(seed)
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    rand_val = shuffled[:3000]
    rand_train = shuffled[3000:]

    # Stem-disjoint 90/5/5 split (stratified by max word length in family)
    families = defaultdict(list)
    for w, ipa in pairs:
        families[canonical_stem(w)].append((w, ipa))

    fam_list = list(families.values())
    rng2 = random.Random(seed + 1)
    rng2.shuffle(fam_list)

    long_fams = [f for f in fam_list if any(len(w) >= 12 for w, _ in f)]
    short_fams = [f for f in fam_list if not any(len(w) >= 12 for w, _ in f)]

    def split_fams(fams):
        n = len(fams)
        n_test = max(1, int(n * 0.05))
        n_dev = max(1, int(n * 0.05))
        return (
            [x for f in fams[n_test + n_dev :] for x in f],
            [x for f in fams[n_test : n_test + n_dev] for x in f],
            [x for f in fams[:n_test] for x in f],
        )

    tr_l, dv_l, ts_l = split_fams(long_fams)
    tr_s, dv_s, ts_s = split_fams(short_fams)
    sd_train = tr_l + tr_s
    sd_dev = dv_l + dv_s
    sd_test = ts_l + ts_s

    # Synthetic ultra-long safe-junction compounds (24..60 chars) built ONLY from sd_test
    ultralong = make_safe_compounds(sd_test, count=500, min_len=24, max_len=60, seed=seed + 99)

    data = {
        "meta": {"pairs_sha256": expected_fp, "seed": seed},
        "rand_train": rand_train,
        "rand_val": rand_val,
        "sd_train": sd_train,
        "sd_dev": sd_dev,
        "sd_test": sd_test,
        "ultralong_test": ultralong,
    }
    atomic_write_text(split_file, json.dumps(data))
    return data


def is_safe_left(w: str) -> bool:
    if len(w) < 4 or "'" in w:
        return False
    if w[-1] in ASCII_VOWELS or w[-1] in ("t", "d"):
        return False
    return True


def is_safe_right(w: str) -> bool:
    if len(w) < 4 or "'" in w:
        return False
    if w[0] in ASCII_VOWELS:
        return False
    return True


def demote_primary(ipa: str) -> str:
    return ipa.replace("ˈ", "ˌ")


def make_safe_compounds(
    pool: list[tuple[str, str]], count: int, min_len: int, max_len: int, seed: int
) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    lefts = [(w, p) for w, p in pool if is_safe_left(w) and "ˈ" in p]
    rights = [(w, p) for w, p in pool if is_safe_right(w) and "ˈ" in p]
    mids = [(w, p) for w, p in pool if is_safe_left(w) and is_safe_right(w) and "ˈ" in p]
    out = []
    tries = 0
    while len(out) < count and tries < count * 40:
        tries += 1
        k = 2 if rng.random() < 0.45 else 3
        parts = [rng.choice(lefts)]
        if k == 3:
            parts.append(rng.choice(mids))
        parts.append(rng.choice(rights))
        ok = True
        for a, b in zip(parts, parts[1:]):
            seam = a[0][-1] + b[0][0]
            if seam in BAD_SEAM_DIGRAPHS or a[0][-1] == b[0][0]:
                ok = False
                break
        if not ok:
            continue
        w = "".join(x[0] for x in parts)
        if not (min_len <= len(w) <= max_len):
            continue
        p = parts[0][1] + "".join(demote_primary(x[1]) for x in parts[1:])
        out.append((w, p))
    return out


class Vocab:
    def __init__(self, pairs: list[tuple[str, str]]):
        self.src_chars = sorted({c for w, _ in pairs for c in w})
        self.src_itos = ["<pad>", "^", "$"] + self.src_chars
        self.src_stoi = {c: i for i, c in enumerate(self.src_itos)}

        folded = sorted({tok for _, p in pairs for tok in fold_ipa(p)})
        self.tgt_itos = ["<blk>"] + folded
        self.tgt_stoi = {t: i for i, t in enumerate(self.tgt_itos)}
        self.blank_id = 0
        self.n_ipa = len(self.tgt_itos)  # 75 (0=blank, 1..74=ipa)
        self.bos_id = self.n_ipa
        self.eos_id = self.n_ipa + 1
        self.primary_ids = {i for i, t in enumerate(self.tgt_itos) if t.startswith("ˈ")}

    @classmethod
    def from_itos(cls, src_itos: list[str], tgt_itos: list[str]) -> Vocab:
        v = cls.__new__(cls)
        v.src_itos = list(src_itos)
        v.src_chars = v.src_itos[3:]
        v.src_stoi = {c: i for i, c in enumerate(v.src_itos)}
        v.tgt_itos = list(tgt_itos)
        v.tgt_stoi = {t: i for i, t in enumerate(v.tgt_itos)}
        v.blank_id = 0
        v.n_ipa = len(v.tgt_itos)
        v.bos_id = v.n_ipa
        v.eos_id = v.n_ipa + 1
        v.primary_ids = {i for i, t in enumerate(v.tgt_itos) if t.startswith("ˈ")}
        return v

    def enc_src(self, w: str) -> list[int]:
        return [1] + [self.src_stoi[c] for c in w if c in self.src_stoi] + [2]

    def enc_tgt_folded(self, ipa: str) -> list[int]:
        return [self.tgt_stoi[t] for t in fold_ipa(ipa)]

    def dec_tgt(self, ids: list[int]) -> str:
        return "".join(self.tgt_itos[i] for i in ids if 1 <= i < self.n_ipa)


# ==============================================================================
# Pure PyTorch FP32 Vectorized Diagonal-Parallel RNN-T Loss (works on CUDA + CPU)
# ==============================================================================
def rnnt_loss_pytorch(
    log_probs: torch.Tensor,  # [B, T, U+1, V] float32 log_softmax
    targets: torch.Tensor,    # [B, U] long (1..V-1, padded with 0)
    enc_lens: torch.Tensor,   # [B] long
    tgt_lens: torch.Tensor,   # [B] long
    blank: int = 0,
) -> torch.Tensor:
    B, T, Up1, _ = log_probs.shape
    U = Up1 - 1
    device = log_probs.device

    blank_lp = log_probs[:, :, :, blank]
    safe_tgt = targets.clamp(min=0).unsqueeze(1).expand(B, T, U)
    emit_lp = log_probs[:, :, :U, :].gather(dim=-1, index=safe_tgt.unsqueeze(-1)).squeeze(-1)

    neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)
    batch_idx = torch.arange(B, device=device).unsqueeze(1)
    prev_d = torch.full((B, Up1), -1e9, device=device, dtype=torch.float32)
    prev_d[:, 0] = 0.0
    final_ll = torch.zeros(B, device=device, dtype=torch.float32)
    end_d = (enc_lens - 1) + tgt_lens

    for d in range(1, T + U):
        u_lo = max(0, d - T + 1)
        u_hi = min(U, d)
        us = torch.arange(u_lo, u_hi + 1, device=device)
        ts = d - us

        t_prev = ts - 1
        valid_b = t_prev >= 0
        t_prev_c = t_prev.clamp(min=0)
        lp_b = prev_d[:, us] + blank_lp[batch_idx, t_prev_c.unsqueeze(0), us.unsqueeze(0)]
        lp_b = torch.where(valid_b.unsqueeze(0), lp_b, neg_inf)

        u_prev = us - 1
        valid_e = u_prev >= 0
        u_prev_c = u_prev.clamp(min=0)
        lp_e = prev_d[:, u_prev_c] + emit_lp[batch_idx, ts.unsqueeze(0), u_prev_c.unsqueeze(0)]
        lp_e = torch.where(valid_e.unsqueeze(0), lp_e, neg_inf)

        cur_vals = torch.logaddexp(lp_b, lp_e)
        cur_d = torch.full((B, Up1), -1e9, device=device, dtype=torch.float32)
        cur_d[:, us] = cur_vals
        prev_d = cur_d

        hit = end_d == d
        if hit.any():
            b_hit = hit.nonzero(as_tuple=False).squeeze(-1)
            t_end = enc_lens[b_hit] - 1
            u_end = tgt_lens[b_hit]
            final_ll[b_hit] = prev_d[b_hit, u_end] + blank_lp[b_hit, t_end, u_end]

    return (-final_ll / tgt_lens.clamp(min=1).float()).mean()


# ==============================================================================
# Shared Building Blocks
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def edge_distance_ids(lengths: torch.Tensor, max_len: int, cap: int, device: torch.device):
    pos = torch.arange(max_len, device=device).unsqueeze(0)  # [1, T]
    left = pos.clamp(max=cap).expand(lengths.size(0), max_len)
    right = (lengths.unsqueeze(1) - 1 - pos).clamp(min=0, max=cap)
    return left, right


# ==============================================================================
# Candidate A: Local-Attention + DWConv Encoder + Stateless Monotonic Transducer
# ==============================================================================
class LocalAttnBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, window: int, ff: int, dropout: float):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.window = window
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 2 * window + 1))
        self.drop = nn.Dropout(dropout)

        self.norm_conv = RMSNorm(d)
        self.dwconv = nn.Conv1d(d, d, kernel_size=5, padding=2, groups=d)
        self.pwconv = nn.Linear(d, d)

        self.norm2 = RMSNorm(d)
        self.ff1 = nn.Linear(d, ff)
        self.ff2 = nn.Linear(ff, d)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.hd)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5)

        idx = torch.arange(T, device=x.device)
        rel = idx.unsqueeze(0) - idx.unsqueeze(1)
        in_win = rel.abs() <= self.window
        rel_idx = rel.clamp(-self.window, self.window) + self.window
        bias = self.rel_bias[:, rel_idx]
        scores = scores + bias.unsqueeze(0)
        scores = scores.masked_fill(~in_win.unsqueeze(0).unsqueeze(0), -1e4)
        scores = scores.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), -1e4)
        attn = self.drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.out_proj(ctx))

        h = self.norm_conv(x).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        hc = self.dwconv(h.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(self.pwconv(F.silu(hc)))

        h = self.norm2(x)
        x = x + self.drop(self.ff2(F.silu(self.ff1(h))))
        return x


class LocalAttnTransducer(nn.Module):
    def __init__(self, vocab: Vocab, d=160, n_heads=5, n_layers=4, window=8, ff=480, edge_cap=6, dropout=0.12):
        super().__init__()
        self.vocab = vocab
        self.edge_cap = edge_cap
        self.src_emb = nn.Embedding(len(vocab.src_itos), d, padding_idx=0)
        self.left_emb = nn.Embedding(edge_cap + 1, d)
        self.right_emb = nn.Embedding(edge_cap + 1, d)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([LocalAttnBlock(d, n_heads, window, ff, dropout) for _ in range(n_layers)])
        self.enc_norm = RMSNorm(d)

        self.enc_proj = nn.Linear(d, d)
        self.p1_emb = nn.Embedding(vocab.n_ipa + 1, d)
        self.p2_emb = nn.Embedding(vocab.n_ipa + 1, d)
        self.pf_emb = nn.Embedding(2, d)
        self.joint_out = nn.Linear(d, vocab.n_ipa)
        self.ctc_aux = nn.Linear(d, 2 * vocab.n_ipa)

    def encode(self, src: torch.Tensor, src_lens: torch.Tensor) -> torch.Tensor:
        _, T = src.shape
        pad_mask = src == 0
        l_id, r_id = edge_distance_ids(src_lens, T, self.edge_cap, src.device)
        x = self.emb_drop(self.src_emb(src) + self.left_emb(l_id) + self.right_emb(r_id))
        for blk in self.blocks:
            x = blk(x, pad_mask)
        return self.enc_norm(x)

    def forward_loss(self, src, src_lens, tgt, tgt_lens):
        with torch.amp.autocast(src.device.type, dtype=torch.bfloat16, enabled=(src.device.type == "cuda")):
            enc = self.encode(src, src_lens)
            B, T, _ = enc.shape
            U = tgt.shape[1]
            bos = torch.full((B, 1), self.vocab.n_ipa, dtype=torch.long, device=src.device)
            p1 = torch.cat([bos, tgt], dim=1)
            p2 = torch.cat([bos, bos, tgt[:, :-1]], dim=1) if U > 0 else bos
            is_prim = torch.zeros_like(tgt, dtype=torch.long)
            for pid in self.vocab.primary_ids:
                is_prim = is_prim | (tgt == pid).long()
            cum_prim = torch.cat(
                [torch.zeros((B, 1), dtype=torch.long, device=src.device), is_prim.cumsum(dim=1)], dim=1
            ).clamp(max=1)
            pred_h = self.p1_emb(p1) + self.p2_emb(p2) + self.pf_emb(cum_prim)
            enc_h = self.enc_proj(enc)
            joint = torch.tanh(enc_h.unsqueeze(2) + pred_h.unsqueeze(1))
            logits = self.joint_out(joint)
            ctc_logits = self.ctc_aux(enc).view(B, T * 2, self.vocab.n_ipa)

        log_probs = F.log_softmax(logits.float(), dim=-1)
        rnnt_l = rnnt_loss_pytorch(log_probs, tgt, src_lens, tgt_lens, blank=0)
        ctc_lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
        ctc_l = F.ctc_loss(ctc_lp, tgt, src_lens * 2, tgt_lens, blank=0, zero_infinity=True)
        return rnnt_l + 0.2 * ctc_l

    @torch.no_grad()
    def decode_greedy(self, src: torch.Tensor, src_lens: torch.Tensor, max_per_frame: int = 3):
        enc = self.encode(src, src_lens)
        enc_h = self.enc_proj(enc).float()
        B = src.shape[0]
        p1_w, p2_w, pf_w = self.p1_emb.weight.float(), self.p2_emb.weight.float(), self.pf_emb.weight.float()
        out_w, out_b = self.joint_out.weight.float(), self.joint_out.bias.float()
        bos = self.vocab.n_ipa
        results = []
        for b in range(B):
            T = int(src_lens[b].item())
            a, prev_a, f = bos, bos, 0
            hyps = []
            max_tot = 2 * T + 4
            for t in range(T):
                et = enc_h[b, t]
                for _ in range(max_per_frame):
                    if len(hyps) >= max_tot:
                        break
                    j = torch.tanh(et + p1_w[a] + p2_w[prev_a] + pf_w[f])
                    nid = int((j @ out_w.t() + out_b).argmax().item())
                    if nid == 0:
                        break
                    hyps.append(nid)
                    prev_a, a = a, nid
                    if nid in self.vocab.primary_ids:
                        f = 1
            results.append(self.vocab.dec_tgt(hyps))
        return results

    @torch.no_grad()
    def decode_beam(self, src: torch.Tensor, src_lens: torch.Tensor, beam_size: int = 4, max_per_frame: int = 3):
        enc = self.encode(src, src_lens)
        enc_h = self.enc_proj(enc).float().cpu()
        B = src.shape[0]
        p1_w = self.p1_emb.weight.float().cpu()
        p2_w = self.p2_emb.weight.float().cpu()
        pf_w = self.pf_emb.weight.float().cpu()
        out_wt = self.joint_out.weight.float().cpu().t().contiguous()
        out_b = self.joint_out.bias.float().cpu()
        bos = self.vocab.n_ipa
        results = []
        for b in range(B):
            T = int(src_lens[b].item())
            beams = [(0.0, (), bos, bos, 0)]
            for t in range(T):
                et = enc_h[b, t]
                finished_frame = {}
                active = beams
                for step in range(max_per_frame + 1):
                    if not active:
                        break
                    next_active = {}
                    a_idx = [x[2] for x in active]
                    p_idx = [x[3] for x in active]
                    f_idx = [x[4] for x in active]
                    j = torch.tanh(et.unsqueeze(0) + p1_w[a_idx] + p2_w[p_idx] + pf_w[f_idx])
                    lps = F.log_softmax(j @ out_wt + out_b, dim=-1)
                    topk_lp, topk_id = lps.topk(min(beam_size + 1, self.vocab.n_ipa), dim=-1)
                    topk_lp, topk_id, blk_lp = topk_lp.tolist(), topk_id.tolist(), lps[:, 0].tolist()
                    for idx_b, (sc, toks, a, pa, f) in enumerate(active):
                        sc_blk = sc + blk_lp[idx_b]
                        key = (toks, a, pa, f)
                        if key not in finished_frame or sc_blk > finished_frame[key][0]:
                            finished_frame[key] = (sc_blk, toks, a, pa, f)
                        if step < max_per_frame:
                            for lp, nid in zip(topk_lp[idx_b], topk_id[idx_b]):
                                if nid == 0:
                                    continue
                                n_sc = sc + lp
                                if nid in self.vocab.primary_ids and f == 1:
                                    n_sc -= 1.2
                                nf = 1 if (f == 1 or nid in self.vocab.primary_ids) else 0
                                ntoks = toks + (nid,)
                                nkey = (ntoks, nid, a, nf)
                                if nkey not in next_active or n_sc > next_active[nkey][0]:
                                    next_active[nkey] = (n_sc, ntoks, nid, a, nf)
                    active = sorted(next_active.values(), key=lambda x: -x[0])[:beam_size]
                merged = {}
                for sc, toks, a, pa, f in finished_frame.values():
                    if toks not in merged:
                        merged[toks] = (sc, toks, a, pa, f)
                    else:
                        old_sc = merged[toks][0]
                        m = max(old_sc, sc)
                        new_sc = m + math.log(math.exp(old_sc - m) + math.exp(sc - m))
                        merged[toks] = (new_sc, toks, a, pa, f)
                beams = sorted(merged.values(), key=lambda x: -x[0])[:beam_size]
            best = max(beams, key=lambda x: x[0] - (1.0 if x[4] == 0 and len(x[1]) >= 2 else 0.0))
            results.append(self.vocab.dec_tgt(list(best[1])))
        return results


# ==============================================================================
# Candidate B: Conv + BiGRU Encoder + Location-Aware Monotonic GRU Decoder
# ==============================================================================
class ConvBiGRULocAttn(nn.Module):
    def __init__(self, vocab: Vocab, emb_d=128, enc_h=128, dec_h=224, edge_cap=8, dropout=0.18):
        super().__init__()
        self.vocab = vocab
        self.edge_cap = edge_cap
        self.enc_out = enc_h * 2
        self.dec_h = dec_h

        self.src_emb = nn.Embedding(len(vocab.src_itos), emb_d, padding_idx=0)
        self.left_emb = nn.Embedding(edge_cap + 1, emb_d)
        self.right_emb = nn.Embedding(edge_cap + 1, emb_d)
        self.emb_norm = RMSNorm(emb_d)
        self.emb_drop = nn.Dropout(0.1)

        self.dw1 = nn.Conv1d(emb_d, emb_d, kernel_size=5, padding=2, groups=emb_d)
        self.pw1 = nn.Linear(emb_d, emb_d)
        self.cn1 = RMSNorm(emb_d)
        self.dw2 = nn.Conv1d(emb_d, emb_d, kernel_size=3, padding=1, groups=emb_d)
        self.pw2 = nn.Linear(emb_d, emb_d)
        self.cn2 = RMSNorm(emb_d)

        self.bigru = nn.GRU(emb_d, enc_h, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.enc_norm = RMSNorm(self.enc_out)

        self.init_proj = nn.Linear(self.enc_out, dec_h)
        self.tgt_emb = nn.Embedding(vocab.n_ipa + 2, 96)
        self.ctx_in_proj = nn.Linear(self.enc_out, 96)
        self.dec_drop = nn.Dropout(0.15)
        self.dec_gru = nn.GRUCell(192, dec_h)

        attn_d = 128
        self.att_enc = nn.Linear(self.enc_out, attn_d, bias=False)
        self.att_dec = nn.Linear(dec_h, attn_d, bias=False)
        self.att_loc_conv = nn.Conv1d(2, 32, kernel_size=7, padding=3, bias=False)
        self.att_loc_proj = nn.Linear(32, attn_d, bias=False)
        self.att_v = nn.Linear(attn_d, 1, bias=False)

        self.out_proj = nn.Linear(dec_h + self.enc_out, vocab.n_ipa + 2)
        self.ctc_aux = nn.Linear(self.enc_out, 2 * vocab.n_ipa)

    def encode(self, src: torch.Tensor, src_lens: torch.Tensor):
        _, T = src.shape
        pad_mask = src == 0
        l_id, r_id = edge_distance_ids(src_lens, T, self.edge_cap, src.device)
        x = self.emb_drop(self.emb_norm(self.src_emb(src) + self.left_emb(l_id) + self.right_emb(r_id)))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = x + self.pw1(F.gelu(self.dw1(self.cn1(x).transpose(1, 2)).transpose(1, 2)))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = x + self.pw2(F.gelu(self.dw2(self.cn2(x).transpose(1, 2)).transpose(1, 2)))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        packed = nn.utils.rnn.pack_padded_sequence(x, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        out_p, h_n = self.bigru(packed)
        enc, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=T)
        enc = self.enc_norm(enc)
        init_h = torch.tanh(self.init_proj(torch.cat([h_n[-2], h_n[-1]], dim=-1)))
        return enc, init_h

    def attend(self, h, enc, enc_proj, prev_w, cum_w, pad_mask, win_start=None):
        loc = self.att_loc_conv(torch.stack([prev_w, cum_w], dim=1)).transpose(1, 2)
        e = self.att_v(torch.tanh(enc_proj + self.att_dec(h).unsqueeze(1) + self.att_loc_proj(loc))).squeeze(-1)
        e = e.masked_fill(pad_mask, -1e4)
        if win_start is not None:
            T = enc.size(1)
            pos = torch.arange(T, device=enc.device).unsqueeze(0)
            outside = (pos < win_start.unsqueeze(1)) | (pos > (win_start + 8).unsqueeze(1))
            e = e.masked_fill(outside, -1e4)
        w = F.softmax(e, dim=-1)
        ctx = torch.bmm(w.unsqueeze(1), enc).squeeze(1)
        return ctx, w

    def forward_loss(self, src, src_lens, tgt, tgt_lens):
        B, T = src.shape
        U = tgt.shape[1]
        pad_mask = src == 0
        eos_tgt = torch.zeros((B, U + 1), dtype=torch.long, device=src.device)
        eos_tgt[:, :U] = tgt
        eos_tgt[torch.arange(B, device=src.device), tgt_lens] = self.vocab.eos_id

        with torch.amp.autocast(src.device.type, dtype=torch.bfloat16, enabled=(src.device.type == "cuda")):
            enc, h = self.encode(src, src_lens)
            enc_proj = self.att_enc(enc)
            prev_w = torch.zeros((B, T), device=src.device, dtype=enc.dtype)
            prev_w[:, 0] = 1.0
            cum_w = prev_w.clone()
            ctx = enc[:, 0, :]
            prev_tok = torch.full((B,), self.vocab.bos_id, dtype=torch.long, device=src.device)

            logits_list = []
            for u in range(U + 1):
                inp = torch.cat([self.dec_drop(self.tgt_emb(prev_tok)), self.ctx_in_proj(ctx)], dim=-1)
                h = self.dec_gru(inp, h)
                ctx, w = self.attend(h, enc, enc_proj, prev_w, cum_w, pad_mask)
                prev_w = w
                cum_w = cum_w + w
                logits_list.append(self.out_proj(torch.cat([h, ctx], dim=-1)))
                prev_tok = eos_tgt[:, u]

            logits = torch.stack(logits_list, dim=1)
            ctc_logits = self.ctc_aux(enc).view(B, T * 2, self.vocab.n_ipa)

        ce = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            eos_tgt.reshape(-1),
            ignore_index=0,
            label_smoothing=0.05,
        )
        ctc_lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
        ctc_l = F.ctc_loss(ctc_lp, tgt, src_lens * 2, tgt_lens, blank=0, zero_infinity=True)
        return ce + 0.25 * ctc_l

    @torch.no_grad()
    def decode_greedy(self, src: torch.Tensor, src_lens: torch.Tensor, monotonic_window: bool = True):
        B, T = src.shape
        pad_mask = src == 0
        enc, h = self.encode(src, src_lens)
        enc_proj = self.att_enc(enc)
        prev_w = torch.zeros((B, T), device=src.device, dtype=enc.dtype)
        prev_w[:, 0] = 1.0
        cum_w = prev_w.clone()
        ctx = enc[:, 0, :]
        prev_tok = torch.full((B,), self.vocab.bos_id, dtype=torch.long, device=src.device)
        win_start = torch.zeros(B, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        out_seqs: list[list[int]] = [[] for _ in range(B)]
        max_steps = 2 * T + 10

        for _ in range(max_steps):
            inp = torch.cat([self.tgt_emb(prev_tok), self.ctx_in_proj(ctx)], dim=-1)
            h = self.dec_gru(inp, h)
            ctx, w = self.attend(
                h, enc, enc_proj, prev_w, cum_w, pad_mask,
                win_start=win_start if monotonic_window else None,
            )
            prev_w = w
            cum_w = cum_w + w
            if monotonic_window:
                peak = w.argmax(dim=-1)
                win_start = torch.maximum(win_start, peak).clamp(max=T - 1)
            logits = self.out_proj(torch.cat([h, ctx], dim=-1))
            logits[:, 0] = -1e9
            logits[:, self.vocab.bos_id] = -1e9
            nxt = logits.argmax(dim=-1)
            for b in range(B):
                if not done[b]:
                    nid = int(nxt[b].item())
                    if nid == self.vocab.eos_id:
                        done[b] = True
                    else:
                        out_seqs[b].append(nid)
            prev_tok = torch.where(done, torch.full_like(nxt, self.vocab.eos_id), nxt)
            if done.all():
                break
        return [self.vocab.dec_tgt(s) for s in out_seqs]


# ==============================================================================
# Candidate C: Dilated DWConv + BiGRU Whole-Word Folded-Stress CTC
# ==============================================================================
class DilatedConvBlock(nn.Module):
    def __init__(self, d: int, dilation: int, dropout: float):
        super().__init__()
        self.norm = RMSNorm(d)
        self.dw = nn.Conv1d(d, d, kernel_size=5, padding=2 * dilation, dilation=dilation, groups=d)
        self.pw1 = nn.Linear(d, d * 2)
        self.pw2 = nn.Linear(d * 2, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(F.silu(self.pw1(h)))
        return x + self.drop(h)


class ConvBiGRUCTCG2P(nn.Module):
    def __init__(self, vocab: Vocab, d=160, gru_h=96, edge_cap=6, dropout=0.12):
        super().__init__()
        self.vocab = vocab
        self.edge_cap = edge_cap
        self.src_emb = nn.Embedding(len(vocab.src_itos), d, padding_idx=0)
        self.left_emb = nn.Embedding(edge_cap + 1, d)
        self.right_emb = nn.Embedding(edge_cap + 1, d)
        self.emb_drop = nn.Dropout(dropout)
        self.c1 = DilatedConvBlock(d, 1, dropout)
        self.c2 = DilatedConvBlock(d, 2, dropout)
        self.bigru = nn.GRU(d, gru_h, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.gru_proj = nn.Linear(gru_h * 2, d)
        self.c3 = DilatedConvBlock(d, 4, dropout)
        self.c4 = DilatedConvBlock(d, 8, dropout)
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, 3 * vocab.n_ipa)

    def forward_logits(self, src: torch.Tensor, src_lens: torch.Tensor) -> torch.Tensor:
        B, T = src.shape
        pad_mask = src == 0
        l_id, r_id = edge_distance_ids(src_lens, T, self.edge_cap, src.device)
        x = self.emb_drop(self.src_emb(src) + self.left_emb(l_id) + self.right_emb(r_id))
        x = self.c1(x, pad_mask)
        x = self.c2(x, pad_mask)
        packed = nn.utils.rnn.pack_padded_sequence(
            x.masked_fill(pad_mask.unsqueeze(-1), 0.0), src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        g_out, _ = self.bigru(packed)
        g_out, _ = nn.utils.rnn.pad_packed_sequence(g_out, batch_first=True, total_length=T)
        x = x + self.gru_proj(g_out)
        x = self.c3(x, pad_mask)
        x = self.c4(x, pad_mask)
        return self.head(self.norm(x)).view(B, T * 3, self.vocab.n_ipa)

    def forward_loss(self, src, src_lens, tgt, tgt_lens):
        with torch.amp.autocast(src.device.type, dtype=torch.bfloat16, enabled=(src.device.type == "cuda")):
            logits = self.forward_logits(src, src_lens)
        lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        return F.ctc_loss(lp, tgt, src_lens * 3, tgt_lens, blank=0, zero_infinity=True)

    @torch.no_grad()
    def decode_greedy(self, src: torch.Tensor, src_lens: torch.Tensor):
        logits = self.forward_logits(src, src_lens).float()
        ids = logits.argmax(dim=-1).tolist()
        out = []
        for b, seq in enumerate(ids):
            lim = int(src_lens[b].item()) * 3
            prev = 0
            toks = []
            for tid in seq[:lim]:
                if tid != 0 and tid != prev:
                    toks.append(tid)
                prev = tid
            out.append(self.vocab.dec_tgt(toks))
        return out

    @torch.no_grad()
    def decode_beam(self, src: torch.Tensor, src_lens: torch.Tensor, beam_size: int = 4):
        logits = self.forward_logits(src, src_lens).float()
        lps = F.log_softmax(logits, dim=-1)
        B = src.shape[0]
        out = []
        for b in range(B):
            lim = int(src_lens[b].item()) * 3
            beams = {(): (0.0, -1e9)}
            for t in range(lim):
                row = lps[b, t]
                top_v, top_i = row.topk(min(beam_size + 2, self.vocab.n_ipa))
                top_v = top_v.tolist()
                top_i = top_i.tolist()
                blk_lp = float(row[0].item())
                nxt: dict[tuple[int, ...], tuple[float, float]] = {}

                def add(pref, pb, pnb):
                    if pref not in nxt:
                        nxt[pref] = (pb, pnb)
                    else:
                        ob, onb = nxt[pref]
                        mb = max(ob, pb)
                        mnb = max(onb, pnb)
                        nxt[pref] = (
                            math.log(math.exp(ob - mb) + math.exp(pb - mb)) + mb if mb > -1e8 else -1e9,
                            math.log(math.exp(onb - mnb) + math.exp(pnb - mnb)) + mnb if mnb > -1e8 else -1e9,
                        )

                for pref, (pb, pnb) in beams.items():
                    mp = max(pb, pnb)
                    ptot = mp + math.log(math.exp(pb - mp) + math.exp(pnb - mp))
                    add(pref, ptot + blk_lp, -1e9)
                    last = pref[-1] if pref else -1
                    for lp, c in zip(top_v, top_i):
                        if c == 0:
                            continue
                        if c == last:
                            add(pref, -1e9, pnb + lp)
                            add(pref + (c,), -1e9, pb + lp)
                        else:
                            add(pref + (c,), -1e9, ptot + lp)
                beams = dict(
                    sorted(
                        nxt.items(),
                        key=lambda kv: -(
                            max(kv[1][0], kv[1][1])
                            + math.log(
                                math.exp(kv[1][0] - max(kv[1][0], kv[1][1]))
                                + math.exp(kv[1][1] - max(kv[1][0], kv[1][1]))
                            )
                        ),
                    )[:beam_size]
                )
            best = max(
                beams.items(),
                key=lambda kv: max(kv[1][0], kv[1][1])
                + math.log(
                    math.exp(kv[1][0] - max(kv[1][0], kv[1][1]))
                    + math.exp(kv[1][1] - max(kv[1][0], kv[1][1]))
                ),
            )[0]
            out.append(self.vocab.dec_tgt(list(best)))
        return out


# ==============================================================================
# Batching, EMA, Training & Comprehensive Evaluation
# ==============================================================================
def collate(batch: list[tuple[str, str]], vocab: Vocab, device: torch.device):
    ss = [vocab.enc_src(w) for w, _ in batch]
    ts = [vocab.enc_tgt_folded(p) for _, p in batch]
    ms = max(len(x) for x in ss)
    mt = max(len(x) for x in ts)
    s_t = torch.zeros((len(batch), ms), dtype=torch.long)
    t_t = torch.zeros((len(batch), mt), dtype=torch.long)
    s_len = torch.tensor([len(x) for x in ss], dtype=torch.long)
    t_len = torch.tensor([len(x) for x in ts], dtype=torch.long)
    for i, (sx, tx) in enumerate(zip(ss, ts)):
        s_t[i, : len(sx)] = torch.tensor(sx)
        t_t[i, : len(tx)] = torch.tensor(tx)
    return s_t.to(device), s_len.to(device), t_t.to(device), t_len.to(device)


def make_length_bucketed_batches(items, bs, rng):
    jittered = sorted(items, key=lambda x: len(x[0]) + rng.uniform(-1.5, 1.5))
    batches = [jittered[i : i + bs] for i in range(0, len(jittered), bs)]
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def evaluate(model, pairs, vocab, device, decode_fn, bs=256):
    model.eval()
    tot_w = err_w = err_w_nostress = 0
    tot_p = err_p = tot_p_ns = err_p_ns = 0
    long_w = long_err_w = long_p = long_err_p = 0
    catastrophic = 0
    for i in range(0, len(pairs), bs):
        chunk = pairs[i : i + bs]
        s_t, s_len, _, _ = collate(chunk, vocab, device)
        hyps = decode_fn(s_t, s_len)
        for (w, ref), hyp in zip(chunk, hyps):
            tot_w += 1
            if hyp != ref:
                err_w += 1
            r_ns, h_ns = strip_stress(ref), strip_stress(hyp)
            if h_ns != r_ns:
                err_w_nostress += 1
            d = edit_distance(hyp, ref)
            d_ns = edit_distance(h_ns, r_ns)
            tot_p += len(ref)
            err_p += d
            tot_p_ns += len(r_ns)
            err_p_ns += d_ns
            if len(w) >= 12:
                long_w += 1
                long_err_w += int(hyp != ref)
                long_p += len(ref)
                long_err_p += d
            if len(ref) > 0 and not (0.6 <= len(hyp) / len(ref) <= 1.4):
                catastrophic += 1
    return {
        "n": tot_w,
        "wer": 100.0 * err_w / max(1, tot_w),
        "per": 100.0 * err_p / max(1, tot_p),
        "wer_ns": 100.0 * err_w_nostress / max(1, tot_w),
        "per_ns": 100.0 * err_p_ns / max(1, tot_p_ns),
        "long_n": long_w,
        "long_wer": 100.0 * long_err_w / max(1, long_w),
        "long_per": 100.0 * long_err_p / max(1, long_p),
        "catastrophic": catastrophic,
    }


def train_candidate(
    name, model, train_pairs, dev_pairs, test_pairs, ultralong_pairs, vocab, device, epochs=60, bs=256, lr=2e-3
):
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ema_params = {k: v.detach().clone().float() for k, v in model.named_parameters()}
    ema_decay = 0.995

    decay_p, nodecay_p = [], []
    for n, p in model.named_parameters():
        if p.ndim <= 1 or "emb" in n or "bias" in n or "norm" in n:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.04}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.98),
    )

    total_steps = epochs * math.ceil(len(train_pairs) * 1.12 / bs)
    warmup_steps = min(500, total_steps // 15)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(1337)
    t0 = time.time()
    best_dev_wer = 999.0
    best_state = None
    step = 0

    for ep in range(1, epochs + 1):
        model.train()
        n_comp = int(len(train_pairs) * 0.12)
        comps = make_safe_compounds(train_pairs, n_comp, min_len=14, max_len=52, seed=ep * 997)
        epoch_data = train_pairs + comps
        batches = make_length_bucketed_batches(epoch_data, bs, rng)
        ep_loss = 0.0
        for chunk in batches:
            s_t, s_len, t_t, t_len = collate(chunk, vocab, device)
            opt.zero_grad(set_to_none=True)
            loss = model.forward_loss(s_t, s_len, t_t, t_len)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            ep_loss += float(loss.item())
            d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for k, v in model.named_parameters():
                    ema_params[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)

        if ep % 10 == 0 or ep == epochs:
            orig = {k: v.detach().clone() for k, v in model.named_parameters()}
            with torch.no_grad():
                for k, v in model.named_parameters():
                    v.copy_(ema_params[k].to(v.dtype))
            m = evaluate(model, dev_pairs, vocab, device, model.decode_greedy)
            print(
                f"[{name}] ep={ep:3d}/{epochs} loss={ep_loss / len(batches):.4f} "
                f"dev_WER={m['wer']:.2f}% dev_PER={m['per']:.2f}% dev_LONG_PER={m['long_per']:.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )
            if m["wer"] < best_dev_wer:
                best_dev_wer = m["wer"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            with torch.no_grad():
                for k, v in model.named_parameters():
                    v.copy_(orig[k])

    assert best_state is not None
    model.load_state_dict(best_state)
    train_s = time.time() - t0
    res_greedy = evaluate(model, test_pairs, vocab, device, model.decode_greedy)
    res_ultra = evaluate(model, ultralong_pairs, vocab, device, model.decode_greedy)
    res_beam = None
    if hasattr(model, "decode_beam"):
        res_beam = evaluate(model, test_pairs, vocab, device, lambda s, l: model.decode_beam(s, l, beam_size=4), bs=64)

    probes = [
        "kubernetes", "wireguard", "zygisk", "grapheneos", "runevox",
        "pytorch", "cloudflare", "hypervisor", "cryptographically",
        "microarchitecturalization", "electroencephalographically",
        "deobfuscated", "reinitialized", "overprovisioning",
    ]
    ps = [(w, "b") for w in probes]
    s_t, s_len, _, _ = collate(ps, vocab, device)
    probe_hyps = (
        model.decode_beam(s_t, s_len, beam_size=4) if hasattr(model, "decode_beam") else model.decode_greedy(s_t, s_len)
    )

    print(f"\n================ RESULT: {name} ================")
    print(f"Params: {n_params:,} | FP16: {n_params * 2 / 1024:.0f} KB | INT8: {n_params / 1024:.0f} KB | Train: {train_s:.1f}s")
    print(
        f"Stem-Disjoint Test (greedy, n={res_greedy['n']}): "
        f"WER={res_greedy['wer']:.2f}% PER={res_greedy['per']:.2f}% "
        f"(no-stress: WER={res_greedy['wer_ns']:.2f}% PER={res_greedy['per_ns']:.2f}%) | "
        f"LONG>=12(n={res_greedy['long_n']}): WER={res_greedy['long_wer']:.2f}% PER={res_greedy['long_per']:.2f}%"
    )
    if res_beam:
        print(
            f"Stem-Disjoint Test (beam4,  n={res_beam['n']}): "
            f"WER={res_beam['wer']:.2f}% PER={res_beam['per']:.2f}% "
            f"(no-stress: WER={res_beam['wer_ns']:.2f}% PER={res_beam['per_ns']:.2f}%) | "
            f"LONG>=12(n={res_beam['long_n']}): WER={res_beam['long_wer']:.2f}% PER={res_beam['long_per']:.2f}%"
        )
    print(
        f"Ultra-Long 24..60 Unseen Compounds (n={res_ultra['n']}): "
        f"PER={res_ultra['per']:.2f}% PER_ns={res_ultra['per_ns']:.2f}% catastrophic={res_ultra['catastrophic']}"
    )
    for w, h in zip(probes, probe_hyps):
        print(f"  {w:28s} -> {h}")
    print("================================================\n", flush=True)
    return best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lexicon", type=Path, default=None, help="Path to GOSLEX2, GOSLEX1, or us_gold.json")
    ap.add_argument("--models", default="A,B,C")
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()

    out_dir = args.out
    lex_path = args.lexicon or default_lexicon_path()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = read_lexicon(lex_path)
    vocab = Vocab(pairs)
    splits = build_splits(pairs, out_dir)
    print(
        f"Loaded {len(pairs)} words from {lex_path} | src_vocab={len(vocab.src_itos)} tgt_vocab={vocab.n_ipa} | "
        f"sd_train={len(splits['sd_train'])} sd_dev={len(splits['sd_dev'])} sd_test={len(splits['sd_test'])} "
        f"ultralong={len(splits['ultralong_test'])}",
        flush=True,
    )

    models_to_run = [m.strip() for m in args.models.split(",")]
    for key in models_to_run:
        if key == "C":
            m = ConvBiGRUCTCG2P(vocab, d=160, gru_h=96, edge_cap=6, dropout=0.18)
            st = train_candidate(
                "C_ConvBiGRU_CTC", m, splits["sd_train"], splits["sd_dev"], splits["sd_test"], splits["ultralong_test"],
                vocab, device, epochs=args.epochs, bs=256, lr=2e-3,
            )
            torch.save(st, out_dir / "C_ConvBiGRU_CTC.pt")
        elif key == "A":
            m = LocalAttnTransducer(vocab, d=160, n_heads=5, n_layers=4, window=8, ff=480, edge_cap=6, dropout=0.18)
            st = train_candidate(
                "A_LocalAttn_Transducer", m, splits["sd_train"], splits["sd_dev"], splits["sd_test"], splits["ultralong_test"],
                vocab, device, epochs=args.epochs, bs=256, lr=1.8e-3,
            )
            torch.save(st, out_dir / "A_LocalAttn_Transducer.pt")
        elif key == "B":
            m = ConvBiGRULocAttn(vocab, emb_d=128, enc_h=128, dec_h=224, edge_cap=8, dropout=0.22)
            st = train_candidate(
                "B_ConvBiGRU_LocAttn", m, splits["sd_train"], splits["sd_dev"], splits["sd_test"], splits["ultralong_test"],
                vocab, device, epochs=args.epochs, bs=256, lr=2e-3,
            )
            torch.save(st, out_dir / "B_ConvBiGRU_LocAttn.pt")


if __name__ == "__main__":
    main()
