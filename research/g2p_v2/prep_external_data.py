#!/usr/bin/env python3
"""
Extract leak-free external G2P corpora from third-party source archives:
  1. CMUdict (BSD-2-Clause): ~125K clean alphabetic words with ARPAbet labels (auxiliary encoder supervision).
  2. Unlabeled OOV distillation wordlist: unique English words from CMUdict + VOA Editorials (MOT v1.11,
     Public Domain / CC BY 4.0) + Open English WordNet 2025 (CC BY 4.0 / Princeton WordNet License)
     that are NOT in the gold lexicon and share NO canonical stem with sd_dev or sd_test (strictly leak-free).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

from research.g2p_v2.bakeoff import (
    REPO_ROOT,
    build_splits,
    canonical_stem,
    default_lexicon_path,
    default_scratch_root,
    read_lexicon,
)

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def default_sources_dir() -> Path:
    env_src = os.environ.get("RUNEVOX_G2P_SOURCES")
    if env_src:
        return Path(env_src)
    candidates = [
        REPO_ROOT / "data/g2p-sources",
        default_scratch_root() / "archive/legacy-data/g2p-sources",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def parse_cmudict(path: Path):
    pairs = {}
    arpa_vocab = Counter()
    with path.open("r", encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(";;;"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            raw_w = parts[0]
            if "(" in raw_w:
                continue
            w = raw_w.lower()
            if not (2 <= len(w) <= 36 and all(("a" <= c <= "z" or c == "'") for c in w)):
                continue
            phones = []
            for p in parts[1:]:
                if p.startswith("#"):
                    break
                phones.append(p)
            if not phones:
                continue
            if w not in pairs:
                pairs[w] = phones
                for p in phones:
                    arpa_vocab[p] += 1
    return pairs, sorted(arpa_vocab.keys())


def extract_voa_words(path: Path) -> Counter:
    counts = Counter()
    with tarfile.open(path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".json"):
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            try:
                obj = json.loads(f.read().decode("utf-8", errors="ignore"))
            except Exception:
                continue
            texts = []
            if isinstance(obj.get("title"), str):
                texts.append(obj["title"])
            if isinstance(obj.get("paragraphs"), list):
                texts.extend(x for x in obj["paragraphs"] if isinstance(x, str))
            for t in texts:
                for w in WORD_RE.findall(t):
                    lw = w.lower()
                    if 3 <= len(lw) <= 36:
                        counts[lw] += 1
    return counts


def extract_wordnet_words(path: Path) -> set[str]:
    words = set()
    with zipfile.ZipFile(path, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".json"):
                continue
            try:
                obj = json.loads(zf.read(name).decode("utf-8", errors="ignore"))
            except Exception:
                continue
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(k, str):
                        for tok in WORD_RE.findall(k):
                            lw = tok.lower()
                            if 3 <= len(lw) <= 36:
                                words.add(lw)
                    if isinstance(v, dict):
                        for subk in ("lemma", "members"):
                            val = v.get(subk)
                            if isinstance(val, str):
                                for tok in WORD_RE.findall(val):
                                    lw = tok.lower()
                                    if 3 <= len(lw) <= 36:
                                        words.add(lw)
                            elif isinstance(val, list):
                                for item in val:
                                    if isinstance(item, str):
                                        for tok in WORD_RE.findall(item):
                                            lw = tok.lower()
                                            if 3 <= len(lw) <= 36:
                                                words.add(lw)
    return words


def is_clean_word(w: str) -> bool:
    if not (3 <= len(w) <= 36):
        return False
    if not any(c in "aeiouy" for c in w):
        return False
    if w.startswith("'") or w.endswith("'") or "''" in w:
        return False
    for i in range(len(w) - 3):
        if w[i] == w[i + 1] == w[i + 2] == w[i + 3]:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="Run directory (writes splits_v1.json and external_corpora.json)")
    ap.add_argument("--lexicon", type=Path, default=None, help="Path to GOSLEX2, GOSLEX1, or us_gold.json")
    ap.add_argument("--sources-dir", type=Path, default=None, help="Directory with cmudict, VOA MOT tgz, and OEWN zip")
    args = ap.parse_args()

    out_dir = args.out
    lex_path = args.lexicon or default_lexicon_path()
    src_dir = args.sources_dir or default_sources_dir()

    pairs = read_lexicon(lex_path)
    splits = build_splits(pairs, out_dir)

    lex_words = {w for w, _ in pairs}
    heldout_words = {w for w, _ in splits["sd_dev"]} | {w for w, _ in splits["sd_test"]}
    heldout_stems = {canonical_stem(w) for w in heldout_words}

    cmu_pairs, arpa_vocab = parse_cmudict(src_dir / "cmudict-74790861f652b15e4ac49015a90074ad62a27690.dict")
    cmu_sd_safe = [
        [w, ph]
        for w, ph in cmu_pairs.items()
        if w not in heldout_words and canonical_stem(w) not in heldout_stems
    ]
    cmu_all = [[w, ph] for w, ph in cmu_pairs.items()]

    voa_counts = extract_voa_words(src_dir / "eng_editorials_voa-v1.11.tgz")
    voa_words = {w for w, c in voa_counts.items() if c >= 2}
    wn_words = extract_wordnet_words(src_dir / "english-wordnet-2025-json.zip")

    oov_all_raw = (set(cmu_pairs.keys()) | voa_words | wn_words) - lex_words
    oov_all = sorted(w for w in oov_all_raw if is_clean_word(w))
    oov_sd_safe = [w for w in oov_all if w not in heldout_words and canonical_stem(w) not in heldout_stems]

    print(f"CMUdict total: {len(cmu_all)} | stem-disjoint safe: {len(cmu_sd_safe)} | ARPAbet phones: {len(arpa_vocab)}")
    print(f"VOA words (freq>=2): {len(voa_words)} | WordNet words: {len(wn_words)}")
    print(f"Unlabeled OOV pool total: {len(oov_all)} | stem-disjoint safe: {len(oov_sd_safe)}")
    print(f"OOV len>=12 (sd-safe): {sum(1 for w in oov_sd_safe if len(w) >= 12)}, len>=16: {sum(1 for w in oov_sd_safe if len(w) >= 16)}")

    out_path = out_dir / "external_corpora.json"
    out_path.write_text(
        json.dumps(
            {
                "arpa_vocab": arpa_vocab,
                "cmu_sd_safe": cmu_sd_safe,
                "cmu_all": cmu_all,
                "oov_sd_safe": oov_sd_safe,
                "oov_all": oov_all,
            }
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
