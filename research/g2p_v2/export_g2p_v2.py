#!/usr/bin/env python3
"""
Stage a trained Inkling2PonderTransducer checkpoint into deterministic symmetric per-channel INT8 +
IEEE FP16 tensors (`manifest.tsv` + `tensors.bin`) for `runevox-pack-g2p-v2`, and optionally write
a 200-word PyTorch fake-quantized `decode_beam` reference file across lengths 2..60.

Note: `--golden` runs `Inkling2PonderTransducer.decode_beam` (max-over-paths, post-selection stress
penalty), whereas the production Rust decoder (`crates/runevox-runtime/src/g2p_v2.rs`) applies
stress penalties prior to top-k selection and aggregates duplicate paths with log-add-exp. Use
`--golden` as a PyTorch model-regression reference rather than an exact Rust beam-search parity
fixture.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.g2p_v2.bakeoff import (
    Vocab,
    build_splits,
    collate,
    default_lexicon_path,
    read_lexicon,
)
from research.g2p_v2.run_ensemble_and_student import fake_quantize_model_int8
from research.g2p_v2.run_inkling2_ponder import Inkling2PonderTransducer


# Exact G2P v2 source/target vocabularies required by crates/runevox-model/src/g2p.rs.
V2_SRC_ITOS: list[str] = ["<pad>", "^", "$", "'", *list("abcdefghijklmnopqrstuvwxyz")]
V2_TGT_ITOS: list[str] = [
    "<blk>", "A", "I", "O", "W", "Y", "b", "d", "f", "h", "i", "j", "k", "l", "m", "n", "p", "s",
    "t", "u", "v", "w", "z", "æ", "ð", "ŋ", "ɑ", "ɔ", "ə", "ɛ", "ɜ", "ɡ", "ɪ", "ɹ", "ɾ", "ʃ", "ʊ",
    "ʌ", "ʒ", "ʔ", "ʤ", "ʧ", "ˈA", "ˈI", "ˈO", "ˈW", "ˈY", "ˈi", "ˈu", "ˈæ", "ˈɑ", "ˈɔ", "ˈɛ",
    "ˈɜ", "ˈɪ", "ˈʊ", "ˈʌ", "ˌA", "ˌI", "ˌO", "ˌW", "ˌY", "ˌi", "ˌu", "ˌæ", "ˌɑ", "ˌɔ", "ˌɛ", "ˌɜ",
    "ˌɪ", "ˌʊ", "ˌʌ", "θ", "ᵊ", "ᵻ",
]


def _validate_runtime_vocab(ckpt: dict) -> None:
    if "src_itos" not in ckpt or "tgt_itos" not in ckpt:
        raise ValueError(
            "Checkpoint is missing required `src_itos`/`tgt_itos` vocabulary metadata "
            "needed to verify compatibility with crates/runevox-model/src/g2p.rs"
        )
    if list(ckpt["src_itos"]) != V2_SRC_ITOS:
        raise ValueError(
            f"Checkpoint src_itos does not match RuneVox G2P v2 runtime schema: {ckpt['src_itos']!r}"
        )
    if list(ckpt["tgt_itos"]) != V2_TGT_ITOS:
        raise ValueError(
            "Checkpoint tgt_itos does not match RuneVox G2P v2 runtime schema "
            "(crates/runevox-model/src/g2p.rs::V2_TARGET_TOKENS)"
        )


def export_staging(ckpt_path: Path, stage_dir: Path, halt_threshold: float = 0.50):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    _validate_runtime_vocab(ckpt)
    sd = ckpt["state_dict"]
    stage_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    offset = 0
    blob_path = stage_dir / "tensors.bin"

    def write_arr(name: str, dtype_tag: str, arr: np.ndarray):
        nonlocal offset
        arr = np.ascontiguousarray(arr)
        raw = arr.tobytes()
        f_blob.write(raw)
        dims_str = ",".join(str(int(d)) for d in arr.shape)
        rows.append(f"{name}\t{dtype_tag}\t{dims_str}\t{offset}\t{len(raw)}")
        offset += len(raw)

    with blob_path.open("wb") as f_blob:
        write_arr("halt_threshold", "f32", np.array([halt_threshold], dtype="<f4"))

        for name, tensor in sd.items():
            if "ctc_aux" in name or name == "log_prior":
                continue
            t = tensor.detach().float()
            # Squeeze depthwise conv weights [160, 1, 5] -> [160, 5]
            if t.ndim == 3 and t.shape[1] == 1:
                t = t.squeeze(1)

            is_int8 = (
                t.ndim >= 2
                and "emb" not in name
                and "joint_out" not in name
                and "out_proj" not in name
            )
            if is_int8:
                flat = t.reshape(t.shape[0], -1)
                scale = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                q = torch.clamp(torch.round(flat / scale), -127, 127).to(torch.int8).reshape(t.shape)
                s = scale.squeeze(1).to(torch.float32)
                write_arr(name, "i8", q.numpy().astype(np.int8))
                write_arr(f"{name}.scale", "f32", s.numpy().astype("<f4"))
            else:
                h = t.to(torch.float16)
                write_arr(name, "f16", h.numpy().astype("<f2"))

    (stage_dir / "manifest.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"Staged {len(rows)} tensors ({offset:,} bytes, {offset / 1024:.1f} KB) -> {stage_dir}")


@torch.no_grad()
def write_parity_golden(
    ckpt_path: Path,
    splits_dir: Path,
    out_json: Path,
    lexicon_path: Path | None = None,
    halt_threshold: float = 0.50,
):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    _validate_runtime_vocab(ckpt)
    split_file = splits_dir / "splits_v1.json"
    if lexicon_path is None and split_file.exists() and "src_itos" in ckpt and "tgt_itos" in ckpt:
        vocab = Vocab.from_itos(ckpt["src_itos"], ckpt["tgt_itos"])
        splits = json.loads(split_file.read_text(encoding="utf-8"))
    else:
        pairs = read_lexicon(lexicon_path or default_lexicon_path())
        vocab = (
            Vocab.from_itos(ckpt["src_itos"], ckpt["tgt_itos"])
            if "src_itos" in ckpt and "tgt_itos" in ckpt
            else Vocab(pairs)
        )
        splits = build_splits(pairs, splits_dir)

    m = Inkling2PonderTransducer(vocab)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    m.infer_halt_threshold = halt_threshold
    fake_quantize_model_int8(m)

    probes = [
        "a", "to", "cat", "don't", "can't", "grapheneos", "runevox", "speechservices",
        "transcribro", "appverifier", "microarchitecture", "immunohistochemistry",
        "pseudohypoparathyroidism", "hyperparameterization", "kubernetes",
        "telecommunications", "overprovisioning", "deobfuscation",
        "antidisestablishmentarianism", "otorhinolaryngology",
    ]
    sd_words = [w for w, _ in splits["sd_test"][:120]]
    ul_words = [w for w, _ in splits["ultralong_test"][:60]]
    words = []
    seen = set()
    for w in probes + sd_words + ul_words:
        if w not in seen and len(w) <= 64:
            seen.add(w)
            words.append(w)

    s_t, s_len, _, _ = collate([(w, "b") for w in words], vocab, torch.device("cpu"))
    hyps = m.decode_beam(s_t, s_len, beam_size=4)
    golden = [{"word": w, "ipa": h} for w, h in zip(words, hyps)]
    out_json.write_text(json.dumps(golden, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(golden)} PyTorch fake-INT8 decode_beam reference words "
        f"(len {min(len(w) for w in words)}..{max(len(w) for w in words)}) -> {out_json}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--stage-dir", type=Path, required=True)
    ap.add_argument("--splits-dir", type=Path, default=None, help="Required only when --golden is set")
    ap.add_argument("--lexicon", type=Path, default=None, help="Path to GOSLEX2, GOSLEX1, or us_gold.json")
    ap.add_argument(
        "--golden",
        type=Path,
        default=None,
        help="Optional output JSON for PyTorch fake-INT8 decode_beam reference predictions",
    )
    ap.add_argument("--halt-threshold", type=float, default=0.50)
    args = ap.parse_args()

    export_staging(args.ckpt, args.stage_dir, halt_threshold=args.halt_threshold)
    if args.golden is not None:
        if args.splits_dir is None:
            ap.error("--splits-dir is required when --golden is set")
        write_parity_golden(
            args.ckpt,
            args.splits_dir,
            args.golden,
            lexicon_path=args.lexicon,
            halt_threshold=args.halt_threshold,
        )


if __name__ == "__main__":
    main()
