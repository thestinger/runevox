#!/usr/bin/env python3
"""
RuneVox G2P v2 — Phase 2B:
  1. Score the 7-model diverse ensemble (T1, T1_HighWD, T2, T3_HighWD, T4_HighWD,
     I_Inkling2_CrossPassTransducer, G_GLM54_LoopTransducer) on strict stem-disjoint test +
     LONG>=12 + UltraLong 24..60.
  2. Consensus-label leak-free real OOV words (CMUdict + VOA + WordNet) + 15,000 safe-junction
     long compounds (16..56 chars), keeping high-agreement exact consensus pairs.
  3. Distill into a compact <= 1.25 MB INT8 mobile student and verify per-channel INT8 parity.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn

from research.g2p_v2 import train_phase2 as tp2
from research.g2p_v2.bakeoff import (
    Vocab,
    atomic_write_text,
    build_splits,
    collate,
    default_lexicon_path,
    edit_distance,
    evaluate,
    make_safe_compounds,
    read_lexicon,
    strip_stress,
)


@torch.no_grad()
def predict_words(model: nn.Module, words: list[str], vocab: Vocab, device: torch.device, bs: int = 256, use_beam: bool = False):
    model.eval()
    out = []
    for i in range(0, len(words), bs):
        chunk = [(w, "b") for w in words[i : i + bs]]
        s_t, s_len, _, _ = collate(chunk, vocab, device)
        if use_beam and hasattr(model, "decode_beam"):
            hyps = model.decode_beam(s_t, s_len, beam_size=4)
        else:
            hyps = model.decode_greedy(s_t, s_len)
        out.extend(hyps)
    return out


def score_predictions(pairs: list[tuple[str, str]], hyps: list[str]):
    tot_w = err_w = err_ns = tot_p = err_p = tot_p_ns = err_p_ns = 0
    long_w = long_err_w = long_p = long_err_p = 0
    cat = 0
    for (w, ref), hyp in zip(pairs, hyps):
        tot_w += 1
        err_w += int(hyp != ref)
        r_ns, h_ns = strip_stress(ref), strip_stress(hyp)
        err_ns += int(h_ns != r_ns)
        d = edit_distance(hyp, ref)
        tot_p += len(ref)
        err_p += d
        tot_p_ns += len(r_ns)
        err_p_ns += edit_distance(h_ns, r_ns)
        if len(w) >= 12:
            long_w += 1
            long_err_w += int(hyp != ref)
            long_p += len(ref)
            long_err_p += d
        if len(ref) > 0 and not (0.6 <= len(hyp) / len(ref) <= 1.4):
            cat += 1
    return {
        "n": tot_w,
        "wer": 100.0 * err_w / max(1, tot_w),
        "per": 100.0 * err_p / max(1, tot_p),
        "wer_ns": 100.0 * err_ns / max(1, tot_w),
        "per_ns": 100.0 * err_p_ns / max(1, tot_p_ns),
        "long_n": long_w,
        "long_wer": 100.0 * long_err_w / max(1, long_w),
        "long_per": 100.0 * long_err_p / max(1, long_p),
        "cat": cat,
    }


def vote_predictions(all_preds: list[list[str]], weights: list[float]):
    n = len(all_preds[0])
    voted = []
    agree_counts = []
    for i in range(n):
        score_map: dict[str, float] = {}
        cnt_map: Counter[str] = Counter()
        for mi, preds in enumerate(all_preds):
            h = preds[i]
            score_map[h] = score_map.get(h, 0.0) + weights[mi]
            cnt_map[h] += 1
        best = max(score_map.items(), key=lambda kv: (kv[1], cnt_map[kv[0]]))[0]
        voted.append(best)
        agree_counts.append(cnt_map[best])
    return voted, agree_counts


def run_ensemble(out_dir: Path, names: list[str], vocab: Vocab, splits: dict, ext: dict, device: torch.device):
    if not names:
        raise ValueError("At least one teacher checkpoint name is required")
    seen_paths: set[Path] = set()
    resolved_ckpts: list[tuple[str, Path]] = []
    missing: list[str] = []
    for name in names:
        p = out_dir / f"{name}.pt"
        if not p.exists():
            missing.append(str(p))
            continue
        rp = p.resolve()
        if rp in seen_paths:
            raise ValueError(f"Duplicate ensemble checkpoint path: {rp}")
        seen_paths.add(rp)
        resolved_ckpts.append((name, p))
    if missing:
        raise FileNotFoundError(f"Missing requested ensemble checkpoint(s): {', '.join(missing)}")
    models = []
    weights = []
    for name, p in resolved_ckpts:
        ckpt = torch.load(p, map_location=device, weights_only=True)
        m, _ = tp2.build_model(ckpt["arch"], vocab)
        m.load_state_dict(ckpt["state_dict"])
        m.to(device).eval()
        w = 1.0 + max(0.0, (33.0 - float(ckpt.get("dev_wer", 32.0))) * 0.05)
        models.append((name, m))
        weights.append(w)
        print(f"Loaded {name:30s} | arch={ckpt['arch']:30s} | dev_wer={ckpt.get('dev_wer', 0):.2f}% | w={w:.3f}", flush=True)

    test_pairs = splits["sd_test"]
    test_words = [w for w, _ in test_pairs]
    ultra_pairs = splits["ultralong_test"]
    ultra_words = [w for w, _ in ultra_pairs]

    test_preds = []
    ultra_preds = []
    for name, m in models:
        t0 = time.time()
        tp = predict_words(m, test_words, vocab, device, bs=128, use_beam=True)
        up = predict_words(m, ultra_words, vocab, device, bs=128, use_beam=False)
        mt = score_predictions(test_pairs, tp)
        mu = score_predictions(ultra_pairs, up)
        print(
            f"  Single {name:30s} ({time.time() - t0:4.1f}s) | SD Test: WER={mt['wer']:.2f}% PER={mt['per']:.2f}% "
            f"(ns={mt['wer_ns']:.2f}%/{mt['per_ns']:.2f}%) | LONG: {mt['long_wer']:.2f}%/{mt['long_per']:.2f}% | "
            f"UL: {mu['per']:.2f}% cat={mu['cat']}",
            flush=True,
        )
        test_preds.append(tp)
        ultra_preds.append(up)

    ens_test, ens_ag = vote_predictions(test_preds, weights)
    ens_ultra, _ = vote_predictions(ultra_preds, weights)
    mt = score_predictions(test_pairs, ens_test)
    mu = score_predictions(ultra_pairs, ens_ultra)
    print(f"\n================ {len(models)}-MODEL DIVERSE ENSEMBLE ================")
    print(f"SD Test (n={mt['n']}):   WER={mt['wer']:.2f}% PER={mt['per']:.2f}% (no-stress: WER={mt['wer_ns']:.2f}% PER={mt['per_ns']:.2f}%)")
    print(f"LONG >= 12 (n={mt['long_n']}): WER={mt['long_wer']:.2f}% PER={mt['long_per']:.2f}%")
    print(f"UltraLong 24..60:   PER={mu['per']:.2f}% PER_ns={mu['per_ns']:.2f}% cat={mu['cat']}")
    print(f"Test agreement histogram: {dict(sorted(Counter(ens_ag).items()))}")
    print("==============================================================\n", flush=True)

    oov_words = ext["oov_sd_safe"]
    extra_comps = [w for w, _ in make_safe_compounds(splits["sd_train"], 15000, min_len=16, max_len=56, seed=777)]
    all_distill_words = oov_words + extra_comps
    print(
        f"Consensus-labeling {len(all_distill_words)} words ({len(oov_words)} real OOVs + {len(extra_comps)} long compounds) "
        f"with {len(models)} models...",
        flush=True,
    )
    oov_preds = []
    for name, m in models:
        t0 = time.time()
        op = predict_words(m, all_distill_words, vocab, device, bs=512, use_beam=False)
        print(f"  {name:30s} labeled {len(all_distill_words)} words in {time.time() - t0:.1f}s", flush=True)
        oov_preds.append(op)

    voted_oov, ag_oov = vote_predictions(oov_preds, weights)
    print(f"Distill agreement histogram: {dict(sorted(Counter(ag_oov).items()))}", flush=True)
    min_agree = max(4, (len(models) * 2) // 3)
    kept = [
        [w, h]
        for w, h, a in zip(all_distill_words, voted_oov, ag_oov)
        if a >= min_agree and len(h) >= 2 and "ˈ" in h
    ]
    print(f"Kept {len(kept)} ultra-high-confidence consensus pairs (agree >= {min_agree}/{len(models)})!", flush=True)
    if not kept:
        raise RuntimeError(
            f"Consensus distillation produced 0 pairs (min_agree={min_agree}/{len(models)}); "
            "refusing to overwrite distill_pool_sd.json"
        )
    atomic_write_text(out_dir / "distill_pool_sd.json", json.dumps(kept))


def fake_quantize_model_int8(model: nn.Module) -> tuple[int, int]:
    """Simulates symmetric per-output-channel INT8 quantization on all >=2D Linear/Conv/GRU weights
    while keeping norms, biases, embeddings, out_proj, and final joint_out head in FP16."""
    quant_bytes = 0
    fp16_bytes = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "ctc_aux" in name:
                continue
            if p.ndim >= 2 and "emb" not in name and "joint_out" not in name and "out_proj" not in name:
                flat = p.data.reshape(p.shape[0], -1)
                scale = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                q = torch.clamp(torch.round(flat / scale), -127, 127)
                p.data.copy_((q * scale).reshape(p.shape))
                quant_bytes += p.numel() + p.shape[0] * 4
            else:
                p.data.copy_(p.data.half().float())
                fp16_bytes += p.numel() * 2
    return quant_bytes, fp16_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lexicon", type=Path, default=None)
    ap.add_argument("--stage", required=True, choices=["ensemble", "student", "eval_int8"])
    ap.add_argument("--models", default="T1,T1_HighWD,T2,T3_HighWD,T4_HighWD,I_Inkling2_CrossPassTransducer,G_GLM54_LoopTransducer")
    ap.add_argument("--name", default="S_Inkling2_Distilled")
    ap.add_argument("--arch", default="I_Inkling2_Student")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--wd", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=909)
    args = ap.parse_args()

    out_dir = args.out
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = read_lexicon(args.lexicon or default_lexicon_path())
    vocab = Vocab(pairs)
    splits = build_splits(pairs, out_dir)
    ext = json.loads((out_dir / "external_corpora.json").read_text(encoding="utf-8"))

    if args.stage == "ensemble":
        names = [x.strip() for x in args.models.split(",") if x.strip()]
        run_ensemble(out_dir, names, vocab, splits, ext, device)
    elif args.stage == "student":
        distill_pairs = [tuple(x) for x in json.loads((out_dir / "distill_pool_sd.json").read_text(encoding="utf-8"))]
        if not distill_pairs:
            raise RuntimeError(f"Empty distillation pool: {out_dir / 'distill_pool_sd.json'}")
        tp2.train_with_cmu(
            args.name, args.arch,
            splits["sd_train"], splits["sd_dev"], splits["sd_test"], splits["ultralong_test"],
            ext["cmu_sd_safe"], ext["arpa_vocab"], vocab, out_dir, device,
            epochs=args.epochs, bs=256, lr=1.8e-3, wd=args.wd, cmu_weight=0.20, seed=args.seed,
            extra_distill=distill_pairs,
        )
    elif args.stage == "eval_int8":
        ckpt = torch.load(out_dir / f"{args.name}.pt", map_location=device, weights_only=True)
        m, _ = tp2.build_model(ckpt["arch"], vocab)
        m.load_state_dict(ckpt["state_dict"])
        m.to(device).eval()
        fp32_g = evaluate(m, splits["sd_test"], vocab, device, m.decode_greedy)
        fp32_b = evaluate(m, splits["sd_test"], vocab, device, lambda s, l: m.decode_beam(s, l, beam_size=4), bs=128)
        qb, fb = fake_quantize_model_int8(m)
        int8_g = evaluate(m, splits["sd_test"], vocab, device, m.decode_greedy)
        int8_b = evaluate(m, splits["sd_test"], vocab, device, lambda s, l: m.decode_beam(s, l, beam_size=4), bs=128)
        int8_u = evaluate(m, splits["ultralong_test"], vocab, device, m.decode_greedy)
        print(f"=== {args.name} Storage: INT8={qb / 1024:.1f}KB + FP16={fb / 1024:.1f}KB => TOTAL={(qb + fb) / 1024:.1f} KB ===")
        print(f"FP32 greedy: WER={fp32_g['wer']:.2f}% PER={fp32_g['per']:.2f}% | beam4: WER={fp32_b['wer']:.2f}% PER={fp32_b['per']:.2f}% | LONG: {fp32_b['long_wer']:.2f}%/{fp32_b['long_per']:.2f}%")
        print(f"INT8 greedy: WER={int8_g['wer']:.2f}% PER={int8_g['per']:.2f}% | beam4: WER={int8_b['wer']:.2f}% PER={int8_b['per']:.2f}% | LONG: {int8_b['long_wer']:.2f}%/{int8_b['long_per']:.2f}%")
        print(f"INT8 UltraLong 24..60: PER={int8_u['per']:.2f}% PER_ns={int8_u['per_ns']:.2f}% cat={int8_u['catastrophic']}")


if __name__ == "__main__":
    main()
