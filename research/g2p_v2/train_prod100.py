#!/usr/bin/env python3
"""
Train the Final 100%-Data Production RuneVox G2P v2 Model (`Inkling2PonderTransducer`):
  - 100% of gold lexicon (85,905 English words, 2x/epoch)
  - 100% of CMUdict (~125K words via training-only ARPAbet CTC aux head)
  - >= 4/7 diverse-ensemble consensus OOV + long-compound pairs (`distill_pool_sd.json`)
  - 12% fresh safe-junction compounds (14..56 chars) per epoch from 100% lexicon
  - 25 epochs with full cosine decay to 0.02x, AdamW wd=0.22, EMA 0.996
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from research.g2p_v2 import train_phase2 as tp2
from research.g2p_v2.bakeoff import (
    Vocab,
    collate,
    default_lexicon_path,
    make_length_bucketed_batches,
    make_safe_compounds,
    read_lexicon,
)
from research.g2p_v2.run_ensemble_and_student import fake_quantize_model_int8
from research.g2p_v2.run_inkling2_ponder import Inkling2PonderTransducer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lexicon", type=Path, default=None, help="Path to GOSLEX2, GOSLEX1, or us_gold.json")
    ap.add_argument("--name", default="G2P_v2_Prod100")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--wd", type=float, default=0.22)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--prior-p", type=float, default=0.30)
    ap.add_argument("--kl-beta", type=float, default=0.025)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out_dir = args.out
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    pairs = read_lexicon(args.lexicon or default_lexicon_path())
    vocab = Vocab(pairs)
    ext = json.loads((out_dir / "external_corpora.json").read_text(encoding="utf-8"))
    distill_pairs = [tuple(x) for x in json.loads((out_dir / "distill_pool_sd.json").read_text(encoding="utf-8"))]
    if not distill_pairs:
        raise RuntimeError(f"Empty distillation pool: {out_dir / 'distill_pool_sd.json'}")
    cmu_all = ext["cmu_all"]
    arpa_vocab = ext["arpa_vocab"]
    arpa_stoi = {p: i + 1 for i, p in enumerate(arpa_vocab)}

    core = Inkling2PonderTransducer(
        vocab,
        d=160,
        n_heads=8,
        core_blocks=2,
        k_max=5,
        window=8,
        ff=416,
        edge_cap=8,
        gate_rank=32,
        dropout=0.15,
        prior_p=args.prior_p,
        kl_beta=args.kl_beta,
    )
    wrapper = tp2.WithCmuAux(core, 160, len(arpa_vocab)).to(device)
    n_params = sum(p.numel() for p in core.parameters())
    print(
        f"[{args.name}] 100%-DATA PROD | params={n_params:,} | lex={len(pairs)} (2x) + "
        f"distill={len(distill_pairs)} + cmu={len(cmu_all)} | ep={args.epochs} wd={args.wd}",
        flush=True,
    )

    ema_params = {k: v.detach().clone().float() for k, v in core.named_parameters()}
    ema_decay = 0.996

    decay_p, nodecay_p = [], []
    for n, p in wrapper.named_parameters():
        if p.ndim <= 1 or "emb" in n or "bias" in n or "norm" in n:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.wd}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )

    bs = 256
    est_epoch_items = len(pairs) * 2 + int(len(pairs) * 0.12) + len(distill_pairs)
    total_steps = args.epochs * math.ceil(est_epoch_items / bs)
    warmup_steps = min(600, total_steps // 15)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(args.seed + 100)
    t0 = time.time()
    step = 0
    cmu_idx = 0
    cmu_shuf = list(cmu_all)
    rng.shuffle(cmu_shuf)

    for ep in range(1, args.epochs + 1):
        wrapper.train()
        n_comp = int(len(pairs) * 0.12)
        comps = make_safe_compounds(pairs, n_comp, min_len=14, max_len=56, seed=args.seed * 31 + ep * 997)
        epoch_data = pairs + pairs + comps + distill_pairs
        batches = make_length_bucketed_batches(epoch_data, bs, rng)
        ep_loss = 0.0
        for chunk in batches:
            s_t, s_len, t_t, t_len = collate(chunk, vocab, device)
            opt.zero_grad(set_to_none=True)
            loss = core.forward_loss(s_t, s_len, t_t, t_len)

            if cmu_idx + bs > len(cmu_shuf):
                rng.shuffle(cmu_shuf)
                cmu_idx = 0
            c_chunk = cmu_shuf[cmu_idx : cmu_idx + bs]
            cmu_idx += bs
            cs_t, cs_len, ct_t, ct_len = tp2.collate_cmu(c_chunk, vocab, arpa_stoi, device)
            loss = loss + 0.20 * wrapper.forward_cmu_loss(cs_t, cs_len, ct_t, ct_len)

            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            ep_loss += float(loss.item())
            d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for k, v in core.named_parameters():
                    ema_params[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)

        if ep % 5 == 0 or ep == args.epochs:
            print(
                f"[{args.name}] ep={ep:2d}/{args.epochs} loss={ep_loss / len(batches):.4f} "
                f"lr={sched.get_last_lr()[0]:.6f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    with torch.no_grad():
        for k, v in core.named_parameters():
            v.copy_(ema_params[k].to(v.dtype))
    state = {k: v.detach().clone().cpu() for k, v in core.state_dict().items()}
    ckpt_path = out_dir / f"{args.name}.pt"
    torch.save(
        {
            "arch": "I_Inkling2_Ponder",
            "src_itos": vocab.src_itos,
            "tgt_itos": vocab.tgt_itos,
            "config": {
                "d": 160,
                "n_heads": 8,
                "core_blocks": 2,
                "k_max": 5,
                "window": 8,
                "ff": 416,
                "edge_cap": 8,
                "gate_rank": 32,
                "prior_p": args.prior_p,
                "halt_threshold": 0.50,
            },
            "state_dict": state,
        },
        ckpt_path,
    )
    print(f"Saved {ckpt_path} ({time.time() - t0:.1f}s)", flush=True)

    core.eval()
    qb, fb = fake_quantize_model_int8(core)
    print(f"=== {args.name} INT8={qb / 1024:.1f}KB + FP16={fb / 1024:.1f}KB => TOTAL={(qb + fb) / 1024:.1f} KB ===", flush=True)
    probes = [
        "grapheneos", "runevox", "speechservices", "transcribro", "appverifier",
        "microarchitecture", "immunohistochemistry", "pseudohypoparathyroidism",
        "hyperparameterization", "kubernetes", "telecommunications", "overprovisioning",
        "deobfuscation", "photolithographic", "bioinformatics", "antidisestablishmentarianism",
    ]
    s_t, s_len, _, _ = collate([(w, "b") for w in probes], vocab, device)
    _, ks = core.encode_adaptive(s_t, s_len, halt_threshold=0.50)
    hyps = core.decode_beam(s_t, s_len, beam_size=4)
    for w, k, h in zip(probes, ks.tolist(), hyps):
        print(f"  [K={k}] {w:30s} -> {h}", flush=True)


if __name__ == "__main__":
    main()
