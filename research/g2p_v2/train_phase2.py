#!/usr/bin/env python3
"""
RuneVox G2P v2 — Phase 2:
  1. Multi-task CMUdict (BSD-2-Clause) ARPAbet CTC auxiliary encoder supervision
  2. Diverse teacher ensemble (T1 BigHybridTransducer, T2 BigConvBiGRULocAttn,
     T3 BigLocalAttnTransducer, T4 Big3LConvBiGRULocAttn, plus Inkling2/GLM54/Recursive)
  3. High-confidence consensus distillation over unlabeled OOVs (CMUdict + VOA + WordNet)
     + safe-junction long compounds (16..56 chars), strictly leak-free vs sd_dev/sd_test
  4. Compact mobile student training
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.g2p_v2.bakeoff import (
    ConvBiGRULocAttn,
    LocalAttnBlock,
    LocalAttnTransducer,
    RMSNorm,
    Vocab,
    atomic_write_text,
    build_splits,
    collate,
    default_lexicon_path,
    edit_distance,
    evaluate,
    make_length_bucketed_batches,
    make_safe_compounds,
    read_lexicon,
    strip_stress,
)
from research.g2p_v2.run_glm54_loop import GLM54LoopTransducer
from research.g2p_v2.run_hybrid import HybridBiGRUTransducer
from research.g2p_v2.run_inkling2 import Inkling2CrossPassTransducer
from research.g2p_v2.run_recursive import RecursiveLocalAttnTransducer


class WithCmuAux(nn.Module):
    """Training-only ARPAbet CTC auxiliary head (dropped at export)."""

    def __init__(self, core: nn.Module, enc_dim: int, n_arpa: int):
        super().__init__()
        self.core = core
        self.cmu_head = nn.Linear(enc_dim, 3 * (n_arpa + 1))
        self.n_arpa_cls = n_arpa + 1

    def encode_only(self, src: torch.Tensor, src_lens: torch.Tensor) -> torch.Tensor:
        out = self.core.encode(src, src_lens)
        return out[0] if isinstance(out, tuple) else out

    def forward_cmu_loss(self, src: torch.Tensor, src_lens: torch.Tensor, tgt: torch.Tensor, tgt_lens: torch.Tensor):
        with torch.amp.autocast(src.device.type, dtype=torch.bfloat16, enabled=(src.device.type == "cuda")):
            enc = self.encode_only(src, src_lens)
            B, T, _ = enc.shape
            logits = self.cmu_head(enc).view(B, T * 3, self.n_arpa_cls)
        lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
        return F.ctc_loss(lp, tgt, src_lens * 3, tgt_lens, blank=0, zero_infinity=True)


class BigConvBiGRULocAttn(ConvBiGRULocAttn):
    """Extended ConvBiGRULocAttn supporting arbitrary num_layers + beam-4 decoding."""

    def __init__(self, vocab: Vocab, emb_d=192, enc_h=256, num_layers=2, dec_h=384, edge_cap=8, dropout=0.22):
        super().__init__(vocab, emb_d=emb_d, enc_h=enc_h, dec_h=dec_h, edge_cap=edge_cap, dropout=dropout)
        self.bigru = nn.GRU(emb_d, enc_h, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout)

    @torch.no_grad()
    def decode_beam(self, src: torch.Tensor, src_lens: torch.Tensor, beam_size: int = 4, monotonic_window: bool = True):
        B, _ = src.shape
        pad_mask = src == 0
        enc, h0 = self.encode(src, src_lens)
        enc_proj = self.att_enc(enc)
        results = []
        for b in range(B):
            Tb = int(src_lens[b].item())
            eb = enc[b : b + 1, :Tb]
            epb = enc_proj[b : b + 1, :Tb]
            pmb = pad_mask[b : b + 1, :Tb]
            pw0 = torch.zeros((1, Tb), device=src.device, dtype=enc.dtype)
            pw0[0, 0] = 1.0
            cw0 = pw0.clone()
            beams = [(0.0, (), h0[b : b + 1], eb[:, 0, :], pw0, cw0, 0, 0, False)]
            max_steps = 2 * Tb + 10
            for _ in range(max_steps):
                if all(x[8] for x in beams):
                    break
                active_idx = [i for i, x in enumerate(beams) if not x[8]]
                finished = [beams[i] for i in range(len(beams)) if beams[i][8]]
                if not active_idx:
                    break
                K = len(active_idx)
                prev_tok = torch.tensor(
                    [beams[i][1][-1] if beams[i][1] else self.vocab.bos_id for i in active_idx],
                    dtype=torch.long,
                    device=src.device,
                )
                h_cat = torch.cat([beams[i][2] for i in active_idx], dim=0)
                ctx_cat = torch.cat([beams[i][3] for i in active_idx], dim=0)
                pw_cat = torch.cat([beams[i][4] for i in active_idx], dim=0)
                cw_cat = torch.cat([beams[i][5] for i in active_idx], dim=0)
                ws_cat = torch.tensor([beams[i][6] for i in active_idx], dtype=torch.long, device=src.device)

                inp = torch.cat([self.tgt_emb(prev_tok), self.ctx_in_proj(ctx_cat)], dim=-1)
                h_new = self.dec_gru(inp, h_cat)
                ctx_new, w_new = self.attend(
                    h_new, eb.expand(K, -1, -1), epb.expand(K, -1, -1), pw_cat, cw_cat, pmb.expand(K, -1),
                    win_start=ws_cat if monotonic_window else None,
                )
                cw_new = cw_cat + w_new
                peaks = w_new.argmax(dim=-1).tolist()
                logits = self.out_proj(torch.cat([h_new, ctx_new], dim=-1)).float()
                logits[:, 0] = -1e9
                logits[:, self.vocab.bos_id] = -1e9
                lps = F.log_softmax(logits, dim=-1)
                top_lp, top_id = lps.topk(beam_size, dim=-1)
                top_lp, top_id = top_lp.tolist(), top_id.tolist()

                cands = list(finished)
                for j, bi in enumerate(active_idx):
                    sc, toks, _, _, _, _, ws, has_p, _ = beams[bi]
                    nws = min(Tb - 1, max(ws, peaks[j])) if monotonic_window else 0
                    hj = h_new[j : j + 1]
                    cj = ctx_new[j : j + 1]
                    wj = w_new[j : j + 1]
                    cwj = cw_new[j : j + 1]
                    for lp, nid in zip(top_lp[j], top_id[j]):
                        nsc = sc + lp
                        if nid == self.vocab.eos_id:
                            if has_p == 0 and len(toks) >= 2:
                                nsc -= 0.8
                            cands.append((nsc, toks, hj, cj, wj, cwj, nws, has_p, True))
                        else:
                            if nid in self.vocab.primary_ids and has_p == 1:
                                nsc -= 1.0
                            np_flag = 1 if (has_p == 1 or nid in self.vocab.primary_ids) else 0
                            cands.append((nsc, toks + (nid,), hj, cj, wj, cwj, nws, np_flag, False))
                beams = sorted(cands, key=lambda x: -x[0])[:beam_size]
            best = max(beams, key=lambda x: x[0])
            results.append(self.vocab.dec_tgt(list(best[1])))
        return results


def build_model(arch: str, vocab: Vocab) -> tuple[nn.Module, int]:
    if arch == "T1_BigHybridTransducer":
        m = HybridBiGRUTransducer(vocab, emb_d=192, gru_h=224, n_attn=3, window=10, edge_cap=8, dropout=0.22)
        m.proj_d = 256
        m.to_d = nn.Linear(448, 256)
        m.blocks = nn.ModuleList([LocalAttnBlock(256, n_heads=8, window=10, ff=768, dropout=0.22) for _ in range(3)])
        m.enc_norm = RMSNorm(256)
        m.enc_proj = nn.Linear(256, 256)
        m.p1_emb = nn.Embedding(vocab.n_ipa + 1, 256)
        m.p2_emb = nn.Embedding(vocab.n_ipa + 1, 256)
        m.pf_emb = nn.Embedding(2, 256)
        m.joint_out = nn.Linear(256, vocab.n_ipa)
        m.ctc_aux = nn.Linear(256, 2 * vocab.n_ipa)
        return m, 256
    if arch == "T2_BigConvBiGRULocAttn":
        return BigConvBiGRULocAttn(vocab, emb_d=192, enc_h=256, num_layers=2, dec_h=384, edge_cap=8, dropout=0.25), 512
    if arch == "T3_BigLocalAttnTransducer":
        return LocalAttnTransducer(vocab, d=256, n_heads=8, n_layers=6, window=10, ff=768, edge_cap=8, dropout=0.22), 256
    if arch == "T4_Big3LConvBiGRULocAttn":
        return BigConvBiGRULocAttn(vocab, emb_d=192, enc_h=224, num_layers=3, dec_h=384, edge_cap=8, dropout=0.25), 448
    if arch == "S_CompactHybridTransducer":
        return HybridBiGRUTransducer(vocab, emb_d=128, gru_h=112, n_attn=2, window=8, edge_cap=8, dropout=0.16), 160
    if arch == "S_CompactConvBiGRULocAttn":
        return BigConvBiGRULocAttn(vocab, emb_d=128, enc_h=128, num_layers=2, dec_h=224, edge_cap=8, dropout=0.16), 256
    if arch == "I_Inkling2_CrossPassTransducer":
        return (
            Inkling2CrossPassTransducer(
                vocab, d=176, n_heads=8, core_blocks=2, n_loops=3, window=8, ff=448, edge_cap=8, gate_rank=32, dropout=0.18
            ),
            176,
        )
    if arch == "I_Inkling2_Student":
        return (
            Inkling2CrossPassTransducer(
                vocab, d=160, n_heads=8, core_blocks=2, n_loops=3, window=8, ff=416, edge_cap=8, gate_rank=32, dropout=0.15
            ),
            160,
        )
    if arch == "G_GLM54_LoopTransducer":
        return (
            GLM54LoopTransducer(
                vocab, d=192, n_heads=6, core_blocks=2, n_loops=2, window=8, ff=512, edge_cap=8, dropout=0.18
            ),
            192,
        )
    if arch == "R_RecursiveWideTransducer":
        return (
            RecursiveLocalAttnTransducer(
                vocab, d=224, n_heads=7, n_unique_blocks=2, n_loops=3, window=8, ff=672, edge_cap=8, dropout=0.18
            ),
            224,
        )
    raise ValueError(f"Unknown arch: {arch}")


def collate_cmu(batch, vocab: Vocab, arpa_stoi: dict[str, int], device: torch.device):
    ss = [vocab.enc_src(w) for w, _ in batch]
    ts = [[arpa_stoi[p] for p in ph] for _, ph in batch]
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


def train_with_cmu(
    name: str,
    arch: str,
    train_pairs: list[tuple[str, str]],
    dev_pairs: list[tuple[str, str]],
    test_pairs: list[tuple[str, str]],
    ultralong_pairs: list[tuple[str, str]],
    cmu_pairs: list[tuple[str, list[str]]],
    arpa_vocab: list[str],
    vocab: Vocab,
    out_dir: Path,
    device: torch.device,
    epochs: int = 55,
    bs: int = 256,
    lr: float = 1.6e-3,
    wd: float = 0.04,
    cmu_weight: float = 0.25,
    seed: int = 42,
    extra_distill: list[tuple[str, str]] | None = None,
    model_builder: Callable[[str, Vocab], tuple[nn.Module, int]] | None = None,
):
    torch.manual_seed(seed)
    random.seed(seed)
    arpa_stoi = {p: i + 1 for i, p in enumerate(arpa_vocab)}
    builder = model_builder or build_model
    core, enc_dim = builder(arch, vocab)
    wrapper = WithCmuAux(core, enc_dim, len(arpa_vocab)).to(device)
    n_params = sum(p.numel() for p in core.parameters())
    print(
        f"[{name}] arch={arch} core_params={n_params:,} (INT8={n_params / 1024:.0f} KB) wd={wd} "
        f"train={len(train_pairs)} distill={len(extra_distill) if extra_distill else 0} cmu={len(cmu_pairs)}",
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
        [{"params": decay_p, "weight_decay": wd}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.98),
    )

    if extra_distill:
        est_epoch_items = len(train_pairs) * 2 + int(len(train_pairs) * 0.12) + len(extra_distill)
    else:
        est_epoch_items = len(train_pairs) + int(len(train_pairs) * 0.12)
    total_steps = epochs * math.ceil(est_epoch_items / bs)
    warmup_steps = min(600, total_steps // 15)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(seed + 100)
    t0 = time.time()
    best_dev_wer = 999.0
    best_state = None
    step = 0
    cmu_idx = 0
    cmu_shuf = list(cmu_pairs)
    rng.shuffle(cmu_shuf)

    for ep in range(1, epochs + 1):
        wrapper.train()
        n_comp = int(len(train_pairs) * 0.12)
        comps = make_safe_compounds(train_pairs, n_comp, min_len=14, max_len=56, seed=seed * 31 + ep * 997)
        if extra_distill:
            epoch_data = train_pairs + train_pairs + comps + extra_distill
        else:
            epoch_data = train_pairs + comps
        batches = make_length_bucketed_batches(epoch_data, bs, rng)
        ep_loss = 0.0
        for chunk in batches:
            s_t, s_len, t_t, t_len = collate(chunk, vocab, device)
            opt.zero_grad(set_to_none=True)
            loss = core.forward_loss(s_t, s_len, t_t, t_len)

            if cmu_weight > 0.0 and cmu_shuf:
                if cmu_idx + bs > len(cmu_shuf):
                    rng.shuffle(cmu_shuf)
                    cmu_idx = 0
                c_chunk = cmu_shuf[cmu_idx : cmu_idx + bs]
                cmu_idx += bs
                cs_t, cs_len, ct_t, ct_len = collate_cmu(c_chunk, vocab, arpa_stoi, device)
                loss = loss + cmu_weight * wrapper.forward_cmu_loss(cs_t, cs_len, ct_t, ct_len)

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

        if ep % 10 == 0 or ep == epochs:
            orig = {k: v.detach().clone() for k, v in core.named_parameters()}
            with torch.no_grad():
                for k, v in core.named_parameters():
                    v.copy_(ema_params[k].to(v.dtype))
            m = evaluate(core, dev_pairs, vocab, device, core.decode_greedy)
            print(
                f"[{name}] ep={ep:3d}/{epochs} loss={ep_loss / len(batches):.4f} "
                f"dev_WER={m['wer']:.2f}% dev_PER={m['per']:.2f}% dev_LONG_PER={m['long_per']:.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )
            if m["wer"] < best_dev_wer:
                best_dev_wer = m["wer"]
                best_state = {k: v.detach().clone().cpu() for k, v in core.state_dict().items()}
                torch.save(
                    {
                        "arch": arch,
                        "state_dict": best_state,
                        "dev_wer": best_dev_wer,
                        "src_itos": vocab.src_itos,
                        "tgt_itos": vocab.tgt_itos,
                    },
                    out_dir / f"{name}.pt",
                )
            with torch.no_grad():
                for k, v in core.named_parameters():
                    v.copy_(orig[k])

    assert best_state is not None
    core.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    res_g = evaluate(core, test_pairs, vocab, device, core.decode_greedy)
    res_b = evaluate(core, test_pairs, vocab, device, lambda s, l: core.decode_beam(s, l, beam_size=4), bs=64)
    res_u = evaluate(core, ultralong_pairs, vocab, device, core.decode_greedy)
    print(f"\n================ {name} FINAL ({time.time() - t0:.1f}s) ================")
    print(
        f"SD Test (greedy): WER={res_g['wer']:.2f}% PER={res_g['per']:.2f}% "
        f"(ns={res_g['wer_ns']:.2f}%/{res_g['per_ns']:.2f}%) | LONG>=12: WER={res_g['long_wer']:.2f}% PER={res_g['long_per']:.2f}%"
    )
    print(
        f"SD Test (beam4):  WER={res_b['wer']:.2f}% PER={res_b['per']:.2f}% "
        f"(ns={res_b['wer_ns']:.2f}%/{res_b['per_ns']:.2f}%) | LONG>=12: WER={res_b['long_wer']:.2f}% PER={res_b['long_per']:.2f}%"
    )
    print(f"UltraLong 24..60: PER={res_u['per']:.2f}% PER_ns={res_u['per_ns']:.2f}% cat={res_u['catastrophic']}")
    print("=================================================================\n", flush=True)


@torch.no_grad()
def run_ensemble_distill(
    out_dir: Path,
    teacher_names: list[str],
    vocab: Vocab,
    splits: dict,
    ext: dict,
    device: torch.device,
    pool_name: str = "distill_pool_phase2_sd.json",
):
    if not teacher_names:
        raise ValueError("At least one teacher checkpoint name is required")
    seen_paths: set[Path] = set()
    resolved_ckpts: list[tuple[str, Path]] = []
    missing: list[str] = []
    for tn in teacher_names:
        p = out_dir / f"{tn}.pt"
        if not p.exists():
            missing.append(str(p))
            continue
        rp = p.resolve()
        if rp in seen_paths:
            raise ValueError(f"Duplicate teacher checkpoint path: {rp}")
        seen_paths.add(rp)
        resolved_ckpts.append((tn, p))
    if missing:
        raise FileNotFoundError(f"Missing requested teacher checkpoint(s): {', '.join(missing)}")
    teachers = []
    for tn, p in resolved_ckpts:
        ckpt = torch.load(p, map_location=device, weights_only=True)
        m, _ = build_model(ckpt["arch"], vocab)
        m.load_state_dict(ckpt["state_dict"])
        m.to(device).eval()
        teachers.append((tn, m))
        print(f"Loaded teacher {tn} (arch={ckpt['arch']}, dev_wer={ckpt['dev_wer']:.2f}%)", flush=True)

    def ensemble_predict(words: list[str], bs: int = 128, use_beam: bool = True):
        all_preds: list[list[str]] = [[] for _ in teachers]
        for ti, (tn, m) in enumerate(teachers):
            t0 = time.time()
            for i in range(0, len(words), bs):
                chunk = [(w, "b") for w in words[i : i + bs]]
                s_t, s_len, _, _ = collate(chunk, vocab, device)
                if use_beam and hasattr(m, "decode_beam"):
                    hyps = m.decode_beam(s_t, s_len, beam_size=4)
                else:
                    hyps = m.decode_greedy(s_t, s_len)
                all_preds[ti].extend(hyps)
            print(f"  Teacher {tn} predicted {len(words)} words in {time.time() - t0:.1f}s", flush=True)

        voted = []
        agreements = []
        for idx in range(len(words)):
            c = Counter(all_preds[ti][idx] for ti in range(len(teachers)))
            best_hyp, cnt = c.most_common(1)[0]
            voted.append(best_hyp)
            agreements.append(cnt)
        return voted, agreements

    test_pairs = splits["sd_test"]
    test_words = [w for w, _ in test_pairs]
    ens_hyps, ens_agree = ensemble_predict(test_words, bs=128, use_beam=True)
    tot_w = err_w = err_ns = tot_p = err_p = tot_p_ns = err_p_ns = 0
    long_w = long_err_w = long_p = long_err_p = 0
    for (w, ref), hyp in zip(test_pairs, ens_hyps):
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
    print(f"\n================ {len(teachers)}-TEACHER ENSEMBLE ON SD_TEST (n={tot_w}) ================")
    print(
        f"Ensemble: WER={100 * err_w / tot_w:.2f}% PER={100 * err_p / tot_p:.2f}% "
        f"(no-stress: WER={100 * err_ns / tot_w:.2f}% PER={100 * err_p_ns / tot_p_ns:.2f}%)"
    )
    print(f"LONG>=12 (n={long_w}): WER={100 * long_err_w / long_w:.2f}% PER={100 * long_err_p / long_p:.2f}%")
    print(f"Agreement distribution on sd_test: {dict(Counter(ens_agree))}")

    oov_words = ext["oov_sd_safe"]
    print(f"\nLabeling {len(oov_words)} real OOV words with {len(teachers)} teachers...", flush=True)
    oov_hyps, oov_agree = ensemble_predict(oov_words, bs=512, use_beam=False)
    print(f"OOV agreement distribution: {dict(Counter(oov_agree))}")
    min_agree = max(3, len(teachers) - 1) if len(teachers) >= 3 else len(teachers)
    distill_pairs = [
        [w, h]
        for w, h, a in zip(oov_words, oov_hyps, oov_agree)
        if a >= min_agree and len(h) >= 2 and "ˈ" in h
    ]
    print(f"Kept {len(distill_pairs)} high-confidence OOV distillation pairs (agree >= {min_agree}/{len(teachers)})!", flush=True)
    if not distill_pairs:
        raise RuntimeError(
            f"Consensus distillation produced 0 pairs (min_agree={min_agree}/{len(teachers)}); "
            f"refusing to overwrite {pool_name}"
        )
    out_file = out_dir / pool_name
    atomic_write_text(out_file, json.dumps(distill_pairs))
    print(f"Saved {out_file}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lexicon", type=Path, default=None)
    ap.add_argument("--stage", required=True, choices=["teacher", "ensemble", "student"])
    ap.add_argument("--name", default="")
    ap.add_argument("--arch", default="")
    ap.add_argument("--teachers", default="T1,T2,T3,T4")
    ap.add_argument("--pool", default="distill_pool_phase2_sd.json", help="Distillation pool filename inside --out")
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.stage in ("teacher", "student") and (not args.name or not args.arch):
        ap.error(f"--name and --arch are required for --stage {args.stage}")

    out_dir = args.out
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = read_lexicon(args.lexicon or default_lexicon_path())
    vocab = Vocab(pairs)
    splits = build_splits(pairs, out_dir)
    ext = json.loads((out_dir / "external_corpora.json").read_text(encoding="utf-8"))

    if args.stage == "teacher":
        train_with_cmu(
            args.name, args.arch,
            splits["sd_train"], splits["sd_dev"], splits["sd_test"], splits["ultralong_test"],
            ext["cmu_sd_safe"], ext["arpa_vocab"], vocab, out_dir, device,
            epochs=args.epochs, bs=256, lr=1.6e-3, wd=args.wd, cmu_weight=0.25, seed=args.seed,
        )
    elif args.stage == "ensemble":
        tnames = [x.strip() for x in args.teachers.split(",") if x.strip()]
        run_ensemble_distill(out_dir, tnames, vocab, splits, ext, device, pool_name=args.pool)
    elif args.stage == "student":
        distill_pairs = [tuple(x) for x in json.loads((out_dir / args.pool).read_text(encoding="utf-8"))]
        if not distill_pairs:
            raise RuntimeError(f"Empty distillation pool: {out_dir / args.pool}")
        train_with_cmu(
            args.name, args.arch,
            splits["sd_train"], splits["sd_dev"], splits["sd_test"], splits["ultralong_test"],
            ext["cmu_sd_safe"], ext["arpa_vocab"], vocab, out_dir, device,
            epochs=args.epochs, bs=256, lr=1.8e-3, wd=args.wd, cmu_weight=0.20, seed=args.seed,
            extra_distill=distill_pairs,
        )


if __name__ == "__main__":
    main()
