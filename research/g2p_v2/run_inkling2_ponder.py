#!/usr/bin/env python3
"""
RuneVox G2P v2 — Learned Adaptive Recursivity (PonderNet) on Inkling 2 Mini.

Architecture shipped in `g2p-v2.tensors`:
  - Compact backbone (d=160, 8 heads, 2 core blocks, ff=416, gate_rank=32 -> ~1.14M params)
  - Learned per-word halting gate across K in {1..K_max} (`halt_threshold` default 0.50)
  - Exact differentiable PonderNet expected RNN-T + aux CTC + TruncGeom KL objective
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.g2p_v2 import train_phase2 as tp2
from research.g2p_v2.bakeoff import (
    LocalAttnBlock,
    RMSNorm,
    Vocab,
    build_splits,
    collate,
    default_lexicon_path,
    edit_distance,
    edge_distance_ids,
    read_lexicon,
    strip_stress,
)
from research.g2p_v2.run_ensemble_and_student import fake_quantize_model_int8
from research.g2p_v2.run_inkling2 import CrossPassController


def rnnt_loss_per_example(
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

    return -final_ll / tgt_lens.clamp(min=1).float()


class Inkling2PonderTransducer(nn.Module):
    def __init__(
        self,
        vocab: Vocab,
        d: int = 160,
        n_heads: int = 8,
        core_blocks: int = 2,
        k_max: int = 5,
        window: int = 8,
        ff: int = 416,
        edge_cap: int = 8,
        gate_rank: int = 32,
        dropout: float = 0.15,
        prior_p: float = 0.30,
        kl_beta: float = 0.025,
    ):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.k_max = k_max
        self.edge_cap = edge_cap
        self.prior_p = prior_p
        self.kl_beta = kl_beta
        self.infer_halt_threshold = 0.50
        self.infer_fixed_k: int | None = None

        self.src_emb = nn.Embedding(len(vocab.src_itos), d, padding_idx=0)
        self.left_emb = nn.Embedding(edge_cap + 1, d)
        self.right_emb = nn.Embedding(edge_cap + 1, d)
        self.emb_norm = RMSNorm(d)
        self.emb_drop = nn.Dropout(0.10)

        self.entry_dw = nn.Conv1d(d, d, kernel_size=5, padding=2, groups=d)
        self.entry_pw = nn.Linear(d, d)
        self.entry_norm = RMSNorm(d)
        self.entry_bigru = nn.GRU(d, d // 2, num_layers=1, batch_first=True, bidirectional=True)

        self.core = nn.ModuleList(
            [LocalAttnBlock(d, n_heads, window, ff, dropout) for _ in range(core_blocks)]
        )
        self.controllers = nn.ModuleList([CrossPassController(d, rank=gate_rank) for _ in range(core_blocks)])

        self.halt_norm = RMSNorm(d)
        self.halt_proj = nn.Linear(2 * d, 1)
        self.halt_step_bias = nn.Parameter(torch.zeros(k_max))
        nn.init.zeros_(self.halt_proj.weight)
        init_logit = math.log(prior_p / (1.0 - prior_p))
        nn.init.constant_(self.halt_proj.bias, init_logit)

        raw_prior = torch.tensor([(1.0 - prior_p) ** k * prior_p for k in range(k_max)], dtype=torch.float32)
        raw_prior = raw_prior / raw_prior.sum()
        self.register_buffer("log_prior", torch.log(raw_prior))

        self.exit_block = LocalAttnBlock(d, n_heads, window, ff, dropout)
        self.enc_norm = RMSNorm(d)

        self.enc_proj = nn.Linear(d, d)
        self.p1_emb = nn.Embedding(vocab.n_ipa + 1, d)
        self.p2_emb = nn.Embedding(vocab.n_ipa + 1, d)
        self.pf_emb = nn.Embedding(2, d)
        self.joint_out = nn.Linear(d, vocab.n_ipa)
        self.ctc_aux = nn.Linear(d, 2 * vocab.n_ipa)

    def _entry(self, src: torch.Tensor, src_lens: torch.Tensor):
        _, T = src.shape
        pad_mask = src == 0
        l_id, r_id = edge_distance_ids(src_lens, T, self.edge_cap, src.device)
        x = self.emb_drop(self.emb_norm(self.src_emb(src) + self.left_emb(l_id) + self.right_emb(r_id)))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = x + self.entry_pw(F.silu(self.entry_dw(self.entry_norm(x).transpose(1, 2)).transpose(1, 2)))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        packed = nn.utils.rnn.pack_padded_sequence(x, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        g_out, _ = self.entry_bigru(packed)
        g_out, _ = nn.utils.rnn.pad_packed_sequence(g_out, batch_first=True, total_length=T)
        h_entry = x + g_out
        return h_entry, pad_mask

    def _halt_prob(self, h: torch.Tensor, pad_mask: torch.Tensor, src_lens: torch.Tensor, step_k: int) -> torch.Tensor:
        hn = self.halt_norm(h)
        valid = (~pad_mask).unsqueeze(-1)
        h_mean = (hn * valid).sum(dim=1) / src_lens.clamp(min=1).unsqueeze(-1).to(hn.dtype)
        h_max = hn.masked_fill(~valid, -1e4).max(dim=1).values
        feat = torch.cat([h_mean, h_max], dim=-1)
        logit = self.halt_proj(feat).squeeze(-1) + self.halt_step_bias[step_k]
        return torch.sigmoid(logit.float())

    def encode_all_passes(self, src: torch.Tensor, src_lens: torch.Tensor):
        B = src.shape[0]
        h_entry, pad_mask = self._entry(src, src_lens)
        prev_stack = None
        pass_hs = []
        q_list = []
        remain = torch.ones(B, device=src.device, dtype=torch.float32)

        for k in range(self.k_max):
            h = h_entry
            pass_outputs = []
            for li, blk in enumerate(self.core):
                if prev_stack is not None:
                    h = self.controllers[li](h, prev_stack)
                h = blk(h, pad_mask)
                pass_outputs.append(h)
            prev_stack = torch.stack(pass_outputs, dim=2)
            pass_hs.append(h)

            if k < self.k_max - 1:
                lam_k = self._halt_prob(h, pad_mask, src_lens, k)
                q_k = lam_k * remain
                remain = remain * (1.0 - lam_k)
            else:
                q_k = remain
            q_list.append(q_k)

        q = torch.stack(q_list, dim=0)
        return pass_hs, q, pad_mask

    def encode_adaptive(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
        halt_threshold: float | None = None,
        fixed_k: int | None = None,
    ):
        B, _ = src.shape
        thresh = self.infer_halt_threshold if halt_threshold is None else halt_threshold
        fk = self.infer_fixed_k if fixed_k is None else fixed_k
        h_entry, pad_mask = self._entry(src, src_lens)

        if fk is not None:
            prev_stack = None
            h = h_entry
            for _k in range(fk):
                h = h_entry
                pass_outputs = []
                for li, blk in enumerate(self.core):
                    if prev_stack is not None:
                        h = self.controllers[li](h, prev_stack)
                    h = blk(h, pad_mask)
                    pass_outputs.append(h)
                prev_stack = torch.stack(pass_outputs, dim=2)
            enc = self.enc_norm(self.exit_block(h, pad_mask))
            k_used = torch.full((B,), fk, dtype=torch.long, device=src.device)
            return enc, k_used

        chosen_h = torch.zeros_like(h_entry)
        halted = torch.zeros(B, dtype=torch.bool, device=src.device)
        k_used = torch.full((B,), self.k_max, dtype=torch.long, device=src.device)
        remain = torch.ones(B, device=src.device, dtype=torch.float32)
        cdf = torch.zeros(B, device=src.device, dtype=torch.float32)
        prev_stack = None

        for k in range(self.k_max):
            h = h_entry
            pass_outputs = []
            for li, blk in enumerate(self.core):
                if prev_stack is not None:
                    h = self.controllers[li](h, prev_stack)
                h = blk(h, pad_mask)
                pass_outputs.append(h)
            prev_stack = torch.stack(pass_outputs, dim=2)

            if k < self.k_max - 1:
                lam_k = self._halt_prob(h, pad_mask, src_lens, k)
                q_k = lam_k * remain
                remain = remain * (1.0 - lam_k)
                cdf = cdf + q_k
                newly_halted = (~halted) & (cdf >= thresh)
            else:
                newly_halted = ~halted

            if newly_halted.any():
                chosen_h[newly_halted] = h[newly_halted]
                k_used[newly_halted] = k + 1
                halted = halted | newly_halted
                if halted.all():
                    break

        enc = self.enc_norm(self.exit_block(chosen_h, pad_mask))
        return enc, k_used

    def encode(self, src: torch.Tensor, src_lens: torch.Tensor) -> torch.Tensor:
        if self.training:
            enc, _ = self.encode_adaptive(src, src_lens, fixed_k=3)
            return enc
        enc, _ = self.encode_adaptive(src, src_lens)
        return enc

    def forward_loss(self, src, src_lens, tgt, tgt_lens):
        B, T = src.shape
        U = tgt.shape[1]
        K = self.k_max
        with torch.amp.autocast(src.device.type, dtype=torch.bfloat16, enabled=(src.device.type == "cuda")):
            pass_hs, q, pad_mask = self.encode_all_passes(src, src_lens)
            h_cat = torch.cat(pass_hs, dim=0)
            pm_cat = pad_mask.repeat(K, 1)
            enc_cat = self.enc_norm(self.exit_block(h_cat, pm_cat))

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
            pred_h_cat = pred_h.repeat(K, 1, 1)

            enc_h_cat = self.enc_proj(enc_cat)
            joint = torch.tanh(enc_h_cat.unsqueeze(2) + pred_h_cat.unsqueeze(1))
            logits = self.joint_out(joint)
            ctc_logits = self.ctc_aux(enc_cat).view(K * B, T * 2, self.vocab.n_ipa)

        log_probs = F.log_softmax(logits.float(), dim=-1)
        rnnt_kb = rnnt_loss_per_example(
            log_probs, tgt.repeat(K, 1), src_lens.repeat(K), tgt_lens.repeat(K), blank=0
        ).view(K, B)

        ctc_lp = F.log_softmax(ctc_logits.float(), dim=-1).transpose(0, 1)
        ctc_kb = F.ctc_loss(
            ctc_lp, tgt.repeat(K, 1), src_lens.repeat(K) * 2, tgt_lens.repeat(K),
            blank=0, reduction="none", zero_infinity=True,
        ) / tgt_lens.repeat(K).clamp(min=1).float()
        ctc_kb = ctc_kb.view(K, B)

        rec_loss = (q * (rnnt_kb + 0.2 * ctc_kb)).sum(dim=0).mean()
        kl_loss = (q * (torch.log(q.clamp(min=1e-7)) - self.log_prior.unsqueeze(1))).sum(dim=0).mean()
        return rec_loss + self.kl_beta * kl_loss

    @torch.no_grad()
    def _decode_greedy_from_enc(self, enc: torch.Tensor, src_lens: torch.Tensor, max_per_frame: int = 3):
        enc_h = self.enc_proj(enc).float().cpu()
        B = enc.shape[0]
        p1_w = self.p1_emb.weight.float().cpu()
        p2_w = self.p2_emb.weight.float().cpu()
        pf_w = self.pf_emb.weight.float().cpu()
        out_wt = self.joint_out.weight.float().cpu().t().contiguous()
        out_b = self.joint_out.bias.float().cpu()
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
                    nid = int((j @ out_wt + out_b).argmax().item())
                    if nid == 0:
                        break
                    hyps.append(nid)
                    prev_a, a = a, nid
                    if nid in self.vocab.primary_ids:
                        f = 1
            results.append(self.vocab.dec_tgt(hyps))
        return results

    @torch.no_grad()
    def decode_greedy(self, src: torch.Tensor, src_lens: torch.Tensor, max_per_frame: int = 3):
        enc, _ = self.encode_adaptive(src, src_lens)
        return self._decode_greedy_from_enc(enc, src_lens, max_per_frame=max_per_frame)

    @torch.no_grad()
    def decode_beam(self, src: torch.Tensor, src_lens: torch.Tensor, beam_size: int = 4, max_per_frame: int = 3):
        enc, _ = self.encode_adaptive(src, src_lens)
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


@torch.no_grad()
def analyze_adaptive(
    model: Inkling2PonderTransducer,
    pairs: list[tuple[str, str]],
    vocab: Vocab,
    device: torch.device,
    halt_threshold: float | None = 0.50,
    fixed_k: int | None = None,
    use_beam: bool = False,
    bs: int = 128,
):
    model.eval()
    model.infer_halt_threshold = 0.50 if halt_threshold is None else halt_threshold
    model.infer_fixed_k = fixed_k
    ks: list[int] = []
    hyps: list[str] = []
    for i in range(0, len(pairs), bs):
        chunk = pairs[i : i + bs]
        s_t, s_len, _, _ = collate(chunk, vocab, device)
        enc, k_used = model.encode_adaptive(s_t, s_len, halt_threshold=halt_threshold, fixed_k=fixed_k)
        ks.extend(k_used.cpu().tolist())
        if use_beam:
            hyps.extend(model.decode_beam(s_t, s_len, beam_size=4))
        else:
            hyps.extend(model._decode_greedy_from_enc(enc, s_len))

    tot_w = err_w = err_ns = tot_p = err_p = tot_p_ns = err_p_ns = 0
    long_w = long_err_w = long_p = long_err_p = 0
    cat = 0
    by_len_k: dict[str, list[int]] = {"2-6": [], "7-11": [], "12-17": [], "18+": []}
    k_correct: list[int] = []
    k_wrong: list[int] = []
    for (w, ref), hyp, k in zip(pairs, hyps, ks):
        tot_w += 1
        wrong = int(hyp != ref)
        err_w += wrong
        (k_wrong if wrong else k_correct).append(k)
        r_ns, h_ns = strip_stress(ref), strip_stress(hyp)
        err_ns += int(h_ns != r_ns)
        d = edit_distance(hyp, ref)
        tot_p += len(ref)
        err_p += d
        tot_p_ns += len(r_ns)
        err_p_ns += edit_distance(h_ns, r_ns)
        if len(w) <= 6:
            by_len_k["2-6"].append(k)
        elif len(w) <= 11:
            by_len_k["7-11"].append(k)
        elif len(w) <= 17:
            by_len_k["12-17"].append(k)
        else:
            by_len_k["18+"].append(k)
        if len(w) >= 12:
            long_w += 1
            long_err_w += wrong
            long_p += len(ref)
            long_err_p += d
        if len(ref) > 0 and not (0.6 <= len(hyp) / len(ref) <= 1.4):
            cat += 1

    return {
        "mean_k": sum(ks) / max(1, len(ks)),
        "k_hist": dict(sorted(Counter(ks).items())),
        "by_len_k": {b: (sum(v) / len(v) if v else 0.0) for b, v in by_len_k.items()},
        "mean_k_correct": sum(k_correct) / max(1, len(k_correct)),
        "mean_k_wrong": sum(k_wrong) / max(1, len(k_wrong)),
        "wer": 100.0 * err_w / max(1, tot_w),
        "per": 100.0 * err_p / max(1, tot_p),
        "wer_ns": 100.0 * err_ns / max(1, tot_w),
        "per_ns": 100.0 * err_p_ns / max(1, tot_p_ns),
        "long_wer": 100.0 * long_err_w / max(1, long_w),
        "long_per": 100.0 * long_err_p / max(1, long_p),
        "cat": cat,
    }


def build_ponder(arch: str, vocab: Vocab, prior_p: float = 0.30, kl_beta: float = 0.025) -> tuple[nn.Module, int]:
    if arch == "I_Inkling2_Ponder":
        return (
            Inkling2PonderTransducer(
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
                prior_p=prior_p,
                kl_beta=kl_beta,
            ),
            160,
        )
    return tp2.build_model(arch, vocab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lexicon", type=Path, default=None)
    ap.add_argument("--name", default="S_Inkling2_PonderNet")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--wd", type=float, default=0.22)
    ap.add_argument("--prior-p", type=float, default=0.30)
    ap.add_argument("--kl-beta", type=float, default=0.025)
    ap.add_argument("--seed", type=int, default=929)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = read_lexicon(args.lexicon or default_lexicon_path())
    vocab = Vocab(pairs)
    splits = build_splits(pairs, out_dir)
    if not args.eval_only:
        ext = json.loads((out_dir / "external_corpora.json").read_text(encoding="utf-8"))
        distill_pairs = [tuple(x) for x in json.loads((out_dir / "distill_pool_sd.json").read_text(encoding="utf-8"))]
        if not distill_pairs:
            raise RuntimeError(f"Empty distillation pool: {out_dir / 'distill_pool_sd.json'}")
        tp2.train_with_cmu(
            args.name,
            "I_Inkling2_Ponder",
            splits["sd_train"],
            splits["sd_dev"],
            splits["sd_test"],
            splits["ultralong_test"],
            ext["cmu_sd_safe"],
            ext["arpa_vocab"],
            vocab,
            out_dir,
            device,
            epochs=args.epochs,
            bs=256,
            lr=1.8e-3,
            wd=args.wd,
            cmu_weight=0.20,
            seed=args.seed,
            extra_distill=distill_pairs,
            model_builder=lambda arch, v: build_ponder(arch, v, prior_p=args.prior_p, kl_beta=args.kl_beta),
        )

    ckpt = torch.load(out_dir / f"{args.name}.pt", map_location=device, weights_only=True)
    m, _ = build_ponder("I_Inkling2_Ponder", vocab, prior_p=args.prior_p, kl_beta=args.kl_beta)
    assert isinstance(m, Inkling2PonderTransducer)
    m.load_state_dict(ckpt["state_dict"])
    m.to(device).eval()

    print(f"\n================ {args.name} ADAPTIVE HALTING ANALYSIS (FP32) ================")
    for th in [0.35, 0.50, 0.65, 0.80, 0.90]:
        r = analyze_adaptive(m, splits["sd_test"], vocab, device, halt_threshold=th, use_beam=True)
        ru = analyze_adaptive(m, splits["ultralong_test"], vocab, device, halt_threshold=th, use_beam=False)
        print(
            f"  [Adaptive th={th:.2f}] meanK={r['mean_k']:.2f} hist={r['k_hist']} | "
            f"SD(b4): WER={r['wer']:.2f}% PER={r['per']:.2f}% (ns={r['wer_ns']:.2f}%/{r['per_ns']:.2f}%) | "
            f"LONG: {r['long_wer']:.2f}%/{r['long_per']:.2f}% | "
            f"UL: PER={ru['per']:.2f}% (meanK_UL={ru['mean_k']:.2f}) cat={ru['cat']}",
            flush=True,
        )
        if abs(th - 0.50) < 1e-6:
            print(
                f"    -> meanK by length: { {k: round(v, 2) for k, v in r['by_len_k'].items()} } | "
                f"correct={r['mean_k_correct']:.2f} vs wrong={r['mean_k_wrong']:.2f}",
                flush=True,
            )

    print(f"\n================ {args.name} FIXED-K SWEEP (FP32, beam4) ================")
    for fk in [1, 2, 3, 4, 5]:
        r = analyze_adaptive(m, splits["sd_test"], vocab, device, fixed_k=fk, use_beam=True)
        ru = analyze_adaptive(m, splits["ultralong_test"], vocab, device, fixed_k=fk, use_beam=False)
        print(
            f"  [Fixed K={fk}] SD(b4): WER={r['wer']:.2f}% PER={r['per']:.2f}% | "
            f"LONG: {r['long_wer']:.2f}%/{r['long_per']:.2f}% | UL: PER={ru['per']:.2f}% cat={ru['cat']}",
            flush=True,
        )

    qb, fb = fake_quantize_model_int8(m)
    print(f"\n=== {args.name} Storage: INT8={qb / 1024:.1f}KB + FP16={fb / 1024:.1f}KB => TOTAL={(qb + fb) / 1024:.1f} KB ===")
    for th in [0.50, 0.65, 0.80]:
        r = analyze_adaptive(m, splits["sd_test"], vocab, device, halt_threshold=th, use_beam=True)
        ru = analyze_adaptive(m, splits["ultralong_test"], vocab, device, halt_threshold=th, use_beam=False)
        print(
            f"  [INT8 Adaptive th={th:.2f}] meanK={r['mean_k']:.2f} | "
            f"SD(b4): WER={r['wer']:.2f}% PER={r['per']:.2f}% (ns={r['wer_ns']:.2f}%/{r['per_ns']:.2f}%) | "
            f"LONG: {r['long_wer']:.2f}%/{r['long_per']:.2f}% | UL: PER={ru['per']:.2f}% cat={ru['cat']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
