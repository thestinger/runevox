#!/usr/bin/env python3
"""
Candidate G: Loop Transformer G2P (Unique Entry + 2x Looped Core with
Independent Per-Token Gated Progressive Updates + Unique Exit + Stateless Monotonic Transducer).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.g2p_v2.bakeoff import (
    LocalAttnBlock,
    RMSNorm,
    Vocab,
    build_splits,
    default_lexicon_path,
    edge_distance_ids,
    read_lexicon,
    rnnt_loss_pytorch,
)


class GLM54LoopTransducer(nn.Module):
    def __init__(
        self,
        vocab: Vocab,
        d: int = 208,
        n_heads: int = 8,
        core_blocks: int = 2,
        n_loops: int = 2,
        window: int = 8,
        ff: int = 576,
        edge_cap: int = 8,
        dropout: float = 0.18,
    ):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.n_loops = n_loops
        self.edge_cap = edge_cap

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
        self.loop_x_norm = nn.ModuleList([RMSNorm(d) for _ in range(n_loops)])
        self.loop_d_norm = nn.ModuleList([RMSNorm(d) for _ in range(n_loops)])
        self.loop_gates = nn.ModuleList([nn.Linear(2 * d, d) for _ in range(n_loops)])
        for k, g in enumerate(self.loop_gates):
            nn.init.zeros_(g.weight)
            nn.init.constant_(g.bias, 0.0 if k == 0 else -1.5)

        self.iter_emb = nn.Parameter(torch.randn(n_loops, 1, 1, d) * 0.02)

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
        x = self.emb_drop(self.emb_norm(self.src_emb(src) + self.left_emb(l_id) + self.right_emb(r_id)))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = x + self.entry_pw(F.silu(self.entry_dw(self.entry_norm(x).transpose(1, 2)).transpose(1, 2)))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        packed = nn.utils.rnn.pack_padded_sequence(x, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        g_out, _ = self.entry_bigru(packed)
        g_out, _ = nn.utils.rnn.pad_packed_sequence(g_out, batch_first=True, total_length=T)
        x = x + g_out

        for k in range(self.n_loops):
            h = x + self.iter_emb[k].squeeze(0)
            for blk in self.core:
                h = blk(h, pad_mask)
            delta = h - x
            gate = torch.sigmoid(
                self.loop_gates[k](torch.cat([self.loop_x_norm[k](x), self.loop_d_norm[k](delta)], dim=-1))
            )
            x = x + gate * delta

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


def main():
    from research.g2p_v2 import train_phase2 as tp2

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lexicon", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=606)
    args = ap.parse_args()

    out_dir = args.out
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = read_lexicon(args.lexicon or default_lexicon_path())
    vocab = Vocab(pairs)
    splits = build_splits(pairs, out_dir)
    ext = json.loads((out_dir / "external_corpora.json").read_text(encoding="utf-8"))
    tp2.train_with_cmu(
        "G_GLM54_LoopTransducer",
        "G_GLM54_LoopTransducer",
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
        lr=1.6e-3,
        cmu_weight=0.25,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
