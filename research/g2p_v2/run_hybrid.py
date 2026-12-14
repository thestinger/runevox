#!/usr/bin/env python3
"""Candidate D: Hybrid Conv+BiGRU Encoder + Stateless Monotonic Transducer Decoder."""
from __future__ import annotations

import argparse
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
    train_candidate,
)


class HybridBiGRUTransducer(nn.Module):
    """Combines Conv+BiGRU encoder with stateless monotonic RNN-T transducer."""

    def __init__(self, vocab: Vocab, emb_d=144, gru_h=128, n_attn=2, window=8, edge_cap=8, dropout=0.20):
        super().__init__()
        self.vocab = vocab
        self.edge_cap = edge_cap
        d = gru_h * 2
        self.src_emb = nn.Embedding(len(vocab.src_itos), emb_d, padding_idx=0)
        self.left_emb = nn.Embedding(edge_cap + 1, emb_d)
        self.right_emb = nn.Embedding(edge_cap + 1, emb_d)
        self.emb_norm = RMSNorm(emb_d)
        self.emb_drop = nn.Dropout(0.10)

        self.dw1 = nn.Conv1d(emb_d, emb_d, kernel_size=5, padding=2, groups=emb_d)
        self.pw1 = nn.Linear(emb_d, emb_d)
        self.cn1 = RMSNorm(emb_d)
        self.dw2 = nn.Conv1d(emb_d, emb_d, kernel_size=3, padding=1, groups=emb_d)
        self.pw2 = nn.Linear(emb_d, emb_d)
        self.cn2 = RMSNorm(emb_d)

        self.bigru = nn.GRU(emb_d, gru_h, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.proj_d = 160
        self.to_d = nn.Linear(d, self.proj_d)
        self.blocks = nn.ModuleList(
            [LocalAttnBlock(self.proj_d, n_heads=5, window=window, ff=384, dropout=dropout) for _ in range(n_attn)]
        )
        self.enc_norm = RMSNorm(self.proj_d)

        self.enc_proj = nn.Linear(self.proj_d, self.proj_d)
        self.p1_emb = nn.Embedding(vocab.n_ipa + 1, self.proj_d)
        self.p2_emb = nn.Embedding(vocab.n_ipa + 1, self.proj_d)
        self.pf_emb = nn.Embedding(2, self.proj_d)
        self.joint_out = nn.Linear(self.proj_d, vocab.n_ipa)
        self.ctc_aux = nn.Linear(self.proj_d, 2 * vocab.n_ipa)

    def encode(self, src: torch.Tensor, src_lens: torch.Tensor) -> torch.Tensor:
        _, T = src.shape
        pad_mask = src == 0
        l_id, r_id = edge_distance_ids(src_lens, T, self.edge_cap, src.device)
        x = self.emb_drop(self.emb_norm(self.src_emb(src) + self.left_emb(l_id) + self.right_emb(r_id)))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = x + self.pw1(F.silu(self.dw1(self.cn1(x).transpose(1, 2)).transpose(1, 2)))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = x + self.pw2(F.silu(self.dw2(self.cn2(x).transpose(1, 2)).transpose(1, 2)))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        packed = nn.utils.rnn.pack_padded_sequence(x, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        out_p, _ = self.bigru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=T)
        h = self.to_d(h)
        for blk in self.blocks:
            h = blk(h, pad_mask)
        return self.enc_norm(h)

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
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lexicon", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args()

    out_dir = args.out
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = read_lexicon(args.lexicon or default_lexicon_path())
    vocab = Vocab(pairs)
    splits = build_splits(pairs, out_dir)
    m = HybridBiGRUTransducer(vocab, emb_d=128, gru_h=112, n_attn=2, window=8, edge_cap=8, dropout=0.20)
    st = train_candidate(
        "D_HybridBiGRU_Transducer", m,
        splits["sd_train"], splits["sd_dev"], splits["sd_test"], splits["ultralong_test"],
        vocab, device, epochs=args.epochs, bs=256, lr=1.8e-3,
    )
    torch.save(st, out_dir / "D_HybridBiGRU_Transducer.pt")


if __name__ == "__main__":
    main()
