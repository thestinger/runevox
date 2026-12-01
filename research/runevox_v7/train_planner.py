"""RuneVox v7 Trainer for PhonePlannerV7 (supports all 4 bake-off heads: det, flow, crf, slope)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

if __package__ != "research.runevox_v7":
    raise RuntimeError("Invoke via: ./research/runevox_v7/run.sh train_planner ...")

import numpy as np
import torch
import torch.nn.functional as F

from research.stage2_v3.features import allocate_group_bounded_durations, build_shared_boundary_voicing_knots
from research.stage2_v3.train import configure_runtime, lr_multiplier
from research.stage2_v5.model import ModelEMA

from .data import F0_KNOT_SCALE_ST, RuneVoxV7Corpus, default_v7_f0_cache_path
from .features import SIDE_FEAT_DIM_V7
from .planner import PhonePlannerV7, unpack_knot_pairs_to_flat


def v7_bounded_duration_loss(
    dur_logits: torch.Tensor,
    exp_dur: torch.Tensor,
    e_lex_pred: torch.Tensor,
    e_sep_pred: torch.Tensor,
    dur_gt: torch.Tensor,
    phone_mask: torch.Tensor,
    is_stress: torch.Tensor,
    is_plain_space: torch.Tensor,
    is_pause_sep: torch.Tensor,
    word_spans: list[list[tuple[int, int]]],
    plain_space_cap: int = 12,
    label_smoothing: float = 0.03,
    bias_weight: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    """Pacing-hardened v7 duration loss.

    Fixes v6/early-v7 random mid-clause pauses by:
      1. Separating true prosodic pause separators (`is_pause_sep`: punct + space-after-punct) from
         fluent inter-word spaces (`is_plain_space`: space not after punct, decoded via geometric mean).
      2. Removing the 1.8x long-duration CE upweighting on separators (lexical phones only).
      3. Winsorizing LJSpeech unpunctuated breath outliers on `is_plain_space` at `plain_space_cap` (12 frames = 139 ms)
         and supervising plain spaces directly in log-duration space so bimodal uncertainty never hedges into long gaps.
    """
    valid_nonstress = phone_mask & (~is_stress)
    dur_eff = torch.where(is_plain_space, dur_gt.clamp_max(int(plain_space_cap)), dur_gt)
    targets_cls = (dur_eff - 1).clamp(0, dur_logits.shape[-1] - 1)
    ce_all = F.cross_entropy(
        dur_logits.transpose(1, 2),
        targets_cls,
        reduction="none",
        label_smoothing=float(label_smoothing),
    )
    lex_speech = valid_nonstress & (~is_plain_space) & (~is_pause_sep)
    frame_w = torch.where(
        lex_speech,
        1.0 + 0.05 * (dur_gt - 1).clamp(0, 16).float(),
        torch.ones_like(ce_all),
    )
    w_mask = valid_nonstress.float() * frame_w
    ce = (ce_all * w_mask).sum() / w_mask.sum().clamp_min(1.0)

    # Direct log-duration Smooth-L1 on plain inter-word spaces (aligns geometric mean to fluent word boundaries!)
    ps_mask = (phone_mask & is_plain_space).float()
    if ps_mask.sum() > 0.5:
        ps_log_err = F.smooth_l1_loss(
            torch.log(exp_dur.float().clamp_min(1.0)),
            torch.log(dur_eff.float().clamp_min(1.0)),
            reduction="none",
            beta=0.25,
        )
        plain_sp_loss = (ps_log_err * ps_mask).sum() / ps_mask.sum().clamp_min(1.0)
    else:
        plain_sp_loss = exp_dur.sum() * 0.0

    # Deployed total-frame metric against winsorized fluent target
    P_valid = phone_mask.float().sum(dim=1)
    T_true = (dur_eff.float() * phone_mask.float()).sum(dim=1).clamp_min(1.0)
    dur_extra_pred = e_lex_pred.float() + e_sep_pred.float()
    rel_err = (P_valid + dur_extra_pred - T_true) / T_true
    utt_mape = rel_err.abs().mean()
    utt_bias = rel_err.mean().abs()

    # Separate fluent (`~is_pause_sep`) vs true prosodic pause (`is_pause_sep`) extra-frame budgets
    sep_valid = phone_mask & is_pause_sep & (~is_stress)
    lex_valid = phone_mask & (~is_pause_sep) & (~is_stress)
    e_lex_gt = ((dur_eff.float() - 1.0).clamp_min(0.0) * lex_valid.float()).sum(dim=1)
    e_sep_gt = ((dur_eff.float() - 1.0).clamp_min(0.0) * sep_valid.float()).sum(dim=1)
    lex_diff = (e_lex_pred.float() - e_lex_gt) / T_true
    sep_diff = (e_sep_pred.float() - e_sep_gt) / T_true
    group_loss = lex_diff.abs().mean() + sep_diff.abs().mean()
    group_bias = lex_diff.mean().abs() + sep_diff.mean().abs()

    pred_utt_exp = (exp_dur.float() * phone_mask.float()).sum(dim=1).clamp_min(1.0)
    exp_utt_loss = (torch.log(pred_utt_exp) - torch.log(T_true)).abs().mean()

    word_terms = []
    for b, spans in enumerate(word_spans):
        for s, e in spans:
            pw = exp_dur[b, s:e].float().sum().clamp_min(1.0)
            tw = dur_gt[b, s:e].float().sum().clamp_min(1.0)
            word_terms.append((torch.log(pw) - torch.log(tw)).abs())
    word_loss = torch.stack(word_terms).mean() if word_terms else exp_dur.sum() * 0.0

    bw = float(bias_weight)
    total = (
        ce
        + 0.35 * plain_sp_loss
        + 0.5 * word_loss
        + 2.0 * utt_mape
        + bw * utt_bias
        + 1.0 * group_loss
        + 0.5 * bw * group_bias
        + 0.5 * exp_utt_loss
    )
    return total, dict(
        dur_ce=float(ce.detach()),
        dur_ps=float(plain_sp_loss.detach()),
        dur_utt_mape=float(utt_mape.detach()),
    )


def baseline_2d_gaussian_nll(mean: torch.Tensor, L: torch.Tensor, target: torch.Tensor, has_pitch: torch.Tensor) -> torch.Tensor:
    """Exact 2D Cholesky Gaussian NLL over [mu_f0, rmed]."""
    losses = []
    if has_pitch.any():
        m2 = mean[has_pitch].float()
        L2 = L[has_pitch].float()
        t2 = target[has_pitch].float()
        z2 = torch.linalg.solve_triangular(L2, (t2 - m2).unsqueeze(-1), upper=False).squeeze(-1)
        logdet = torch.diagonal(L2, dim1=-2, dim2=-1).clamp_min(1e-6).log().sum(dim=-1)
        nll = 0.5 * z2.square().sum(dim=-1) + logdet + math.log(2.0 * math.pi)
        losses.append(nll / 2.0)
    if (~has_pitch).any():
        m1 = mean[~has_pitch, 1].float()
        Ls = L[~has_pitch].float()
        var1 = (Ls[:, 1, 0].square() + Ls[:, 1, 1].square()).clamp_min(1e-6)
        t1 = target[~has_pitch, 1].float()
        nll1 = 0.5 * (t1 - m1).square() / var1 + 0.5 * torch.log(var1) + 0.5 * math.log(2.0 * math.pi)
        losses.append(nll1)
    return torch.cat(losses, dim=0).mean() if losses else mean.sum() * 0.0


def transition_weighted_voicing_loss(
    v_knots: torch.Tensor,
    ac_frame_idx: torch.Tensor,
    ac_frame_u: torch.Tensor,
    voiced_gt: torch.Tensor,
    v_soft_gt: torch.Tensor,
    frame_mask: torch.Tensor,
    ac_mask: torch.Tensor,
    ac_span_dur: torch.Tensor,
    v_target_mode: str = "blend",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared-boundary voicing BCE with 3x transition-edge weighting (+-2 frames of V/UV edges)."""
    B, T = ac_frame_idx.shape
    v_cont, edges = build_shared_boundary_voicing_knots(v_knots, ac_mask)
    vk = torch.gather(v_cont, 1, ac_frame_idx.unsqueeze(-1).expand(B, T, 3))
    u = ac_frame_u.float()
    t_lo = (2.0 * u).clamp(0.0, 1.0)
    t_hi = (2.0 * (u - 0.5)).clamp(0.0, 1.0)
    v_logits = torch.where(u <= 0.5, (1.0 - t_lo) * vk[:, :, 0] + t_lo * vk[:, :, 1], (1.0 - t_hi) * vk[:, :, 1] + t_hi * vk[:, :, 2])

    if v_target_mode == "hard":
        target = voiced_gt.float() * 0.96 + 0.02
    else:
        target = 0.75 * voiced_gt.float() + 0.25 * v_soft_gt.float()
    # Upweight +-2 frames around true V/UV transitions by 3x
    vb = voiced_gt.bool()
    trans = torch.zeros_like(vb)
    if T > 1:
        edge_f = (vb[:, 1:] != vb[:, :-1]) & frame_mask[:, 1:] & frame_mask[:, :-1]
        trans[:, 1:] |= edge_f
        trans[:, :-1] |= edge_f
        # Dilate by 1 extra frame (total +-2 frames around edge)
        trans_d = trans.clone()
        trans_d[:, 1:] |= trans[:, :-1]
        trans_d[:, :-1] |= trans[:, 1:]
        trans = trans_d
    w = frame_mask.float() * torch.where(trans, torch.full_like(target, 3.0), torch.ones_like(target))
    bce = (F.binary_cross_entropy_with_logits(v_logits, target, reduction="none") * w).sum() / w.sum().clamp_min(1.0)

    # Interior agreeing-edge BCE
    N = v_knots.shape[1]
    if N > 1:
        edge_valid = ac_mask[:, :-1] & ac_mask[:, 1:]
        ends = torch.cumsum(ac_span_dur * ac_mask.long(), dim=1)
        l_idx = (ends[:, :-1] - 1).clamp(0, T - 1)
        r_idx = ends[:, :-1].clamp(0, T - 1)
        vl = torch.gather(vb, 1, l_idx)
        vr = torch.gather(vb, 1, r_idx)
        agree = edge_valid & (vl == vr)
        if agree.any():
            ebce = (F.binary_cross_entropy_with_logits(edges, vl.float(), reduction="none") * agree.float()).sum() / agree.float().sum().clamp_min(1.0)
        else:
            ebce = edges.sum() * 0.0
    else:
        ebce = v_logits.sum() * 0.0
    return bce + 0.25 * ebce, v_logits


def compute_knot_smoothness_loss(
    pred_f0_pair: torch.Tensor,
    gt_f0_pair: torch.Tensor,
    w_f0_pair: torch.Tensor,
    ac_lens: torch.Tensor,
    has_pitch: torch.Tensor,
    scale_st: float = F0_KNOT_SCALE_ST,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adjacent knot Delta_1 and Delta_2 Huber smoothness loss in semitones."""
    p_list = unpack_knot_pairs_to_flat(pred_f0_pair, ac_lens)
    g_list = unpack_knot_pairs_to_flat(gt_f0_pair, ac_lens)
    w_list = unpack_knot_pairs_to_flat(w_f0_pair, ac_lens)
    d1_terms, d2_terms = [], []
    for b, (pf, gf, wf) in enumerate(zip(p_list, g_list, w_list, strict=True)):
        if not bool(has_pitch[b].item()) or len(pf) < 3:
            continue
        p_st = pf * scale_st
        g_st = gf * scale_st
        w1 = torch.minimum(wf[:-1], wf[1:]).clamp_min(0.05)
        l1 = (F.smooth_l1_loss(p_st[1:] - p_st[:-1], g_st[1:] - g_st[:-1], reduction="none", beta=0.5) * w1).sum() / w1.sum()
        d1_terms.append(l1)
        w2 = torch.minimum(w1[:-1], wf[2:].clamp_min(0.05))
        dp2 = p_st[2:] - 2.0 * p_st[1:-1] + p_st[:-2]
        dg2 = g_st[2:] - 2.0 * g_st[1:-1] + g_st[:-2]
        l2 = (F.smooth_l1_loss(dp2, dg2, reduction="none", beta=0.5) * w2).sum() / w2.sum()
        d2_terms.append(l2)
    z = pred_f0_pair.sum() * 0.0
    return (torch.stack(d1_terms).mean() if d1_terms else z), (torch.stack(d2_terms).mean() if d2_terms else z)


def compute_prosody_head_loss(model: PhonePlannerV7, h_kn: torch.Tensor, batch: dict, base_in: torch.Tensor) -> tuple[torch.Tensor, dict]:
    y_gt = batch["y_knots"]           # [B, N+1, 4]
    w_f0 = batch["w_f0_knots"]        # [B, N+1, 2]
    kn_mask = batch["kn_mask"]        # [B, N+1]
    ac_lens = batch["ac_lens"]        # [B]
    hp = batch["has_pitch"]           # [B]
    ld = batch["ac_log_dur"]          # [B, N+1]
    B, L, _ = y_gt.shape

    # Valid knot element mask [B, L, 4]: EOS token uses only cols 0 (f0_b) and 2 (rms_b)
    el_mask = kn_mask[:, :, None].expand(B, L, 4).clone()
    eos_pos = ac_lens.clamp_max(L - 1)
    el_mask[torch.arange(B, device=y_gt.device), eos_pos, 1] = False
    el_mask[torch.arange(B, device=y_gt.device), eos_pos, 3] = False

    w_f0_eff = torch.where(hp[:, None, None], w_f0.clamp_min(0.05), torch.zeros_like(w_f0))
    w_all = torch.cat([w_f0_eff, torch.ones_like(w_f0_eff)], dim=-1) * el_mask.float()

    if model.head_type == "det":
        y_pred = model.prosody_head(h_kn, ld, base_in, kn_mask)
        l_f0 = (F.smooth_l1_loss(y_pred[:, :, 0:2], y_gt[:, :, 0:2], reduction="none", beta=0.25) * w_all[:, :, 0:2]).sum() / w_all[:, :, 0:2].sum().clamp_min(1.0)
        l_rms = (F.smooth_l1_loss(y_pred[:, :, 2:4], y_gt[:, :, 2:4], reduction="none", beta=0.25) * w_all[:, :, 2:4]).sum() / w_all[:, :, 2:4].sum().clamp_min(1.0)
        l_d1, l_d2 = compute_knot_smoothness_loss(y_pred[:, :, 0:2], y_gt[:, :, 0:2], w_f0, ac_lens, hp)
        loss = 2.0 * l_f0 + 0.5 * l_rms + 0.35 * l_d1 + 0.20 * l_d2
        return loss, dict(p_main=float(l_f0.detach()), p_rms=float(l_rms.detach()), p_d1=float(l_d1.detach()), p_d2=float(l_d2.detach()))

    if model.head_type == "flow":
        # Logit-normal t ~ sigmoid(N(0, 1))
        t = torch.sigmoid(torch.randn((B,), device=y_gt.device, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3)
        y0 = torch.randn_like(y_gt) * el_mask.float()
        yt = (1.0 - t[:, None, None]) * y0 + t[:, None, None] * y_gt
        u_tgt = y_gt - y0
        v_pred = model.prosody_head.velocity(yt, t, h_kn, ld, base_in, kn_mask)
        mse = (v_pred - u_tgt).square()
        l_f0 = (mse[:, :, 0:2] * w_all[:, :, 0:2]).sum() / w_all[:, :, 0:2].sum().clamp_min(1.0)
        l_rms = (mse[:, :, 2:4] * w_all[:, :, 2:4]).sum() / w_all[:, :, 2:4].sum().clamp_min(1.0)
        # Implied x1 smoothness regularization (weighted by t^2 so noise at t~0 doesn't distort)
        y1_hat = yt + (1.0 - t[:, None, None]) * v_pred
        t_w = (t * t).mean()
        l_d1, l_d2 = compute_knot_smoothness_loss(y1_hat[:, :, 0:2], y_gt[:, :, 0:2], w_f0, ac_lens, hp)
        loss = 1.5 * l_f0 + 0.5 * l_rms + t_w * (0.20 * l_d1 + 0.15 * l_d2)
        return loss, dict(p_main=float(l_f0.detach()), p_rms=float(l_rms.detach()), p_d1=float(l_d1.detach()), p_d2=float(l_d2.detach()))

    if model.head_type == "crf":
        u_log, g_log, r_pred = model.prosody_head.forward_logits(h_kn, ld, base_in, kn_mask)
        l_crf = model.prosody_head.crf_loss(u_log, g_log, y_gt[:, :, 0:2] * F0_KNOT_SCALE_ST, w_f0, ac_lens, hp)
        l_rms = (F.smooth_l1_loss(r_pred, y_gt[:, :, 2:4], reduction="none", beta=0.25) * w_all[:, :, 2:4]).sum() / w_all[:, :, 2:4].sum().clamp_min(1.0)
        loss = 1.5 * l_crf + 0.5 * l_rms
        return loss, dict(p_main=float(l_crf.detach()), p_rms=float(l_rms.detach()), p_d1=0.0, p_d2=0.0)

    # head_type == "slope" (LeakySlope, Muse)
    d_hat, sigma, a0, r_pred = model.prosody_head.forward_params(h_kn, ld, base_in, kn_mask)
    l_rms = (F.smooth_l1_loss(r_pred, y_gt[:, :, 2:4], reduction="none", beta=0.25) * w_all[:, :, 2:4]).sum() / w_all[:, :, 2:4].sum().clamp_min(1.0)
    nll_terms, lvl_terms, std_terms = [], [], []
    y_flat = unpack_knot_pairs_to_flat(y_gt[:, :, 0:2] * F0_KNOT_SCALE_ST, ac_lens)
    w_flat = unpack_knot_pairs_to_flat(w_f0, ac_lens)
    lam = model.prosody_head.LEAK
    for b in range(B):
        if not bool(hp[b].item()):
            continue
        N = int(ac_lens[b].item())
        yk = y_flat[b]  # [2N+1] in st
        wk = w_flat[b].clamp_min(0.05)
        dh = d_hat[b, :N].reshape(2 * N)
        sg = sigma[b, :N].reshape(2 * N)
        # Exact GT innovations d*_j = y_j - lam * y_{j-1}
        d_gt = yk[1:] - lam * yk[:-1]
        w_e = torch.minimum(wk[:-1], wk[1:])
        nll_j = 0.5 * ((d_gt - dh) / sg).square() + torch.log(sg) + 0.5 * math.log(2.0 * math.pi)
        nll_terms.append((nll_j * w_e).sum() / w_e.sum())

        # Reparameterized sampled contour level loss + slope-std matching loss
        a_s = model.prosody_head.integrate_one(dh, sg, a0[b], tau=0.70)
        lvl_terms.append((F.smooth_l1_loss(a_s, yk, reduction="none", beta=0.5) * wk).sum() / wk.sum())
        if len(yk) >= 4:
            std_p = (a_s[1:] - a_s[:-1]).std(unbiased=False)
            std_g = (yk[1:] - yk[:-1]).std(unbiased=False)
            std_terms.append((torch.log(std_p + 0.05) - torch.log(std_g + 0.05)).abs())
    z = d_hat.sum() * 0.0
    l_nll = torch.stack(nll_terms).mean() if nll_terms else z
    l_lvl = torch.stack(lvl_terms).mean() if lvl_terms else z
    l_std = torch.stack(std_terms).mean() if std_terms else z
    loss = 1.5 * l_nll + 0.5 * l_lvl + 0.35 * l_std + 0.5 * l_rms
    return loss, dict(p_main=float(l_nll.detach()), p_rms=float(l_rms.detach()), p_d1=float(l_lvl.detach()), p_d2=float(l_std.detach()))


@torch.inference_mode()
def quick_validate(model: PhonePlannerV7, items: list, device: torch.device, prosody_temp: float = 0.70) -> dict:
    model.eval()
    v_ok, v_tot = 0, 0
    f0_errs_0, f0_errs_t = [], []
    gt_spans, pred_spans_0, pred_spans_t = [], [], []
    j25_t, tot_vv_t, rail_max = 0, 0, 0.0
    utt_apes = []

    for idx, u in enumerate(items):
        # 1. Deterministic tau=0 (pointwise accuracy gate)
        out0 = model.plan_utterance(
            u.phones, u.pclass, u.side_feats_22, u.is_stress,
            oracle_durations=u.durations, seed=42 + idx, base_temp=0.0, prosody_temp=0.0, device=device,
        )
        vh = out0["v_hard_frame"] > 0.5
        v_ok += int((vh == u.voiced_frame).sum())
        v_tot += len(vh)
        both = vh & u.voiced_frame & (u.conf_frame >= 0.4)
        if both.any():
            f0_errs_0.append(np.abs(out0["f0_st_frame"][both] - u.f0_st_frame[both]))
        if u.voiced_frame.sum() >= 4:
            gt_spans.append(float(np.percentile(u.f0_st_frame[u.voiced_frame], 90) - np.percentile(u.f0_st_frame[u.voiced_frame], 10)))
        if vh.sum() >= 4:
            fp = out0["f0_st_frame"][vh]
            pred_spans_0.append(float(np.percentile(fp, 90) - np.percentile(fp, 10)))

        # 2. Sampled E2E (expressiveness, crack, and duration gate)
        pt = 0.0 if model.head_type == "det" else prosody_temp
        out_e2e = model.plan_utterance(
            u.phones, u.pclass, u.side_feats_22, u.is_stress,
            oracle_durations=None, seed=42 + idx, base_temp=0.0, prosody_temp=pt, device=device,
        )
        utt_apes.append(abs(int(out_e2e["durations"].sum()) - u.frames) / float(u.frames))
        ve = out_e2e["v_hard_frame"] > 0.5
        fe = out_e2e["f0_st_frame"]
        rail_max = max(rail_max, float(out_e2e["rail_frac"]))
        if ve.sum() >= 4:
            pred_spans_t.append(float(np.percentile(fe[ve], 90) - np.percentile(fe[ve], 10)))
        vv = ve[:-1] & ve[1:]
        tot_vv_t += int(vv.sum())
        j25_t += int((np.abs(fe[1:] - fe[:-1])[vv] > 2.5).sum())

        # Also OP at sampled temp for completeness
        out_t = model.plan_utterance(
            u.phones, u.pclass, u.side_feats_22, u.is_stress,
            oracle_durations=u.durations, seed=42 + idx, base_temp=0.0, prosody_temp=pt, device=device,
        )
        bt = (out_t["v_hard_frame"] > 0.5) & u.voiced_frame & (u.conf_frame >= 0.4)
        if bt.any():
            f0_errs_t.append(np.abs(out_t["f0_st_frame"][bt] - u.f0_st_frame[bt]))

    e0 = np.concatenate(f0_errs_0)
    et = np.concatenate(f0_errs_t)
    gt_sp = max(float(np.median(gt_spans)), 1e-4)
    return dict(
        v_acc=round(100.0 * v_ok / max(1, v_tot), 2),
        utt_mape_pct=round(100.0 * float(np.mean(utt_apes)), 2),
        op_mae_t0=round(float(e0.mean()), 3),
        op_p95_t0=round(float(np.percentile(e0, 95)), 3),
        op_mae_samp=round(float(et.mean()), 3),
        span_ratio_t0=round(float(np.median(pred_spans_0)) / gt_sp, 3),
        span_ratio_samp=round(float(np.median(pred_spans_t)) / gt_sp, 3),
        e2e_j25_pct=round(100.0 * j25_t / max(1, tot_vv_t), 4),
        rail_max_pct=round(100.0 * rail_max, 2),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", choices=("det", "flow", "crf", "slope"), required=True)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--expansion", type=int, default=512)
    ap.add_argument("--side-dim", type=int, default=SIDE_FEAT_DIM_V7)
    ap.add_argument("--flow-dim", type=int, default=128)
    ap.add_argument("--v-target", choices=("blend", "hard"), default="blend")
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=800)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--seed", type=int, default=270701)
    ap.add_argument("--full-train", action="store_true")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--f0-cache", type=Path, default=default_v7_f0_cache_path())
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    if (args.out_dir / "final.pt").exists() and not args.overwrite:
        raise FileExistsError(f"{args.out_dir / 'final.pt'} exists (pass --overwrite)")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    configure_runtime()
    dev = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    corpus = RuneVoxV7Corpus(f0_cache_path=args.f0_cache, full_train=args.full_train, device="cpu")
    model = PhonePlannerV7(
        head_type=args.head, dim=args.dim, expansion=args.expansion, side_dim=args.side_dim, flow_dim=args.flow_dim, dropout=0.10
    ).to(dev)
    model.set_stats(corpus.stats)
    ema = ModelEMA(model, decay=args.ema_decay)

    phrase_p, decay_p, nodecay_p = [], [], []
    for name, p in model.named_parameters():
        if p.ndim < 2 or "emb" in name or "norm" in name or "bias" in name or "dwconv" in name or "ada" in name:
            nodecay_p.append(p)
        elif "phrase_head" in name:
            phrase_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": phrase_p, "weight_decay": 0.05},
            {"params": decay_p, "weight_decay": args.wd},
            {"params": nodecay_p, "weight_decay": 0.0},
        ],
        lr=args.lr, betas=(0.9, 0.98), fused=(dev.type == "cuda"),
    )

    rep = model.param_count_report()
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    cfg["size_report"] = rep
    cfg["stats"] = corpus.stats
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[v7-{args.head}] dim={args.dim} exp={args.expansion} side={args.side_dim} params={rep['total_params']:,} ({rep['w8_mb']:.2f} MB W8)", flush=True)

    train_log = (args.out_dir / "train.jsonl").open("w")
    val_log = (args.out_dir / "val.jsonl").open("w")
    t0 = time.perf_counter()
    win_steps = 0
    best_score = float("inf")

    for step in range(args.steps):
        model.train()
        lr_cur = args.lr * lr_multiplier(step, args.warmup, args.steps, 0.05)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        batch = corpus.sample_length_bucket_batch(rng, device=dev, target_frames=8192, dur_noise_std=0.04)
        B = batch["phones"].shape[0]
        ramp = min(1.0, max(0.0, float(step - 3000) / 8000.0))
        use_pred_base = torch.from_numpy(rng.random(B) < (0.40 * ramp)).to(dev)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            ctx = model.encode_context(
                batch["phones"], batch["pclass"], batch["side_feats_22"],
                batch["phone_mask"], batch["phone_lens"], batch["is_stress"], batch["is_sep"],
            )
            base_in = torch.where(use_pred_base[:, None], ctx["base_mean"].detach(), batch["phrase_std"])
            h_ac, h_kn = model.gather_acoustic_with_eos(ctx["h_phone"], batch["ac_idx"], batch["ac_mask"], batch["ac_lens"])
            v_knots = model.decode_voicing_knots(h_ac, base_in, batch["ac_mask"])

        l_dur, dur_st = v7_bounded_duration_loss(
            ctx["dur_logits"], ctx["exp_dur"], ctx["e_lex_pred"], ctx["e_sep_pred"],
            batch["dur_gt"], batch["phone_mask"], batch["is_stress"],
            ctx["is_plain_space"], ctx["is_pause_sep"], batch["word_spans"],
            plain_space_cap=12, label_smoothing=0.03, bias_weight=0.5,
        )
        l_base = baseline_2d_gaussian_nll(ctx["base_mean"], ctx["base_L"], batch["phrase_std"], batch["has_pitch"])
        l_v, _ = transition_weighted_voicing_loss(
            v_knots, batch["ac_frame_idx"], batch["ac_frame_u"],
            batch["voiced_frame"], batch["v_soft_frame"], batch["frame_mask"], batch["ac_mask"], batch["ac_span_dur"],
            v_target_mode=args.v_target,
        )
        l_pros, p_st = compute_prosody_head_loss(model, h_kn, batch, base_in)
        tot = 1.5 * l_dur + 0.25 * l_base + 0.80 * l_v + 0.80 * l_pros

        if not torch.isfinite(tot):
            raise RuntimeError(f"Nonfinite loss at step {step}: dur={l_dur} base={l_base} v={l_v} pros={l_pros}")
        tot.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5))
        opt.step()
        ema.update(model)
        win_steps += 1

        step1 = step + 1
        if step1 % args.log_every == 0 or step1 == args.steps:
            ms = 1000.0 * (time.perf_counter() - t0) / max(1, win_steps)
            eta = (args.steps - step1) * (ms / 1000.0) / 60.0
            row = dict(
                step=step1, tot=float(tot.detach()), dur=float(l_dur.detach()),
                base=float(l_base.detach()), v=float(l_v.detach()), pros=float(l_pros.detach()),
                gn=gn, ms=ms, **p_st,
            )
            train_log.write(json.dumps(row) + "\n")
            train_log.flush()
            print(
                f"[v7-{args.head}] {step1:5d}/{args.steps} dur={row['dur']:.3f} base={row['base']:.3f} "
                f"v={row['v']:.3f} pros={row['pros']:.3f} (m={row['p_main']:.3f} r={row['p_rms']:.3f}) "
                f"ms={ms:.1f} eta={eta:.1f}m",
                flush=True,
            )
            t0 = time.perf_counter()
            win_steps = 0

        if step1 % args.val_every == 0 or step1 == args.steps:
            v_cal = quick_validate(ema.ema, corpus.cal_items, dev, prosody_temp=0.70)
            v_con = quick_validate(ema.ema, corpus.continuity_items, dev, prosody_temp=0.70)
            for tag, vr in (("s2_cal", v_cal), ("continuity", v_con)):
                vr["step"] = step1
                vr["split"] = tag
                val_log.write(json.dumps(vr) + "\n")
                print(
                    f"  [VAL {tag:10s} {step1:5d}] vAcc={vr['v_acc']:.2f}% uMAPE={vr['utt_mape_pct']:.2f}% "
                    f"MAE0={vr['op_mae_t0']:.2f}st(p95={vr['op_p95_t0']:.2f}) MAEt={vr['op_mae_samp']:.2f}st "
                    f"span0={vr['span_ratio_t0']:.3f} spanT={vr['span_ratio_samp']:.3f} "
                    f"j25={vr['e2e_j25_pct']:.3f}% rail={vr['rail_max_pct']:.1f}%",
                    flush=True,
                )
            val_log.flush()
            score = v_cal["op_mae_t0"] + 0.05 * (100.0 - v_cal["v_acc"]) + 0.10 * v_cal["utt_mape_pct"]
            if (not args.full_train) and step1 >= 6000 and score < best_score:
                best_score = score
                torch.save(dict(step=step1, cfg=cfg, model=model.state_dict(), ema=ema.ema.state_dict()), args.out_dir / "best.pt")

    torch.save(dict(step=args.steps, cfg=cfg, model=model.state_dict(), ema=ema.ema.state_dict()), args.out_dir / "final.pt")
    train_log.close()
    val_log.close()
    print(f"[v7-{args.head}] COMPLETE -> {args.out_dir / 'final.pt'}", flush=True)


if __name__ == "__main__":
    main()
