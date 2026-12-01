"""RuneVox v7 Comprehensive Planner Evaluator + Frozen-v6 Audio Bridge + Multi-Seed Crack/Drift/Distribution Audit.

Evaluates any `PhonePlannerV7` checkpoint against clean v7 ground truth AND renders end-to-end WAVs
through the exact frozen RuneVox v6 acoustic trunk + H512Hop128Head (supplying frozen v6 `h_phone`
to the frozen adapter and v7's predicted durations, voicing, F0, and RMS!) for zero-confound A/B comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import wave

if __package__ != "research.runevox_v7":
    raise RuntimeError("Invoke via: ./research/runevox_v7/run.sh eval_planner ...")

import numpy as np
import torch
from scipy.stats import ks_2samp, pearsonr, wasserstein_distance

from research.runevox_v6.eval_v6 import load_unified_v6
from research.stage2_v3.features import (
    F0_REF_HZ,
    HOP_LENGTH,
    SAMPLE_RATE,
    build_frame_expansion_indices,
    is_separator_phone,
)
from research.vocos_v4.data import SEAL

from .data import RuneVoxV7Corpus, default_v7_f0_cache_path
from .planner import PhonePlannerV7
from .track_f0 import ComplementaryViterbiTracker


def write_wav(path: Path, wav_f32: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(wav_f32 * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())


def load_v7_planner(ckpt_path: Path, device: torch.device) -> tuple[PhonePlannerV7, dict]:
    st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = st["cfg"]
    m = PhonePlannerV7(
        head_type=cfg["head"],
        dim=int(cfg["dim"]),
        expansion=int(cfg["expansion"]),
        side_dim=int(cfg["side_dim"]),
        flow_dim=int(cfg.get("flow_dim", 128)),
        dropout=0.0,
    ).to(device).eval()
    sd = dict(st["ema"])
    stats = cfg.get("stats", {})
    for key in ("local_rms_mean", "local_rms_std"):
        if key not in sd and key in stats:
            sd[key] = torch.tensor(float(stats[key]), dtype=torch.float32)
    m.load_state_dict(sd, strict=True)
    return m, cfg


@torch.inference_mode()
def synthesize_via_frozen_v6(
    v6_model,
    u,
    plan: dict,
    device: torch.device,
    seed: int = 42,
) -> np.ndarray:
    """Drive frozen v6 adapter+trunk+head using frozen v6 `h_phone` and v7's predicted plan."""
    phones_np = np.asarray(u.phones, dtype=np.int64)
    stress_np = np.asarray(u.is_stress, dtype=np.bool_)
    sep_np = is_separator_phone(phones_np)
    P = len(phones_np)
    durations = plan["durations"]
    T = int(durations.sum())

    p_t = torch.from_numpy(phones_np)[None].to(device)
    p_mask = torch.ones((1, P), dtype=torch.bool, device=device)
    p_len = torch.tensor([P], dtype=torch.long, device=device)
    s_t = torch.from_numpy(u.side_feats_22[:, :10].astype(np.float32))[None].to(device)
    ctx_v6 = v6_model.planner.encode_context(p_t, s_t, p_mask, p_len, torch.from_numpy(stress_np)[None].to(device), torch.from_numpy(sep_np)[None].to(device))
    h_ac = v6_model.adapter(ctx_v6["h_phone"], p_t, s_t, p_mask)

    p_idx_np, timing_np = build_frame_expansion_indices(durations)
    p_idx = torch.from_numpy(p_idx_np)[None].to(device)
    timing = torch.from_numpy(timing_np)[None].to(device)

    v_hard = torch.from_numpy(plan["v_hard_frame"].astype(np.float32))[None].to(device)
    f0_st = torch.from_numpy(plan["f0_st_frame"].astype(np.float32))[None].to(device) * v_hard
    # Convert absolute semitones & log-RMS to frozen v6's standardized trunk coordinates.
    # Note: v7 computes raw-frame log_rms (std ~ 1.47) whereas v6 used half-phone mean log_rms (std ~ 1.04),
    # so normalize v7 log_rms by v7's own corpus stats to keep z-scores matched across the bridge!
    f0_std = ((f0_st - float(v6_model.local_f0_mean.item())) / max(float(v6_model.local_f0_std.item()), 1e-4)) * v_hard
    v7_rms_m = float(plan.get("local_rms_mean", -3.6019))
    v7_rms_s = float(plan.get("local_rms_std", 1.4725))
    rms_std = (torch.from_numpy(plan["log_rms_frame"].astype(np.float32))[None].to(device) - v7_rms_m) / max(v7_rms_s, 1e-4)

    f0_hz_osc = (float(F0_REF_HZ) * torch.pow(2.0, f0_st / 12.0)).clamp(65.0, 550.0)
    h_exp = torch.gather(h_ac, 1, p_idx.unsqueeze(-1).expand(1, T, v6_model.adapter.out_dim))
    pros_frame = torch.stack([v_hard, f0_std, rms_std], dim=-1)
    frame_in_cf = torch.cat([h_exp, pros_frame.to(h_exp.dtype), timing.to(h_exp.dtype)], dim=-1).transpose(1, 2).contiguous()
    frame_in_cf = v6_model.shift_frame_input_lookahead(frame_in_cf)
    z, _, _ = v6_model.trunk(frame_in_cf, states=None, return_aux_mel=False)
    pcm = v6_model.head(z, f0_hz_osc, v_hard, [seed])
    return pcm[0, 0].cpu().numpy()


@torch.inference_mode()
def evaluate_planner_comprehensive(
    model: PhonePlannerV7,
    items: list,
    device: torch.device,
    prosody_temp: float = 0.70,
    base_temp: float = 0.0,
    flow_steps: int = 6,
    n_seeds: int = 3,
    v6_model=None,
    tracker: ComplementaryViterbiTracker | None = None,
    save_wav_dir: Path | None = None,
) -> dict:
    # 1. Ground-truth distribution reference
    gt_spans, gt_dfs = [], []
    for u in items:
        v = u.voiced_frame
        f = u.f0_st_frame
        if v.sum() >= 4:
            gt_spans.append(float(np.percentile(f[v], 90) - np.percentile(f[v], 10)))
        vv = v[:-1] & v[1:]
        if vv.any():
            gt_dfs.append(np.abs(f[1:] - f[:-1])[vv])
    gt_df_all = np.concatenate(gt_dfs)
    gt_med_span = float(np.median(gt_spans))

    # 2. Deterministic tau=0 pointwise accuracy & quartile drift check (OP)
    errs_0, q1_errs, q4_errs, corrs_0 = [], [], [], []
    v_ok, v_tot, v_tp, v_fp, v_fn = 0, 0, 0, 0, 0
    for idx, u in enumerate(items):
        p0 = model.plan_utterance(
            u.phones, u.pclass, u.side_feats_22, u.is_stress,
            oracle_durations=u.durations, seed=42 + idx, base_temp=0.0, prosody_temp=0.0, flow_steps=flow_steps, device=device,
        )
        vh = p0["v_hard_frame"] > 0.5
        vg = u.voiced_frame
        v_ok += int((vh == vg).sum())
        v_tot += len(vh)
        v_tp += int((vh & vg).sum())
        v_fp += int((vh & ~vg).sum())
        v_fn += int((~vh & vg).sum())
        both = vh & vg & (u.conf_frame >= 0.4)
        if both.sum() >= 6:
            pf = p0["f0_st_frame"][both]
            gf = u.f0_st_frame[both]
            e = np.abs(pf - gf)
            errs_0.append(e)
            q_len = max(1, len(e) // 4)
            q1_errs.append(float(e[:q_len].mean()))
            q4_errs.append(float(e[-q_len:].mean()))
            if pf.std() > 1e-4 and gf.std() > 1e-4:
                corrs_0.append(float(pearsonr(pf, gf)[0]))

    e0 = np.concatenate(errs_0)
    v_prec = v_tp / max(1, v_tp + v_fp)
    v_rec = v_tp / max(1, v_tp + v_fn)
    v_f1 = 2 * v_prec * v_rec / max(1e-6, v_prec + v_rec)

    # 3. Multi-seed E2E evaluation at target prosody_temp
    e2e_spans, e2e_dfs, e2e_j25, e2e_j40, e2e_d2_25, e2e_vv = [], [], 0, 0, 0, 0
    lo_utts, hi_utts, tot_utts = 0, 0, 0
    min_sts, max_sts, rail_fracs, utt_apes = [], [], [], []
    wav_track_errs, wav_onset_errs, wav_j25, wav_vv = [], [], 0, 0

    for s_idx in range(n_seeds):
        seed_base = 42 + 1000 * s_idx
        for idx, u in enumerate(items):
            pt = 0.0 if model.head_type == "det" else prosody_temp
            pe = model.plan_utterance(
                u.phones, u.pclass, u.side_feats_22, u.is_stress,
                oracle_durations=None, seed=seed_base + idx, base_temp=base_temp, prosody_temp=pt, flow_steps=flow_steps, device=device,
            )
            tot_utts += 1
            utt_apes.append(abs(int(pe["durations"].sum()) - u.frames) / float(u.frames))
            rail_fracs.append(float(pe["rail_frac"]))
            ve = pe["v_hard_frame"] > 0.5
            fe = pe["f0_st_frame"]
            if ve.sum() >= 4:
                fv = fe[ve]
                hz = F0_REF_HZ * (2.0 ** (fv / 12.0))
                e2e_spans.append(float(np.percentile(fv, 90) - np.percentile(fv, 10)))
                min_sts.append(float(fv.min()))
                max_sts.append(float(fv.max()))
                if (hz < 110.0).any():
                    lo_utts += 1
                if (hz > 400.0).any():
                    hi_utts += 1
            vv = ve[:-1] & ve[1:]
            if vv.any():
                df = np.abs(fe[1:] - fe[:-1])[vv]
                e2e_dfs.append(df)
                e2e_vv += int(vv.sum())
                e2e_j25 += int((df > 2.5).sum())
                e2e_j40 += int((df > 4.0).sum())
            vvv = ve[:-2] & ve[1:-1] & ve[2:]
            if vvv.any():
                d2 = np.abs(fe[2:] - 2.0 * fe[1:-1] + fe[:-2])[vvv]
                e2e_d2_25 += int((d2 > 2.5).sum())

            # Optional frozen-v6 audio render + re-tracking on seed 0
            if s_idx == 0 and v6_model is not None:
                wav = synthesize_via_frozen_v6(v6_model, u, pe, device, seed=42 + idx)
                if save_wav_dir is not None:
                    write_wav(save_wav_dir / f"{idx:02d}_{u.id}_v7.wav", wav)
                if tracker is not None:
                    Tw = len(wav) // HOP_LENGTH
                    f_w, v_w, _, c_w, _ = tracker.track_utterance(wav, Tw)
                    Tm = min(Tw, len(ve))
                    both_w = v_w[:Tm] & ve[:Tm] & (c_w[:Tm] >= 0.4)
                    if both_w.any():
                        wav_track_errs.append(np.abs(f_w[:Tm][both_w] - fe[:Tm][both_w]))
                    # Onset frames: first 3 frames of each voiced run
                    t = 0
                    while t < Tm:
                        if ve[t]:
                            te = min(Tm, t + 3)
                            m_on = v_w[t:te] & ve[t:te]
                            if m_on.any():
                                wav_onset_errs.append(np.abs(f_w[t:te][m_on] - fe[t:te][m_on]))
                            while t < Tm and ve[t]:
                                t += 1
                        else:
                            t += 1
                    vvw = v_w[:-1] & v_w[1:]
                    if vvw.any():
                        wav_vv += int(vvw.sum())
                        wav_j25 += int((np.abs(f_w[1:] - f_w[:-1])[vvw] > 2.5).sum())

    e2e_df_all = np.concatenate(e2e_dfs)
    ks_stat, ks_p = ks_2samp(gt_spans, e2e_spans)
    w1_df = float(wasserstein_distance(gt_df_all, e2e_df_all))

    res = dict(
        head=model.head_type,
        tau=prosody_temp,
        flow_steps=flow_steps,
        n_seeds=n_seeds,
        v_acc=round(100.0 * v_ok / max(1, v_tot), 2),
        v_f1=round(100.0 * v_f1, 2),
        utt_mape_pct=round(100.0 * float(np.mean(utt_apes)), 2),
        op_mae_t0=round(float(e0.mean()), 3),
        op_p95_t0=round(float(np.percentile(e0, 95)), 3),
        op_corr_t0=round(float(np.mean(corrs_0)) if corrs_0 else 0.0, 3),
        drift_q4_minus_q1=round(float(np.mean(q4_errs) - np.mean(q1_errs)), 3),
        e2e_med_span=round(float(np.median(e2e_spans)), 2),
        e2e_span_ratio=round(float(np.median(e2e_spans)) / max(gt_med_span, 1e-4), 3),
        span_ks_p=round(float(ks_p), 4),
        df_w1_st=round(w1_df, 4),
        e2e_j25_pct=round(100.0 * e2e_j25 / max(1, e2e_vv), 4),
        e2e_j40_pct=round(100.0 * e2e_j40 / max(1, e2e_vv), 4),
        e2e_d2_25_pct=round(100.0 * e2e_d2_25 / max(1, e2e_vv), 4),
        oob_lo_pct=round(100.0 * lo_utts / max(1, tot_utts), 2),
        oob_hi_pct=round(100.0 * hi_utts / max(1, tot_utts), 2),
        min_p05_st=round(float(np.percentile(min_sts, 5)), 2),
        max_p95_st=round(float(np.percentile(max_sts, 95)), 2),
        rail_mean_pct=round(100.0 * float(np.mean(rail_fracs)), 3),
    )
    if wav_track_errs:
        wt = np.concatenate(wav_track_errs)
        wo = np.concatenate(wav_onset_errs) if wav_onset_errs else np.array([0.0])
        res["wav_f0_med_err"] = round(float(np.median(wt)), 3)
        res["wav_f0_p95_err"] = round(float(np.percentile(wt, 95)), 3)
        res["wav_onset_p95_err"] = round(float(np.percentile(wo, 95)), 3)
        res["wav_j25_pct"] = round(100.0 * wav_j25 / max(1, wav_vv), 4)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, nargs="+", required=True)
    ap.add_argument("--split", choices=("s2_cal", "s2_confirm", "continuity"), default="s2_cal")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.0, 0.5, 0.7, 0.85])
    ap.add_argument("--flow-steps", type=int, default=6)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--v6-ckpt", type=Path, default=None, help="Optional frozen v6 unified ckpt for audio bridge")
    ap.add_argument("--save-wavs", type=Path, default=None)
    ap.add_argument("--allow-in-sample", action="store_true")
    ap.add_argument("--f0-cache", type=Path, default=default_v7_f0_cache_path())
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    dev = torch.device(args.device)
    corpus = RuneVoxV7Corpus(f0_cache_path=args.f0_cache, full_train=False, device="cpu")
    items = dict(s2_cal=corpus.cal_items, s2_confirm=corpus.confirm_items, continuity=corpus.continuity_items)[args.split]
    v6_m = None
    if args.v6_ckpt:
        v6_m, v6_cfg = load_unified_v6(args.v6_ckpt, dev, w8_ptq=False)
        if v6_cfg.get("full_train", False) and args.split in ("s2_cal", "s2_confirm") and not args.allow_in_sample:
            raise RuntimeError("Refusing in-sample v6 bridge evaluation without --allow-in-sample")
    tracker = ComplementaryViterbiTracker(device=dev) if v6_m is not None else None

    for ckpt in args.ckpt:
        m, cfg = load_v7_planner(ckpt, dev)
        if cfg.get("full_train", False) and args.split in ("s2_cal", "s2_confirm") and not args.allow_in_sample:
            raise RuntimeError(f"Refusing in-sample evaluation of {ckpt} on {args.split} without --allow-in-sample")
        taus = [0.0] if m.head_type == "det" else args.taus
        for tau in taus:
            wdir = (args.save_wavs / f"{ckpt.parent.name}_t{int(round(tau*100)):02d}") if args.save_wavs else None
            r = evaluate_planner_comprehensive(
                m, items, dev, prosody_temp=tau, flow_steps=args.flow_steps,
                n_seeds=args.n_seeds, v6_model=v6_m, tracker=tracker, save_wav_dir=wdir,
            )
            extra = (
                f" | wavErr={r['wav_f0_med_err']:.2f}(p95={r['wav_f0_p95_err']:.2f}) on95={r['wav_onset_p95_err']:.2f} wj25={r['wav_j25_pct']:.3f}%"
                if "wav_f0_med_err" in r
                else ""
            )
            print(
                f"[{ckpt.parent.name:18s} tau={tau:.2f}] vAcc={r['v_acc']:.2f}% F1={r['v_f1']:.2f}% uMAPE={r['utt_mape_pct']:.2f}% "
                f"MAE0={r['op_mae_t0']:.2f}(p95={r['op_p95_t0']:.2f}) r={r['op_corr_t0']:.3f} drift={r['drift_q4_minus_q1']:+.2f} "
                f"span={r['e2e_med_span']:.2f}({r['e2e_span_ratio']:.3f}x,KS_p={r['span_ks_p']:.3f}) W1={r['df_w1_st']:.3f} "
                f"j25={r['e2e_j25_pct']:.3f}% d2={r['e2e_d2_25_pct']:.3f}% oob={r['oob_lo_pct']:.1f}/{r['oob_hi_pct']:.1f}% "
                f"[{r['min_p05_st']:.1f}..{r['max_p95_st']:.1f}st]{extra}",
                flush=True,
            )


if __name__ == "__main__":
    main()
