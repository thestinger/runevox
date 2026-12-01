"""RuneVox v7 Unified End-to-End Evaluator (OF + OP + E2E + Clean-Tracker WAV Audit + Streaming Parity + W8A8 PTQ)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__ != "research.runevox_v7":
    raise RuntimeError("Invoke via: ./research/runevox_v7/run.sh eval_v7 ...")

import numpy as np
import torch
import torch.nn.functional as F

from research.runevox_v6.eval_v6 import _reextract_mel, _write_wav
from research.stage2_v3.eval_pilot import (
    _load_gt_full_and_prefix,
    count_predicted_clock_sustained_quiet_tones,
    measure_popping_metrics,
)
from research.stage2_v3.features import F0_REF_HZ, HOP_LENGTH, SAMPLE_RATE
from research.stage2_v3.train import configure_runtime
from research.vocos_v4.audit import audit_corpus
from research.vocos_v4.data import SEAL
from research.vocos_v4.features import periodic_hann, slaney_mel_basis
from research.vocos_v4.losses import MultiResSpectralLoss

from .data import RuneVoxV7Corpus
from .model_unified import RuneVoxV7Unified, apply_w8_ptq_inplace_v7
from .quant import wrap_v7_for_qat_inplace
from .track_f0 import ComplementaryViterbiTracker


def load_unified_v7(ckpt_path: Path, device: torch.device, w8_ptq: bool = False) -> tuple[RuneVoxV7Unified, dict]:
    st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = st["cfg"]
    p_cfg = cfg["planner_cfg"]
    m = RuneVoxV7Unified(
        planner_head=p_cfg["head"],
        planner_dim=int(p_cfg["dim"]),
        planner_exp=int(p_cfg["expansion"]),
        planner_side_dim=int(p_cfg["side_dim"]),
        planner_flow_dim=int(p_cfg.get("flow_dim", 128)),
        use_h_phone=not bool(cfg.get("decouple_adapter", False)),
        head_name="h512_hop128",
        input_lookahead=1,
        planner_dropout=0.0,
        acoustic_dropout=0.0,
    ).to(device).eval()
    sd = {k.replace(".inner.", "."): v for k, v in st["ema"].items()}
    m.load_state_dict(sd, strict=True)
    if w8_ptq:
        apply_w8_ptq_inplace_v7(m)
    return m, cfg


@torch.inference_mode()
def evaluate_v7_unified(
    model: RuneVoxV7Unified,
    items: list,
    rows_by_id: dict,
    device: torch.device,
    prosody_temp: float = 0.85,
    flow_steps: int = 4,
    save_wav_dir: Path | None = None,
    check_stream: bool = True,
) -> dict:
    model.eval()
    mr_stft = MultiResSpectralLoss().to(device)
    win1024 = periodic_hann(1024, dtype=torch.float32).to(device)
    basis100 = slaney_mel_basis(n_fft=1024, n_mels=100).to(device)
    tracker = ComplementaryViterbiTracker(device=device)

    gt_waves, of_waves, e2e_waves, ref_v_masks = [], [], [], []
    of_mrs, of_lins, of_mel_l1s, of_vcm, op_mrs, op_mel_l1s = [], [], [], [], [], []
    gt_spans, e2e_spans = [], []
    e2e_j25, e2e_vv, wav_j25, wav_vv = 0, 0, 0, 0
    wav_errs, wav_onsets = [], []
    p_err_d, p_err_u = [], []
    stream_max_err = 0.0

    for idx, u in enumerate(items):
        _, gt_pref = _load_gt_full_and_prefix(u.id, rows_by_id)
        gt_waves.append(gt_pref)
        vf = u.voiced_frame.astype(np.bool_)
        ref_v_masks.append(vf)
        if vf.sum() >= 4:
            gt_spans.append(float(np.percentile(u.f0_st_frame[vf], 90) - np.percentile(u.f0_st_frame[vf], 10)))

        # OF (oracle clean v7 prosody)
        out_of = model.synthesize_utterance(
            u.phones, u.pclass, u.side_feats_22, u.is_stress,
            plan_seed=42 + idx,
            oracle_durations=u.durations,
            oracle_voiced_frame=vf.astype(np.float32),
            oracle_f0_st_frame=u.f0_st_frame,
            oracle_log_rms_frame=u.log_rms_frame,
            device=device,
        )
        w_of = out_of["pcm"][0, 0].cpu().numpy()[: len(gt_pref)]
        of_waves.append(w_of)

        if check_stream and idx < 2:
            out_st = model.synthesize_utterance(
                u.phones, u.pclass, u.side_feats_22, u.is_stress,
                plan_seed=42 + idx,
                oracle_durations=u.durations,
                oracle_voiced_frame=vf.astype(np.float32),
                oracle_f0_st_frame=u.f0_st_frame,
                oracle_log_rms_frame=u.log_rms_frame,
                chunk_sizes=[1, 2, 3, 7, 4, 8],
                device=device,
            )
            stream_max_err = max(stream_max_err, float((out_st["pcm"] - out_of["pcm"]).abs().max().item()))

        gt_t = torch.from_numpy(gt_pref).to(device)
        pt = torch.from_numpy(w_of).to(device)
        l_mr, l_lin, _, _ = mr_stft(pt[None, None], gt_t[None, None])
        m_gt = _reextract_mel(gt_t, win1024, basis100)
        m_pr = _reextract_mel(pt, win1024, basis100)
        t_min = min(m_gt.shape[-1], m_pr.shape[-1], len(vf))
        of_mrs.append(float(l_mr.item()))
        of_lins.append(float(l_lin.item()))
        of_mel_l1s.append(float((m_pr[:, :t_min] - m_gt[:, :t_min]).abs().mean().item()))
        vm = torch.from_numpy(vf[:t_min]).to(device)
        if vm.any():
            of_vcm.append(float((m_pr[37:70, :t_min] - m_pr[36:69, :t_min]).abs().mean(dim=0)[vm].mean().item()))

        if idx < 6:
            f0_hz_base = float(F0_REF_HZ) * np.power(2.0, u.f0_st_frame / 12.0)
            for mult, e_l in ((0.75, p_err_d), (1.35, p_err_u)):
                out_sh = model.synthesize_utterance(
                    u.phones, u.pclass, u.side_feats_22, u.is_stress,
                    plan_seed=42 + idx, pitch_scale=mult,
                    oracle_durations=u.durations,
                    oracle_voiced_frame=vf.astype(np.float32),
                    oracle_f0_st_frame=u.f0_st_frame,
                    oracle_log_rms_frame=u.log_rms_frame,
                    device=device,
                )
                w_sh = out_sh["pcm"][0, 0].cpu().numpy()
                f0_y, v_y, _, _, _ = tracker.track_utterance(w_sh, len(w_sh) // HOP_LENGTH)
                n_cmp = min(len(v_y), len(vf))
                both_v = vf[:n_cmp] & v_y[:n_cmp]
                if both_v.sum() >= 6:
                    target_st = 12.0 * np.log2(np.clip(f0_hz_base[:n_cmp] * mult, 65.0, 550.0) / float(F0_REF_HZ))
                    e_l.append(float(np.median(np.abs(f0_y[:n_cmp][both_v] - target_st[both_v]))))

        # OP
        out_op = model.synthesize_utterance(
            u.phones, u.pclass, u.side_feats_22, u.is_stress,
            plan_seed=42 + idx, prosody_temp=prosody_temp, flow_steps=flow_steps,
            oracle_durations=u.durations, device=device,
        )
        w_op = out_op["pcm"][0, 0].cpu().numpy()[: len(gt_pref)]
        l_mr_op, _, _, _ = mr_stft(torch.from_numpy(w_op)[None, None].to(device), gt_t[None, None])
        m_op = _reextract_mel(torch.from_numpy(w_op).to(device), win1024, basis100)
        t_op = min(m_gt.shape[-1], m_op.shape[-1])
        op_mrs.append(float(l_mr_op.item()))
        op_mel_l1s.append(float((m_op[:, :t_op] - m_gt[:, :t_op]).abs().mean().item()))

        # E2E
        out_e2e = model.synthesize_utterance(
            u.phones, u.pclass, u.side_feats_22, u.is_stress,
            plan_seed=42 + idx, prosody_temp=prosody_temp, flow_steps=flow_steps, device=device,
        )
        w_e2e = out_e2e["pcm"][0, 0].cpu().numpy()
        e2e_waves.append(w_e2e)

        ve = out_e2e["v_hard_frame"] > 0.5
        fe = out_e2e["f0_st_frame"]
        if ve.sum() >= 4:
            e2e_spans.append(float(np.percentile(fe[ve], 90) - np.percentile(fe[ve], 10)))
        vv = ve[:-1] & ve[1:]
        if vv.any():
            e2e_vv += int(vv.sum())
            e2e_j25 += int((np.abs(fe[1:] - fe[:-1])[vv] > 2.5).sum())

        f_w, v_w, _, c_w, _ = tracker.track_utterance(w_e2e, len(w_e2e) // HOP_LENGTH)
        Tm = min(len(v_w), len(ve))
        both_w = v_w[:Tm] & ve[:Tm] & (c_w[:Tm] >= 0.4)
        if both_w.any():
            wav_errs.append(np.abs(f_w[:Tm][both_w] - fe[:Tm][both_w]))
        vvw = v_w[:-1] & v_w[1:]
        if vvw.any():
            wav_vv += int(vvw.sum())
            wav_j25 += int((np.abs(f_w[1:] - f_w[:-1])[vvw] > 2.5).sum())

        if save_wav_dir is not None:
            _write_wav(save_wav_dir / f"{idx:02d}_{u.id}_of.wav", w_of)
            _write_wav(save_wav_dir / f"{idx:02d}_{u.id}_e2e.wav", w_e2e)

    aud_of = audit_corpus(
        [(u.id, cw, gw) for u, cw, gw in zip(items, of_waves, gt_waves, strict=True)],
        gt_unit_waves=gt_waves,
    )["summary"]
    pop_of = measure_popping_metrics(of_waves, sample_rate=SAMPLE_RATE, device="cpu", ref_voiced_masks=ref_v_masks)
    pop_e2e = measure_popping_metrics(e2e_waves, sample_rate=SAMPLE_RATE, device="cpu", ref_voiced_masks=None)
    e2e_qt = count_predicted_clock_sustained_quiet_tones(e2e_waves, sample_rate=SAMPLE_RATE)
    wt = np.concatenate(wav_errs) if wav_errs else np.array([0.0])

    return dict(
        size_report=model.size_report(),
        of_mr_mel=round(float(np.mean(of_mrs)), 4),
        of_lin_stft=round(float(np.mean(of_lins)), 4),
        of_re_mel_l1=round(float(np.mean(of_mel_l1s)), 4),
        of_vc_mid=round(float(np.mean(of_vcm)), 4),
        of_curv=round(float(aud_of["harmonic_curvature"]["mean_weighted_err"]), 4),
        of_q6_db=round(float(aud_of["fft_2048"]["quiet"]["mean_band_6_11k_delta_db"]), 2),
        of_qt=int(aud_of["local_100ms"]["confirmed_sustained_quiet_tones"]),
        e2e_qt=int(e2e_qt),
        op_mr_mel=round(float(np.mean(op_mrs)), 4),
        op_re_mel_l1=round(float(np.mean(op_mel_l1s)), 4),
        e2e_span_ratio=round(float(np.median(e2e_spans)) / max(float(np.median(gt_spans)), 1e-4), 3),
        e2e_j25_pct=round(100.0 * e2e_j25 / max(1, e2e_vv), 4),
        wav_j25_pct=round(100.0 * wav_j25 / max(1, wav_vv), 4),
        wav_f0_med_err=round(float(np.median(wt)), 3),
        wav_f0_p95_err=round(float(np.percentile(wt, 95)), 3),
        pop_of_mod=round(float(pop_of["pop_mod_ratio"]), 4),
        pop_e2e_mod=round(float(pop_e2e["pop_mod_ratio"]), 4),
        pitch_err_075_st=round(float(np.mean(p_err_d)) if p_err_d else -1.0, 3),
        pitch_err_135_st=round(float(np.mean(p_err_u)) if p_err_u else -1.0, 3),
        stream_max_err=float(stream_max_err),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--split", choices=("continuity", "s2_cal", "s2_confirm"), default="continuity")
    p.add_argument("--prosody-temp", type=float, default=0.85)
    p.add_argument("--flow-steps", type=int, default=4)
    p.add_argument("--both-fp32-w8", action="store_true")
    p.add_argument("--save-wavs", type=Path, default=None)
    p.add_argument("--allow-in-sample", action="store_true")
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    configure_runtime()
    dev = torch.device(args.device)
    corpus = RuneVoxV7Corpus(full_train=False, device="cpu")
    items = dict(continuity=corpus.continuity_items, s2_cal=corpus.cal_items, s2_confirm=corpus.confirm_items)[args.split]
    rows = {r["id"]: r for r in (json.loads(l) for l in (SEAL / "training-records.jsonl").read_bytes().splitlines())}

    for w8 in ([False, True] if args.both_fp32_w8 else [False]):
        m, cfg = load_unified_v7(args.ckpt, dev, w8_ptq=w8)
        if cfg.get("full_train", False) and args.split in ("s2_cal", "s2_confirm") and not args.allow_in_sample:
            raise RuntimeError("Refusing in-sample evaluation without --allow-in-sample")
        wdir = (args.save_wavs / ("w8" if w8 else "fp32")) if (args.save_wavs and args.both_fp32_w8) else args.save_wavs
        res = evaluate_v7_unified(m, items, rows, dev, prosody_temp=args.prosody_temp, flow_steps=args.flow_steps, save_wav_dir=wdir)
        tag = "W8  " if w8 else "FP32"
        print(f"[{tag}] {json.dumps(res)}", flush=True)


if __name__ == "__main__":
    main()
