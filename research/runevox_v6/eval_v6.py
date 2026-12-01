"""RuneVox v6 Rung 2–4 evaluator: unified `RuneVoxV6Unified` AND decoupled `Stage2V5 + MelBridgeVocoderV6`.

Evaluates unseen `continuity` / `s2_cal` / `s2_confirm` across:
- Oracle-Frame (`OF`): real-PCM MR-STFT, linear STFT, re-extracted mel L1, vcM, harmonic curvature,
  quiet 6-11 kHz delta, confirmed sustained quiet tones (`qt`), popping (`pop_mod`), AND formant-preserving
  pitch tracking at `0.75x` & `1.35x` (`pitch_err_st` + coarse spectral-envelope drift `pitch_env`).
- Oracle-Duration (`OP`) & Full End-to-End (`E2E`): F0 span ratio, predicted-clock quiet tones (`e2e_qt`),
  popping (`pop_e2e`), and speed-control sanity (`0.6x` / `1.8x`).
- Both `FP32` and simulated shipped `W8A32+FP16` PTQ (`--both-fp32-w8`), plus optional WAV rendering.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import wave

if __package__ != "research.runevox_v6":
    raise RuntimeError("Invoke via: ./research/runevox_v6/run.sh eval_v6 ...")

import numpy as np
import torch
import torch.nn.functional as F

from research.stage2_v3.data import Stage2V3Corpus
from research.stage2_v3.eval_pilot import (
    _load_gt_full_and_prefix,
    count_predicted_clock_sustained_quiet_tones,
    measure_popping_metrics,
)
from research.stage2_v3.features import F0_REF_HZ, HOP_LENGTH, SAMPLE_RATE, extract_yin_f0_and_rms
from research.stage2_v3.train import configure_runtime
from research.stage2_v5.eval_v5 import load_v5_model
from research.vocos_v4.audit import audit_corpus
from research.vocos_v4.data import SEAL
from research.vocos_v4.features import MEL_FLOOR, periodic_hann, slaney_mel_basis
from research.vocos_v4.losses import MultiResSpectralLoss

from .model import MelBridgeVocoderV6, RuneVoxV6Unified, apply_w8_ptq_inplace_v6
from .source import F0_MAX_HZ, F0_MIN_HZ


def _reextract_mel(wave_1d: torch.Tensor, win: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    w = wave_1d.float()
    pad = (1024 - 256) // 2
    wp = F.pad(w[None, None, :], (pad, pad), mode="reflect")[0, 0]
    sp = torch.stft(wp, 1024, hop_length=256, win_length=1024, window=win, center=False, return_complex=True)
    mag = torch.sqrt(sp.real.square() + sp.imag.square() + 1e-12)
    return torch.matmul(basis, mag).clamp_min(MEL_FLOOR).log()


def _write_wav(path: Path, wav_f32: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(wav_f32 * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())


def load_unified_v6(ckpt_path: Path, device: torch.device, w8_ptq: bool = False) -> tuple[RuneVoxV6Unified, dict]:
    st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = st["cfg"]
    m = RuneVoxV6Unified(
        head_name=cfg["head"],
        planner_dropout=0.0,
        acoustic_dropout=0.0,
        input_lookahead=int(cfg.get("input_lookahead", 0)),
    ).to(device).eval()
    m.load_state_dict(st["ema"], strict=True)
    if w8_ptq:
        apply_w8_ptq_inplace_v6(m)
    return m, cfg


def load_mel_bridge_v6(ckpt_path: Path, device: torch.device) -> tuple[MelBridgeVocoderV6, dict]:
    st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = st["cfg"]
    m = MelBridgeVocoderV6(cfg["head"]).to(device).eval()
    m.load_state_dict(st["ema"], strict=True)
    return m, cfg


@torch.inference_mode()
def evaluate_unified_model(
    model: RuneVoxV6Unified,
    items: list,
    rows_by_id: dict,
    device: torch.device,
    save_wav_dir: Path | None = None,
    check_stream: bool = True,
) -> dict:
    model.eval()
    mr_stft = MultiResSpectralLoss().to(device)
    win1024 = periodic_hann(1024, dtype=torch.float32).to(device)
    basis100 = slaney_mel_basis(n_fft=1024, n_mels=100).to(device)

    p_mean = model.phrase_mean.detach().cpu().numpy()
    p_std = np.maximum(model.phrase_std.detach().cpu().numpy(), 1e-4)
    rms_mean = float(model.local_rms_mean.item())
    rms_std = max(float(model.local_rms_std.item()), 1e-4)

    gt_waves, of_waves, op_waves, e2e_waves, ref_v_masks = [], [], [], [], []
    of_mrs, of_lins, of_mel_l1s, of_vcm = [], [], [], []
    op_mrs, op_mel_l1s = [], []
    gt_f0_spans, e2e_f0_spans = [], []
    p_err_d, p_err_u, p_env_d, p_env_u = [], [], [], []
    stream_max_err = 0.0

    for idx, u in enumerate(items):
        _, gt_pref = _load_gt_full_and_prefix(u.id, rows_by_id)
        gt_waves.append(gt_pref)
        vf = u.voiced_frame.astype(np.bool_)
        ref_v_masks.append(vf)
        if vf.sum() >= 4:
            fv = u.f0_st_frame.astype(np.float32)[vf]
            gt_f0_spans.append(float(np.percentile(fv, 90) - np.percentile(fv, 10)))

        # OF
        out_of = model.synthesize_utterance(
            u.phones, u.side_feats, u.is_stress,
            plan_seed=42 + idx,
            oracle_durations=u.durations,
            oracle_style_std=((u.phrase_raw.astype(np.float32) - p_mean) / p_std),
            oracle_voiced_frame=vf.astype(np.float32),
            oracle_f0_st_frame=u.f0_st_frame.astype(np.float32),
            oracle_rms_knots_std=((u.rms_knots_raw.astype(np.float32) - rms_mean) / rms_std),
            device=device,
        )
        w_of = out_of["pcm"][0, 0].cpu().numpy()[: len(gt_pref)]
        of_waves.append(w_of)

        # Spot-check chunk streaming parity on first 2 utterances
        if check_stream and idx < 2:
            out_st = model.synthesize_utterance(
                u.phones, u.side_feats, u.is_stress,
                plan_seed=42 + idx,
                oracle_durations=u.durations,
                oracle_style_std=((u.phrase_raw.astype(np.float32) - p_mean) / p_std),
                oracle_voiced_frame=vf.astype(np.float32),
                oracle_f0_st_frame=u.f0_st_frame.astype(np.float32),
                oracle_rms_knots_std=((u.rms_knots_raw.astype(np.float32) - rms_mean) / rms_std),
                chunk_sizes=[1, 2, 3, 7, 4, 8],
                device=device,
            )
            err = float((out_st["pcm"] - out_of["pcm"]).abs().max().item())
            stream_max_err = max(stream_max_err, err)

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

        # Formant-preserving pitch-shift probe (0.75x / 1.35x) on first 6 utterances
        if idx < 6:
            f0_hz_base = float(F0_REF_HZ) * np.power(2.0, u.f0_st_frame.astype(np.float32) / 12.0)
            for mult, e_l, env_l in ((0.75, p_err_d, p_env_d), (1.35, p_err_u, p_env_u)):
                out_sh = model.synthesize_utterance(
                    u.phones, u.side_feats, u.is_stress,
                    plan_seed=42 + idx,
                    pitch_scale=mult,
                    oracle_durations=u.durations,
                    oracle_style_std=((u.phrase_raw.astype(np.float32) - p_mean) / p_std),
                    oracle_voiced_frame=vf.astype(np.float32),
                    oracle_f0_st_frame=u.f0_st_frame.astype(np.float32),
                    oracle_rms_knots_std=((u.rms_knots_raw.astype(np.float32) - rms_mean) / rms_std),
                    device=device,
                )
                w_sh = out_sh["pcm"][0, 0]
                v_y, f0_y_st, _ = extract_yin_f0_and_rms(w_sh, n_frames=len(w_sh) // HOP_LENGTH, device=device, repair=True)
                n_cmp = min(len(v_y), len(vf))
                both_v = vf[:n_cmp] & v_y[:n_cmp]
                if both_v.sum() >= 6:
                    target_hz = np.clip(f0_hz_base[:n_cmp] * mult, F0_MIN_HZ, F0_MAX_HZ)
                    target_st = 12.0 * np.log2(target_hz / float(F0_REF_HZ))
                    e_l.append(float(np.median(np.abs(f0_y_st[:n_cmp][both_v] - target_st[both_v]))))
                m_sh = _reextract_mel(w_sh[: len(gt_pref)], win1024, basis100)
                tc = min(m_sh.shape[-1], m_pr.shape[-1], len(vf))
                if vf[:tc].any():
                    vm2 = torch.from_numpy(vf[:tc]).to(device)
                    env_pr = F.avg_pool1d(m_pr[:, :tc].transpose(0, 1).unsqueeze(1), kernel_size=9, stride=1, padding=4).squeeze(1)
                    env_sh = F.avg_pool1d(m_sh[:, :tc].transpose(0, 1).unsqueeze(1), kernel_size=9, stride=1, padding=4).squeeze(1)
                    env_l.append(float((env_sh[vm2, 15:80] - env_pr[vm2, 15:80]).abs().mean().item()))

        # OP (oracle durations, predicted prosody)
        out_op = model.synthesize_utterance(
            u.phones, u.side_feats, u.is_stress, plan_seed=42, oracle_durations=u.durations, device=device
        )
        w_op = out_op["pcm"][0, 0].cpu().numpy()[: len(gt_pref)]
        op_waves.append(w_op)
        l_mr_op, _, _, _ = mr_stft(torch.from_numpy(w_op)[None, None].to(device), gt_t[None, None])
        m_op = _reextract_mel(torch.from_numpy(w_op).to(device), win1024, basis100)
        t_op = min(m_gt.shape[-1], m_op.shape[-1])
        op_mrs.append(float(l_mr_op.item()))
        op_mel_l1s.append(float((m_op[:, :t_op] - m_gt[:, :t_op]).abs().mean().item()))

        # E2E
        out_e2e = model.synthesize_utterance(u.phones, u.side_feats, u.is_stress, plan_seed=42, device=device)
        w_e2e = out_e2e["pcm"][0, 0].cpu().numpy()
        e2e_waves.append(w_e2e)
        v_y, f0_y, _ = extract_yin_f0_and_rms(
            torch.from_numpy(w_e2e).to(device), n_frames=len(w_e2e) // HOP_LENGTH, device=device, repair=True
        )
        if v_y.sum() >= 4:
            e2e_f0_spans.append(float(np.percentile(f0_y[v_y], 90) - np.percentile(f0_y[v_y], 10)))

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

    return dict(
        mode="unified",
        head=model.head_name,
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
        text_f0_span_ratio=round(float(np.median(e2e_f0_spans) / max(np.median(gt_f0_spans), 1e-4)), 3),
        pop_of_mod=round(float(pop_of["pop_mod_ratio"]), 4),
        pop_e2e_mod=round(float(pop_e2e["pop_mod_ratio"]), 4),
        pitch_err_075_st=round(float(np.mean(p_err_d)) if p_err_d else -1.0, 3),
        pitch_err_135_st=round(float(np.mean(p_err_u)) if p_err_u else -1.0, 3),
        pitch_env_075=round(float(np.mean(p_env_d)) if p_env_d else -1.0, 3),
        pitch_env_135=round(float(np.mean(p_env_u)) if p_env_u else -1.0, 3),
        stream_max_err=float(stream_max_err),
    )


@torch.inference_mode()
def evaluate_decoupled_bridge(
    s2_ckpt: Path,
    head_ckpt: Path,
    items: list,
    rows_by_id: dict,
    device: torch.device,
    save_wav_dir: Path | None = None,
) -> dict:
    s2, _, _ = load_v5_model(s2_ckpt, device, w8_ptq=False)
    voc, _ = load_mel_bridge_v6(head_ckpt, device)
    mr_stft = MultiResSpectralLoss().to(device)
    win1024 = periodic_hann(1024, dtype=torch.float32).to(device)
    basis100 = slaney_mel_basis(n_fft=1024, n_mels=100).to(device)

    p_mean = s2.phrase_mean.detach().cpu().numpy()
    p_std = np.maximum(s2.phrase_std.detach().cpu().numpy(), 1e-4)
    rms_mean = float(s2.local_rms_mean.item())
    rms_std = max(float(s2.local_rms_std.item()), 1e-4)

    gt_waves, of_waves, e2e_waves, ref_v_masks = [], [], [], []
    of_mrs, of_lins, of_mel_l1s, of_vcm, op_mrs, op_mel_l1s = [], [], [], [], [], []
    gt_f0_spans, e2e_f0_spans = [], []

    for idx, u in enumerate(items):
        _, gt_pref = _load_gt_full_and_prefix(u.id, rows_by_id)
        gt_waves.append(gt_pref)
        vf = u.voiced_frame.astype(np.bool_)
        ref_v_masks.append(vf)
        if vf.sum() >= 4:
            fv = u.f0_st_frame.astype(np.float32)[vf]
            gt_f0_spans.append(float(np.percentile(fv, 90) - np.percentile(fv, 10)))

        out_of = s2.synthesize_utterance(
            u.phones, u.side_feats, u.is_stress,
            oracle_durations=u.durations,
            oracle_style_std=((u.phrase_raw.astype(np.float32) - p_mean) / p_std),
            oracle_voiced_frame=vf.astype(np.float32),
            oracle_f0_st_frame=u.f0_st_frame.astype(np.float32),
            oracle_rms_knots_std=((u.rms_knots_raw.astype(np.float32) - rms_mean) / rms_std),
            device=device,
        )
        f0_hz_of = float(F0_REF_HZ) * torch.pow(2.0, torch.from_numpy(out_of["f0_st_frame"])[None].to(device) / 12.0)
        v_of = torch.from_numpy(out_of["v_hard_frame"])[None].to(device)
        w_of = voc(out_of["mel_raw_v4"], f0_hz_of, v_of, [42 + idx])[0, 0].cpu().numpy()[: len(gt_pref)]
        of_waves.append(w_of)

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

        out_op = s2.synthesize_utterance(u.phones, u.side_feats, u.is_stress, plan_seed=42, oracle_durations=u.durations, device=device)
        f0_op = float(F0_REF_HZ) * torch.pow(2.0, torch.from_numpy(out_op["f0_st_frame"])[None].to(device) / 12.0)
        v_op = torch.from_numpy(out_op["v_hard_frame"])[None].to(device)
        w_op = voc(out_op["mel_raw_v4"], f0_op, v_op, [42])[0, 0].cpu().numpy()[: len(gt_pref)]
        l_mr_op, _, _, _ = mr_stft(torch.from_numpy(w_op)[None, None].to(device), gt_t[None, None])
        m_op = _reextract_mel(torch.from_numpy(w_op).to(device), win1024, basis100)
        t_op = min(m_gt.shape[-1], m_op.shape[-1])
        op_mrs.append(float(l_mr_op.item()))
        op_mel_l1s.append(float((m_op[:, :t_op] - m_gt[:, :t_op]).abs().mean().item()))

        out_e2e = s2.synthesize_utterance(u.phones, u.side_feats, u.is_stress, plan_seed=42, device=device)
        f0_e2e = float(F0_REF_HZ) * torch.pow(2.0, torch.from_numpy(out_e2e["f0_st_frame"])[None].to(device) / 12.0)
        v_e2e = torch.from_numpy(out_e2e["v_hard_frame"])[None].to(device)
        w_e2e = voc(out_e2e["mel_raw_v4"], f0_e2e, v_e2e, [42])[0, 0].cpu().numpy()
        e2e_waves.append(w_e2e)
        v_y, f0_y, _ = extract_yin_f0_and_rms(
            torch.from_numpy(w_e2e).to(device), n_frames=len(w_e2e) // HOP_LENGTH, device=device, repair=True
        )
        if v_y.sum() >= 4:
            e2e_f0_spans.append(float(np.percentile(f0_y[v_y], 90) - np.percentile(f0_y[v_y], 10)))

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

    return dict(
        mode="decoupled_bridge",
        head=voc.head_name,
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
        text_f0_span_ratio=round(float(np.median(e2e_f0_spans) / max(np.median(gt_f0_spans), 1e-4)), 3),
        pop_of_mod=round(float(pop_of["pop_mod_ratio"]), 4),
        pop_e2e_mod=round(float(pop_e2e["pop_mod_ratio"]), 4),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=None, help="Unified RuneVoxV6 checkpoint")
    p.add_argument("--s2-ckpt", type=Path, default=None, help="Decoupled Stage2V5 checkpoint")
    p.add_argument("--head-ckpt", type=Path, default=None, help="Decoupled MelBridgeVocoderV6 checkpoint")
    p.add_argument("--split", choices=("continuity", "s2_cal", "s2_confirm"), default="continuity")
    p.add_argument("--both-fp32-w8", action="store_true")
    p.add_argument("--w8-ptq", action="store_true")
    p.add_argument("--save-wavs", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--allow-in-sample", action="store_true")
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    configure_runtime()
    dev = torch.device(args.device)
    corpus = Stage2V3Corpus(full_train=False, device=args.device, verify_wav_hashes=False)
    items = dict(continuity=corpus.continuity_items, s2_cal=corpus.cal_items, s2_confirm=corpus.confirm_items)[args.split]
    rows = [json.loads(l) for l in (SEAL / "training-records.jsonl").read_bytes().splitlines()]
    rows_by_id = {r["id"]: r for r in rows}

    results = []
    if args.ckpt is not None:
        modes = [False, True] if args.both_fp32_w8 else [bool(args.w8_ptq)]
        for w8 in modes:
            m, cfg = load_unified_v6(args.ckpt, dev, w8_ptq=w8)
            if cfg.get("full_train", False) and args.split in ("s2_cal", "s2_confirm") and not args.allow_in_sample:
                raise RuntimeError(f"Refusing held-out split '{args.split}' on full_train ckpt {args.ckpt}")
            wdir = (args.save_wavs / ("w8" if w8 else "fp32")) if (args.save_wavs and args.both_fp32_w8) else args.save_wavs
            res = evaluate_unified_model(m, items, rows_by_id, dev, save_wav_dir=wdir)
            res["w8_ptq"] = bool(w8)
            res["split"] = args.split
            results.append(res)
            tag = "W8  " if w8 else "FP32"
            print(
                f"[{tag} UNIFIED {res['head']}] {res['size_report']['w8a32_mb']:.2f}MB "
                f"{res['size_report']['learned_macs_per_frame']/1e6:.2f}M MAC/f | "
                f"OF mr={res['of_mr_mel']:.4f} lin={res['of_lin_stft']:.4f} reMel={res['of_re_mel_l1']:.4f} "
                f"vcM={res['of_vc_mid']:.4f} curv={res['of_curv']:.4f} q6={res['of_q6_db']:+.2f}dB "
                f"qt={res['of_qt']}/{res['e2e_qt']} OP_mr={res['op_mr_mel']:.4f} span={res['text_f0_span_ratio']:.3f} "
                f"pop={res['pop_of_mod']:.4f}/{res['pop_e2e_mod']:.4f} "
                f"pErr={res['pitch_err_075_st']:.2f}/{res['pitch_err_135_st']:.2f}st "
                f"stream={res['stream_max_err']:.1e}",
                flush=True,
            )
    elif args.s2_ckpt is not None and args.head_ckpt is not None:
        res = evaluate_decoupled_bridge(args.s2_ckpt, args.head_ckpt, items, rows_by_id, dev, save_wav_dir=args.save_wavs)
        res["split"] = args.split
        results.append(res)
        print(
            f"[DECOUPLED {res['head']}] | "
            f"OF mr={res['of_mr_mel']:.4f} lin={res['of_lin_stft']:.4f} reMel={res['of_re_mel_l1']:.4f} "
            f"vcM={res['of_vc_mid']:.4f} curv={res['of_curv']:.4f} q6={res['of_q6_db']:+.2f}dB "
            f"qt={res['of_qt']}/{res['e2e_qt']} OP_mr={res['op_mr_mel']:.4f} span={res['text_f0_span_ratio']:.3f} "
            f"pop={res['pop_of_mod']:.4f}/{res['pop_e2e_mod']:.4f}",
            flush=True,
        )
    else:
        raise ValueError("Pass either --ckpt (unified) or both --s2-ckpt and --head-ckpt (decoupled)")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results if len(results) > 1 else results[0], indent=2))


if __name__ == "__main__":
    main()
