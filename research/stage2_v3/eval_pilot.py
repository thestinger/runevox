"""Stage 2 v3 evaluator: OF / OP / E2E acoustic, prosody, duration, tonal, harmonic-curvature, and calibrated anti-popping qualification suite."""
import argparse
import json
from pathlib import Path

if __package__ != "research.stage2_v3":
    raise RuntimeError("Invoke Stage 2 v3 eval_pilot as a package module: python -B -m research.stage2_v3.eval_pilot")

import numpy as np
import torch
import torch.nn.functional as F

from research.vocos_v4.audit import (
    _count_coherent_sustained_runs,
    _hann_scaled_complex_spec,
    _local_prominence_db,
    _precompute_coherence_basis,
    audit_corpus,
)
from research.vocos_v4.data import ROOT, load_wav_pcm16
from research.vocos_v4.losses import MultiResSpectralLoss

from .checkpoint import load_checkpoint_with_sha256
from .data import SEAL, Stage2V3Corpus
from .features import (
    HOP_LENGTH,
    N_FFT,
    PUNCT_IDS,
    SAMPLE_RATE,
    SPACE_ID,
    extract_yin_f0_and_rms,
    unstandardize_for_v4,
    waveform_to_mel,
)
from .model import Stage2V3Model
from .train import configure_runtime, load_frozen_v4


def _load_gt_full_and_prefix(uid: str, rows_by_id: dict) -> tuple[np.ndarray, np.ndarray]:
    row = rows_by_id[uid]
    pcm = load_wav_pcm16(ROOT / row["wav"], expected_samples=row["samples"])
    t = row["frames"]
    full = pcm.astype(np.float32) / np.float32(32768.0)
    return full, full[: t * HOP_LENGTH].copy()


def _gt_fricative_frame_mask(full_audio: np.ndarray, n_frames: int) -> np.ndarray:
    x = torch.from_numpy(full_audio.astype(np.float32))
    pad = (N_FFT - HOP_LENGTH) // 2
    x_pad = F.pad(x[None, None], (pad, pad), mode="reflect")[0, 0]
    frames = x_pad.unfold(0, N_FFT, HOP_LENGTH)[:n_frames].numpy()
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    zcr = np.mean(np.diff(np.signbit(frames), axis=1), axis=1)
    return (rms > 0.01) & (zcr > 0.25)


def _match_rms(wav: np.ndarray, target_rms: float) -> np.ndarray:
    cur = float(np.sqrt(np.mean(wav ** 2)))
    if cur < 1e-6:
        return wav
    return wav * (target_rms / cur)


def count_predicted_clock_sustained_quiet_tones(
    waves: list[np.ndarray], sample_rate: int = SAMPLE_RATE, min_freq_hz: float = 1200.0
) -> int:
    """Reference-free 512/128 Hann coherent sustained quiet-tone detector (>=1200 Hz) for predicted-clock waveforms."""
    loc_fft, loc_hop = 512, 128
    min_consec = max(1, int(np.ceil(0.100 * float(sample_rate) / float(loc_hop))))
    freqs = np.fft.rfftfreq(loc_fft, 1.0 / float(sample_rate))
    freq_mask = freqs >= float(min_freq_hz)
    df_q = np.linspace(-20.0, 20.0, 17, dtype=np.float64)
    rot_q, nyq_q = _precompute_coherence_basis(min_consec, loc_hop, df_q)
    total = 0
    for w in waves:
        x = np.asarray(w, dtype=np.float64)
        if len(x) < loc_fft + loc_hop * min_consec:
            continue
        zc = _hann_scaled_complex_spec(x, loc_fft, loc_hop)
        pc = zc.real ** 2 + zc.imag ** 2
        n_f = pc.shape[0]
        if n_f < min_consec:
            continue
        pc_db = 10.0 * np.log10(np.maximum(pc, 1e-18))
        idx = np.arange(loc_fft)[None, :] + np.arange(n_f)[:, None] * loc_hop
        x_pad = np.pad(x, (0, max(0, int(idx[-1, -1]) + 1 - len(x))))
        rms = np.sqrt(np.mean(x_pad[idx] ** 2, axis=1))
        quiet = rms < 0.01
        narrow_prom = _local_prominence_db(pc, guard=2, outer=5)
        mask = (narrow_prom > 6.0) & (pc_db > -85.0) & quiet[:, None] & freq_mask[None, :]
        total += _count_coherent_sustained_runs(
            mask, zc, pc, pc_db, min_consec, loc_fft, loc_hop, rot_q, nyq_q, r2_thresh=0.85
        )
    return int(total)


def measure_popping_metrics(
    waves: list[np.ndarray],
    sample_rate: int = SAMPLE_RATE,
    device: torch.device | str = "cpu",
    ref_voiced_masks: list[np.ndarray] | None = None,
) -> dict:
    """Calibrated physical anti-popping diagnostic suite targeting frame-rate amplitude modulation & synchronized harmonic micro-notches.

    When `ref_voiced_masks` is supplied (for aligned OF/OP comparisons), uses the common reference voiced mask
    so differences cannot be hidden by voicing shifts; otherwise derives centered YIN voicing from each waveform.
    """
    win = 256
    hop = 64
    fs_env = float(sample_rate) / float(hop)  # 344.53125 Hz
    freqs = np.fft.rfftfreq(win, 1.0 / float(sample_rate))
    mid_mask = (freqs >= 500.0) & (freqs <= 4000.0)
    b0_mask = (freqs >= 300.0) & (freqs < 1200.0)
    b1_mask = (freqs >= 1200.0) & (freqs < 2800.0)
    b2_mask = (freqs >= 2800.0) & (freqs <= 5000.0)
    hann = np.hanning(win + 1)[:-1].astype(np.float64)

    mod_hi_sum = 0.0
    mod_lo_sum = 0.0
    all_sync_dips: list[np.ndarray] = []
    all_bin_d2: list[np.ndarray] = []
    notch_count = 0
    voiced_interior_frames = 0
    hop_ratios: list[float] = []

    for w_idx, w in enumerate(waves):
        x = np.asarray(w, dtype=np.float32)
        n_256 = len(x) // HOP_LENGTH
        if n_256 < 8:
            continue
        xt = torch.from_numpy(x)
        if ref_voiced_masks is not None:
            voiced_256 = np.asarray(ref_voiced_masks[w_idx], dtype=np.bool_)[:n_256]
        else:
            voiced_256, _, _ = extract_yin_f0_and_rms(xt, n_frames=n_256, device=device, repair=True)

        # Voiced interior per-harmonic-bin temporal 2nd-difference curvature (400..4000 Hz, Slaney bins 15..70)
        if n_256 >= 5:
            mel_db = waveform_to_mel(xt, n_frames=n_256).numpy() * (20.0 / np.log(10.0))
            iv = np.zeros(n_256, dtype=np.bool_)
            for t in range(2, n_256 - 2):
                if voiced_256[t - 2 : t + 3].all():
                    iv[t] = True
            if iv.any():
                idx_iv = np.flatnonzero(iv)
                d2_bin = np.abs(mel_db[15:70, idx_iv + 1] - 2.0 * mel_db[15:70, idx_iv] + mel_db[15:70, idx_iv - 1])
                all_bin_d2.append(d2_bin.reshape(-1))

        # Hop-boundary click ratio (second-difference energy at 256-sample boundaries vs interior)
        if len(x) >= 1024:
            d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
            idx_b = np.arange(HOP_LENGTH - 1, len(d2), HOP_LENGTH)
            mask_b = np.zeros(len(d2), dtype=np.bool_)
            mask_b[idx_b] = True
            if mask_b.any() and (~mask_b).any():
                b_rms = float(np.sqrt(np.mean(d2[mask_b] ** 2)))
                i_rms = float(np.sqrt(np.mean(d2[~mask_b] ** 2)))
                if i_rms > 1e-7:
                    hop_ratios.append(b_rms / i_rms)

        # Short-window 256/64 STFT
        n_64 = (len(x) - win) // hop + 1
        if n_64 < 16:
            continue
        x64 = x.astype(np.float64)
        frames = np.lib.stride_tricks.sliding_window_view(x64, win)[::hop][:n_64]
        spec = np.fft.rfft(frames * hann[None, :], axis=-1)
        pwr = spec.real ** 2 + spec.imag ** 2  # [T64, 129]

        e_mid = 10.0 * np.log10(np.maximum(pwr[:, mid_mask].mean(axis=1), 1e-12))
        b0 = 10.0 * np.log10(np.maximum(pwr[:, b0_mask].mean(axis=1), 1e-12))
        b1 = 10.0 * np.log10(np.maximum(pwr[:, b1_mask].mean(axis=1), 1e-12))
        b2 = 10.0 * np.log10(np.maximum(pwr[:, b2_mask].mean(axis=1), 1e-12))

        # Map each 64-hop center to its nearest 256-hop YIN frame center (zero 5.8 ms lag!)
        centers = np.arange(n_64, dtype=np.float64) * float(hop) + 0.5 * float(win)
        yin_idx = np.clip(
            np.rint((centers - 0.5 * float(HOP_LENGTH)) / float(HOP_LENGTH)).astype(np.int64),
            0,
            n_256 - 1,
        )
        v64 = voiced_256[yin_idx]

        # 1. Modulation spectrum ratio 20..43 Hz / 2..8 Hz over voiced runs >= 32 frames (~93 ms)
        i = 0
        while i < n_64:
            if v64[i]:
                j = i
                while j < n_64 and v64[j]:
                    j += 1
                L = j - i
                if L >= 32:
                    seg = e_mid[i:j]
                    t_ax = np.linspace(-1.0, 1.0, L)
                    slope = float(np.dot(t_ax, seg - seg.mean()) / max(float(np.dot(t_ax, t_ax)), 1e-12))
                    seg_dt = seg - (seg.mean() + slope * t_ax)
                    w_seg = np.hanning(L + 1)[:-1]
                    n_pad = max(256, 1 << (L - 1).bit_length())
                    psd = np.abs(np.fft.rfft(seg_dt * w_seg, n=n_pad)) ** 2
                    f_mod = np.fft.rfftfreq(n_pad, 1.0 / fs_env)
                    p_hi = float(psd[(f_mod >= 20.0) & (f_mod <= 43.0)].sum())
                    p_lo = float(psd[(f_mod >= 2.0) & (f_mod <= 8.0)].sum())
                    mod_hi_sum += p_hi
                    mod_lo_sum += p_lo
                i = j
            else:
                i += 1

        # 2. Interior voiced synchronized 3-band local micro-dip
        if n_64 >= 9:
            interior = np.zeros(n_64, dtype=np.bool_)
            for k in range(3, n_64 - 3):
                if v64[k - 3 : k + 4].all():
                    interior[k] = True
            if interior.any():
                idx_in = np.flatnonzero(interior)
                voiced_interior_frames += len(idx_in)
                dips = []
                for bk in (b0, b1, b2):
                    flank_l = np.maximum(bk[idx_in - 3], bk[idx_in - 2])
                    flank_r = np.maximum(bk[idx_in + 2], bk[idx_in + 3])
                    dip_k = 0.5 * (flank_l + flank_r) - bk[idx_in]
                    dips.append(dip_k)
                # Median across 3 harmonic bands = dip present in >= 2 of 3 harmonic bands simultaneously
                sync_dip = np.median(np.stack(dips, axis=0), axis=0)
                all_sync_dips.append(sync_dip)

                # Local peaks >= 3.0 dB separated by >= 3 hops
                full_sync = np.full(n_64, -99.0, dtype=np.float64)
                full_sync[idx_in] = sync_dip
                last_hit = -10
                for k in idx_in:
                    if (
                        full_sync[k] >= 3.0
                        and full_sync[k] >= full_sync[k - 1]
                        and full_sync[k] > full_sync[k + 1]
                        and (k - last_hit) >= 3
                    ):
                        notch_count += 1
                        last_hit = k

    pop_mod_ratio = float(mod_hi_sum / max(mod_lo_sum, 1e-12))
    voiced_sec = float(voiced_interior_frames) / fs_env
    pop_notch_per_sec = float(notch_count / max(voiced_sec, 1e-6)) if voiced_interior_frames > 0 else 0.0
    if all_sync_dips:
        cat_dips = np.concatenate(all_sync_dips, axis=0)
        pop_dip_p95 = float(np.percentile(cat_dips, 95))
        pop_dip_p99 = float(np.percentile(cat_dips, 99))
    else:
        pop_dip_p95, pop_dip_p99 = 0.0, 0.0

    if all_bin_d2:
        cat_d2 = np.concatenate(all_bin_d2, axis=0)
        pop_bin_d2_mean = float(cat_d2.mean())
        pop_bin_d2_p95 = float(np.percentile(cat_d2, 95))
    else:
        pop_bin_d2_mean, pop_bin_d2_p95 = 0.0, 0.0

    return dict(
        pop_bin_d2_mean_db=pop_bin_d2_mean,
        pop_bin_d2_p95_db=pop_bin_d2_p95,
        pop_mod_ratio=pop_mod_ratio,
        pop_dip_p95_db=pop_dip_p95,
        pop_dip_p99_db=pop_dip_p99,
        pop_notch_per_sec=pop_notch_per_sec,
        hop_click_ratio=float(np.mean(hop_ratios)) if hop_ratios else 1.0,
        voiced_interior_sec=voiced_sec,
    )


def _mel_detail_stats(mel_raw: np.ndarray, voiced_mask: np.ndarray) -> dict:
    """Compute vc_low, vc_mid (voiced frames) and dt_all (all frames) strictly in raw log-mel units."""
    vm = np.asarray(voiced_mask, dtype=np.bool_)
    if vm.any():
        vc_low = float(np.abs(mel_raw[1:36, vm] - mel_raw[:35, vm]).mean())
        vc_mid = float(np.abs(mel_raw[37:70, vm] - mel_raw[36:69, vm]).mean())
    else:
        vc_low, vc_mid = 0.0, 0.0
    dt_all = float(np.abs(mel_raw[:, 1:] - mel_raw[:, :-1]).mean()) if mel_raw.shape[1] > 1 else 0.0
    return dict(vc_low=vc_low, vc_mid=vc_mid, dt_all=dt_all)


@torch.inference_mode()
def evaluate_split(
    model: Stage2V3Model,
    vocoder: torch.nn.Module,
    corpus: Stage2V3Corpus,
    items: list,
    rows_by_id: dict,
    device: torch.device,
    phrase_temp: float = 0.35,
    plan_temp: float = 0.35,
    seed: int = 777,
) -> dict:
    mr_loss = MultiResSpectralLoss().to(device)

    # 1. Ground truth & Oracle Stage 1 v4 baselines
    gt_waves, oracle_v4_waves, fric_masks, gt_rms_list, ov4_rms_list = [], [], [], [], []
    gt_f0_spans, gt_rms_spans, gt_voiced_fracs, gt_sib_p90s = [], [], [], []
    gt_vc_lows, gt_vc_mids, gt_dts = [], [], []
    for u in items:
        full_w, gt_w = _load_gt_full_and_prefix(u.id, rows_by_id)
        gt_waves.append(gt_w)
        gt_rms_list.append(float(np.sqrt(np.mean(gt_w ** 2))))
        mel_std_np = u.mel_std.astype(np.float32)
        mel_raw_t = unstandardize_for_v4(torch.from_numpy(mel_std_np)[None].to(device))
        mel_raw_np = mel_raw_t[0].cpu().numpy()
        ov4 = vocoder(mel_raw_t, use_bf16=False)[0, 0].cpu().numpy()
        oracle_v4_waves.append(ov4)
        ov4_rms_list.append(float(np.sqrt(np.mean(ov4 ** 2))))

        ds = _mel_detail_stats(mel_raw_np, u.voiced_frame)
        gt_vc_lows.append(ds["vc_low"])
        gt_vc_mids.append(ds["vc_mid"])
        gt_dts.append(ds["dt_all"])

        voiced, f0_st, log_rms = extract_yin_f0_and_rms(torch.from_numpy(full_w), n_frames=u.frames, device=device, repair=True)
        gt_voiced_fracs.append(float(voiced.mean()))
        if voiced.sum() >= 4:
            gt_f0_spans.append(float(np.percentile(f0_st[voiced], 90) - np.percentile(f0_st[voiced], 10)))
        gt_rms_spans.append(float(np.percentile(log_rms, 90) - np.percentile(log_rms, 10)))
        fmask = _gt_fricative_frame_mask(full_w, u.frames) & (~voiced)
        fric_masks.append(fmask)
        f_pair = fmask[1:] & fmask[:-1]
        dt_hi = np.abs(mel_std_np[70:, 1:] - mel_std_np[70:, :-1]).mean(axis=0)
        if f_pair.any():
            gt_sib_p90s.append(float(np.percentile(dt_hi[f_pair], 90)))

    gt_med_f0_span = float(np.median(gt_f0_spans))
    gt_med_rms_span = float(np.median(gt_rms_spans))
    gt_mean_voiced_frac = float(np.mean(gt_voiced_fracs))
    gt_med_sib_p90 = float(np.median(gt_sib_p90s))
    oracle_tonal = audit_corpus([(u.id, ow, gw) for u, ow, gw in zip(items, oracle_v4_waves, gt_waves)], gt_unit_waves=gt_waves)["summary"]
    oracle_quiet_6_11 = float(oracle_tonal["fft_2048"]["quiet"]["mean_band_6_11k_delta_db"])
    oracle_curv = float(oracle_tonal["harmonic_curvature"]["mean_weighted_err"])
    ref_v_masks = [u.voiced_frame for u in items]
    oracle_pop_ref = measure_popping_metrics(oracle_v4_waves, device=device, ref_voiced_masks=ref_v_masks)
    oracle_pop_self = measure_popping_metrics(oracle_v4_waves, device=device)
    gt_pop = measure_popping_metrics(gt_waves, device=device, ref_voiced_masks=ref_v_masks)

    # 2. Duration evaluation (deterministic, seed-invariant)
    phone_errs, word_errs, utt_apes, utt_signed = [], [], [], []
    lex_errs, sp_errs, pu_errs = [], [], []
    for idx, u in enumerate(items):
        syn = model.synthesize_utterance(
            u.phones, u.side_feats, u.is_stress, plan_seed=seed + idx, phrase_temp=0.0, plan_temp=0.0, device=device
        )
        pred_d = syn["durations"]
        non_s = ~u.is_stress
        phone_errs.extend(np.abs(pred_d[non_s] - u.durations[non_s]).tolist())
        for s, e in u.word_spans:
            word_errs.append(abs(int(pred_d[s:e].sum()) - int(u.durations[s:e].sum())))
        t_p, t_g = int(pred_d.sum()), int(u.durations.sum())
        utt_apes.append(abs(t_p - t_g) / float(t_g))
        utt_signed.append((t_p - t_g) / float(t_g))
        for pid, dp, dg in zip(u.phones, pred_d, u.durations, strict=True):
            p_i = int(pid)
            diff = abs(int(dp) - int(dg))
            if p_i == SPACE_ID:
                sp_errs.append(diff)
            elif p_i in PUNCT_IDS:
                pu_errs.append(diff)
            elif p_i not in (156, 157):
                lex_errs.append(diff)

    dur_mape = float(100.0 * np.mean(utt_apes))
    dur_bias = float(100.0 * np.mean(utt_signed))
    dur_metrics = dict(
        phone_mae=float(np.mean(phone_errs)),
        word_mae=float(np.mean(word_errs)),
        utt_mape_pct=dur_mape,
        utt_signed_bias_pct=dur_bias,
        lexical_mae=float(np.mean(lex_errs)) if lex_errs else 0.0,
        space_mae=float(np.mean(sp_errs)) if sp_errs else 0.0,
        punct_mae=float(np.mean(pu_errs)) if pu_errs else 0.0,
        gates=dict(
            phone_mae_le_250=float(np.mean(phone_errs)) <= 2.50,
            word_mae_le_500=float(np.mean(word_errs)) <= 5.00,
            utt_mape_lt_600=dur_mape < 6.00,
            utt_bias_le_100=abs(dur_bias) <= 1.00,
        ),
    )

    # 3. OF (oracle durations + exact frame YIN F0 + oracle voicing + oracle RMS knots)
    of_waves, of_mel_l1s, of_mr_mels, of_vc_lows, of_vc_mids, of_dts, of_rms_ratios = [], [], [], [], [], [], []
    # 3b. OK (oracle durations + oracle half-phone F0 knots reconstructed via inference path + oracle voicing/RMS)
    ok_waves, ok_mel_l1s, ok_mr_mels, ok_vc_lows, ok_vc_mids, ok_dts, ok_rms_ratios = [], [], [], [], [], [], []
    # 4. OP (oracle durations + predicted planner prosody)
    op_waves, op_mel_l1s, op_vc_lows, op_vc_mids, op_dts, op_sib_p90s, op_rms_ratios = [], [], [], [], [], [], []
    # 5. E2E (predicted durations + predicted planner prosody)
    e2e_waves, e2e_vc_lows, e2e_vc_mids, e2e_dts = [], [], [], []
    e2e_f0_spans, e2e_rms_spans, e2e_v_fracs, e2e_mv_fracs = [], [], [], []
    e2e_voiced_utts = 0

    for idx, u in enumerate(items):
        p_std = corpus.standardize_phrase(u.phrase_raw)
        rms_std = corpus.standardize_rms(u.rms_knots_raw)
        gt_m = u.mel_std.astype(np.float32)
        w_ov4_t = torch.from_numpy(oracle_v4_waves[idx])[None, None].to(device)

        # OF
        syn_of = model.synthesize_utterance(
            u.phones, u.side_feats, u.is_stress, plan_seed=seed + idx, phrase_temp=0.0, plan_temp=0.0,
            oracle_durations=u.durations, oracle_style_std=p_std, oracle_voiced_frame=u.voiced_frame,
            oracle_f0_st_frame=u.f0_st_frame.astype(np.float32), oracle_rms_knots_std=rms_std, device=device,
        )
        w_of_t = vocoder(syn_of["mel_raw_v4"], use_bf16=False)
        w_of = w_of_t[0, 0].cpu().numpy()
        of_waves.append(w_of)
        l_mrm, _, _, _ = mr_loss(w_of_t, w_ov4_t)
        of_mr_mels.append(float(l_mrm.item()))

        y_of = syn_of["y_std"][0].cpu().numpy()
        r_of = syn_of["mel_raw_v4"][0].cpu().numpy()
        of_mel_l1s.append(float(np.abs(y_of - gt_m).mean()))
        ds_of = _mel_detail_stats(r_of, u.voiced_frame)
        of_vc_lows.append(ds_of["vc_low"])
        of_vc_mids.append(ds_of["vc_mid"])
        of_dts.append(ds_of["dt_all"])
        of_rms_ratios.append(float(np.sqrt(np.mean(w_of ** 2)) / max(ov4_rms_list[idx], 1e-6)))

        # OK (isolates half-phone knot interpolation loss vs frame-level F0)
        syn_ok = model.synthesize_utterance(
            u.phones, u.side_feats, u.is_stress, plan_seed=seed + idx, phrase_temp=0.0, plan_temp=0.0,
            oracle_durations=u.durations, oracle_style_std=p_std, oracle_voiced_frame=u.voiced_frame,
            oracle_f0_knots_norm=u.f0_knots_norm, oracle_f0_valid_mask=u.f0_valid_mask,
            oracle_rms_knots_std=rms_std, device=device,
        )
        w_ok_t = vocoder(syn_ok["mel_raw_v4"], use_bf16=False)
        w_ok = w_ok_t[0, 0].cpu().numpy()
        ok_waves.append(w_ok)
        l_mrm_ok, _, _, _ = mr_loss(w_ok_t, w_ov4_t)
        ok_mr_mels.append(float(l_mrm_ok.item()))
        y_ok = syn_ok["y_std"][0].cpu().numpy()
        r_ok = syn_ok["mel_raw_v4"][0].cpu().numpy()
        ok_mel_l1s.append(float(np.abs(y_ok - gt_m).mean()))
        ds_ok = _mel_detail_stats(r_ok, u.voiced_frame)
        ok_vc_lows.append(ds_ok["vc_low"])
        ok_vc_mids.append(ds_ok["vc_mid"])
        ok_dts.append(ds_ok["dt_all"])
        ok_rms_ratios.append(float(np.sqrt(np.mean(w_ok ** 2)) / max(ov4_rms_list[idx], 1e-6)))

        # OP
        syn_op = model.synthesize_utterance(
            u.phones, u.side_feats, u.is_stress, plan_seed=seed + idx,
            phrase_temp=phrase_temp, plan_temp=plan_temp, oracle_durations=u.durations, device=device,
        )
        w_op = vocoder(syn_op["mel_raw_v4"], use_bf16=False)[0, 0].cpu().numpy()
        op_waves.append(w_op)
        y_op = syn_op["y_std"][0].cpu().numpy()
        r_op = syn_op["mel_raw_v4"][0].cpu().numpy()
        op_mel_l1s.append(float(np.abs(y_op - gt_m).mean()))
        ds_op = _mel_detail_stats(r_op, syn_op["v_hard_frame"] > 0.5)
        op_vc_lows.append(ds_op["vc_low"])
        op_vc_mids.append(ds_op["vc_mid"])
        op_dts.append(ds_op["dt_all"])
        op_rms_ratios.append(float(np.sqrt(np.mean(w_op ** 2)) / max(ov4_rms_list[idx], 1e-6)))
        f_pair = fric_masks[idx][1:] & fric_masks[idx][:-1]
        dt_op = np.abs(y_op[70:, 1:] - y_op[70:, :-1]).mean(axis=0)
        if f_pair.any():
            op_sib_p90s.append(float(np.percentile(dt_op[f_pair], 90)))

        # E2E
        syn_e2e = model.synthesize_utterance(
            u.phones, u.side_feats, u.is_stress, plan_seed=seed + idx,
            phrase_temp=phrase_temp, plan_temp=plan_temp, device=device,
        )
        w_e2e_t = vocoder(syn_e2e["mel_raw_v4"], use_bf16=False)[0, 0]
        w_e2e = w_e2e_t.cpu().numpy()
        e2e_waves.append(w_e2e)
        ds_e2e = _mel_detail_stats(syn_e2e["mel_raw_v4"][0].cpu().numpy(), syn_e2e["v_hard_frame"] > 0.5)
        e2e_vc_lows.append(ds_e2e["vc_low"])
        e2e_vc_mids.append(ds_e2e["vc_mid"])
        e2e_dts.append(ds_e2e["dt_all"])

        T_e2e = int(syn_e2e["durations"].sum())
        v_t, f0_t, rms_t = extract_yin_f0_and_rms(w_e2e_t, n_frames=T_e2e, device=device, repair=True)
        e2e_v_fracs.append(float(v_t.mean()))
        if v_t.sum() >= 4:
            e2e_voiced_utts += 1
            e2e_f0_spans.append(float(np.percentile(f0_t[v_t], 90) - np.percentile(f0_t[v_t], 10)))
        e2e_rms_spans.append(float(np.percentile(rms_t, 90) - np.percentile(rms_t, 10)))

        w_m = _match_rms(w_e2e, gt_rms_list[idx])
        v_m, _, _ = extract_yin_f0_and_rms(torch.from_numpy(w_m), n_frames=T_e2e, device=device, repair=True)
        e2e_mv_fracs.append(float(v_m.mean()))

    of_tonal = audit_corpus([(u.id, cw, gw) for u, cw, gw in zip(items, of_waves, gt_waves)], gt_unit_waves=gt_waves)["summary"]
    pred_sust = count_predicted_clock_sustained_quiet_tones(e2e_waves)
    # Aligned OF/OK/OP use common GT voiced mask for curvature/dip comparisons;
    # also measure candidate self-YIN voiced coverage on OF so silence can never pass of_pop_clean!
    of_pop = measure_popping_metrics(of_waves, device=device, ref_voiced_masks=ref_v_masks)
    of_pop_self = measure_popping_metrics(of_waves, device=device)
    of_pop["self_voiced_interior_sec"] = of_pop_self["voiced_interior_sec"]
    ok_pop = measure_popping_metrics(ok_waves, device=device, ref_voiced_masks=ref_v_masks)
    op_pop = measure_popping_metrics(op_waves, device=device, ref_voiced_masks=ref_v_masks)
    e2e_pop = measure_popping_metrics(e2e_waves, device=device)

    vc_low_of = float(np.mean(of_vc_lows))
    vc_mid_of = float(np.mean(of_vc_mids))
    dt_all_of = float(np.mean(of_dts))
    rms_ratio_of = float(np.mean(of_rms_ratios))
    curv_of = float(of_tonal["harmonic_curvature"]["mean_weighted_err"])
    q611_diff_of = abs(float(of_tonal["fft_2048"]["quiet"]["mean_band_6_11k_delta_db"]) - oracle_quiet_6_11)
    conf_sust_of = int(of_tonal["local_100ms"]["confirmed_sustained_quiet_tones"])

    voiced_cov = float(e2e_voiced_utts) / float(max(1, len(items)))
    v_rate = float(np.mean(e2e_v_fracs)) / max(gt_mean_voiced_frac, 1e-6)
    mv_rate = float(np.mean(e2e_mv_fracs)) / max(gt_mean_voiced_frac, 1e-6)
    f0_ratio = float(np.median(e2e_f0_spans)) / max(gt_med_f0_span, 1e-6) if e2e_f0_spans else 0.0
    rms_ratio = float(np.median(e2e_rms_spans)) / max(gt_med_rms_span, 1e-6) if e2e_rms_spans else 0.0
    sib_ratio = float(np.median(op_sib_p90s)) / max(gt_med_sib_p90, 1e-6) if op_sib_p90s else 0.0

    # Anti-popping gates (strictly relative to Oracle Stage 1 v4 on the exact same split + candidate self-YIN coverage floor!)
    of_pop_ok = (
        of_pop["self_voiced_interior_sec"] >= 0.80 * oracle_pop_self["voiced_interior_sec"]
        and of_pop["pop_bin_d2_p95_db"] <= oracle_pop_ref["pop_bin_d2_p95_db"] + 0.50
        and of_pop["pop_dip_p95_db"] <= oracle_pop_ref["pop_dip_p95_db"] + 0.50
    )
    e2e_pop_ok = (
        e2e_pop["voiced_interior_sec"] >= 0.70 * oracle_pop_self["voiced_interior_sec"]
        and e2e_pop["pop_bin_d2_p95_db"] <= oracle_pop_self["pop_bin_d2_p95_db"] + 0.50
        and e2e_pop["pop_dip_p95_db"] <= oracle_pop_self["pop_dip_p95_db"] + 0.50
    )

    gates = dict(
        # Acoustic detail & cleanliness gates (OF, raw log-mel units)
        vc_low_ge_069=vc_low_of >= 0.69,
        vc_mid_ge_046=vc_mid_of >= 0.46,
        dt_all_044_049=0.44 <= dt_all_of <= 0.49,
        rms_within_5pct=0.95 <= rms_ratio_of <= 1.05,
        harmonic_curvature_le_022=curv_of <= 0.22,
        quiet_6_11k_le_2db=q611_diff_of <= 2.0,
        zero_confirmed_sustained=conf_sust_of == 0,
        zero_pred_clock_sustained=pred_sust == 0,
        # Calibrated anti-popping gates (OF + E2E)
        of_pop_clean=of_pop_ok,
        e2e_pop_clean=e2e_pop_ok,
        # Prosody & duration gates (E2E)
        voiced_cov_ge_95pct=voiced_cov >= 0.95,
        voiced_rate_080_125=0.80 <= v_rate <= 1.25,
        matched_rms_voiced_080_125=0.80 <= mv_rate <= 1.25,
        f0_span_080_125=0.80 <= f0_ratio <= 1.25,
        rms_span_080_125=0.80 <= rms_ratio <= 1.25,
        sibilant_p90_080_125=0.80 <= sib_ratio <= 1.25,
        phone_mae_le_250=dur_metrics["gates"]["phone_mae_le_250"],
        word_mae_le_500=dur_metrics["gates"]["word_mae_le_500"],
        utt_mape_lt_600=dur_mape < 6.00,
        utt_bias_le_100=abs(dur_bias) <= 1.00,
    )

    return dict(
        n_items=len(items),
        phrase_temp=float(phrase_temp),
        plan_temp=float(plan_temp),
        gt_baselines=dict(
            vc_low=float(np.mean(gt_vc_lows)),
            vc_mid=float(np.mean(gt_vc_mids)),
            dt_all=float(np.mean(gt_dts)),
            med_f0_span_st=gt_med_f0_span,
            mean_voiced_frac=gt_mean_voiced_frac,
            med_rms_span=gt_med_rms_span,
            med_sib_p90=gt_med_sib_p90,
            oracle_v4_quiet_6_11k_db=oracle_quiet_6_11,
            oracle_v4_curvature=oracle_curv,
            oracle_v4_pop_ref=oracle_pop_ref,
            oracle_v4_pop_self=oracle_pop_self,
            gt_pop=gt_pop,
        ),
        duration=dur_metrics,
        of=dict(
            mel_l1=float(np.mean(of_mel_l1s)),
            mr_stft_mel=float(np.mean(of_mr_mels)),
            vc_low=vc_low_of,
            vc_mid=vc_mid_of,
            dt_all=dt_all_of,
            rms_ratio_vs_v4=rms_ratio_of,
            harmonic_curvature=curv_of,
            harmonic_curvature_ratio_vs_v4=float(curv_of / max(oracle_curv, 1e-6)),
            quiet_6_11k_delta_vs_oracle_db=q611_diff_of,
            confirmed_sustained_quiet_tones=conf_sust_of,
            confirmed_tonal_events=int(of_tonal["local_100ms"]["confirmed_tonal_events"]),
            pop=of_pop,
        ),
        ok=dict(
            mel_l1=float(np.mean(ok_mel_l1s)),
            mr_stft_mel=float(np.mean(ok_mr_mels)),
            vc_low=float(np.mean(ok_vc_lows)),
            vc_mid=float(np.mean(ok_vc_mids)),
            dt_all=float(np.mean(ok_dts)),
            rms_ratio_vs_v4=float(np.mean(ok_rms_ratios)),
            pop=ok_pop,
        ),
        op=dict(
            mel_l1=float(np.mean(op_mel_l1s)),
            vc_low=float(np.mean(op_vc_lows)),
            vc_mid=float(np.mean(op_vc_mids)),
            dt_all=float(np.mean(op_dts)),
            rms_ratio_vs_v4=float(np.mean(op_rms_ratios)),
            sibilant_p90_ratio=sib_ratio,
            pop=op_pop,
        ),
        e2e=dict(
            vc_low=float(np.mean(e2e_vc_lows)),
            vc_mid=float(np.mean(e2e_vc_mids)),
            dt_all=float(np.mean(e2e_dts)),
            voiced_utt_coverage=voiced_cov,
            voiced_frame_rate_ratio=v_rate,
            matched_rms_voiced_rate_ratio=mv_rate,
            text_f0_span_ratio=f0_ratio,
            text_rms_span_ratio=rms_ratio,
            pred_clock_sustained_quiet_tones=pred_sust,
            pop=e2e_pop,
        ),
        gates=gates,
        qualification_passed=all(gates.values()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=("s2_cal", "s2_confirm", "continuity"), default="s2_confirm")
    p.add_argument("--phrase-temp", type=float, default=0.35)
    p.add_argument("--plan-temp", type=float, default=0.35)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    configure_runtime()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    state, ckpt_sha = load_checkpoint_with_sha256(args.checkpoint, verify_code=False)
    is_full_refit = bool(state["cfg"].get("full_train", False))
    ever_seen_dev = is_full_refit or bool(state["cfg"].get("ever_trained_on_dev", False))
    if ever_seen_dev and args.split in ("s2_cal", "s2_confirm"):
        raise ValueError(f"Checkpoint lineage saw s2-dev; refusing in-sample {args.split!r} evaluation.")

    model = Stage2V3Model(planner_dropout=0.0, acoustic_dropout=0.0).to(dev).eval()
    model.load_state_dict(state["ema"], strict=True)
    vocoder, v4_sha = load_frozen_v4(dev)
    trained_v4_sha = state["cfg"].get("v4_checkpoint_sha256")
    if trained_v4_sha is not None and trained_v4_sha != v4_sha:
        raise ValueError(f"Frozen v4 vocoder SHA mismatch vs checkpoint training: loaded={v4_sha!r} vs trained={trained_v4_sha!r}")

    corpus = Stage2V3Corpus(full_train=is_full_refit, device=str(dev))
    all_rows = [json.loads(line) for line in (SEAL / "training-records.jsonl").read_bytes().splitlines()]
    rows_by_id = {r["id"]: r for r in all_rows}

    target_items = {
        "s2_cal": corpus.cal_items,
        "s2_confirm": corpus.confirm_items,
        "continuity": corpus.continuity_items,
    }[args.split]

    diag = evaluate_split(
        model, vocoder, corpus, target_items, rows_by_id, device=dev,
        phrase_temp=args.phrase_temp, plan_temp=args.plan_temp,
    )
    report = dict(
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=ckpt_sha,
        planner_checkpoint_sha256=state["cfg"].get("planner_checkpoint_sha256"),
        v4_checkpoint_sha256=v4_sha,
        step=int(state["step"]),
        mode=state["cfg"].get("mode"),
        full_train=is_full_refit,
        phrase_temp=float(args.phrase_temp),
        plan_temp=float(args.plan_temp),
        diagnostics_split=args.split,
        qualification_passed=bool(diag["qualification_passed"]),
        diagnostics=diag,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
