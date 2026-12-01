"""Stage 2 End-to-End Multi-Speaker 44.1 kHz Base Training (`RuneVoxV8Base`: Adapter + Trunk + H1024Full513Slim).

Clean-base v8.1 training recipe (zero changes to shipped `base.runevox` / `.rvvoice` schema or MACs):
- Clean-SNR speaker filtering (`--min-spk-snr 36.0`) so noisy/hissy recordings never poison the base noise floor.
- Full-utterance causal trunk forward (`<= 512` frames, preserving the full 69-frame / 800 ms receptive field!)
  with training-only full-utterance `128`-mel auxiliary supervision (`aux_mel_head`, dropped at export).
- Two-stage acoustic training:
  1. Stage 2a (`--freeze-head-steps`): freezes the studio-clean warm-started `H1024Full513Slim` head
     (`gn - gh ~ -3.1`) while `adapter + trunk + speaker_cond` converge cleanly with full-utterance `aux_mel` +
     MR-STFT, preventing early random-trunk uncertainty from corrupting the head's harmonic/noise separation.
  2. Stage 2b: unfreezes `head` at `0.33x` LR with 44.1 kHz MPD+MRD+HF-MRD GAN active immediately, plus explicit
     voiced-frame HNR (`log_gn - log_gh` ceiling in `0-6 kHz`) and quiet-frame `log_gn` suppression so background
     hiss stays dead quiet while preserving crisp formant & fricative detail.
- Gentle `s_ac` training jitter (`--sac-noise 0.015`, down from `0.05`) and optional meta-enrollment simulation.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
from pathlib import Path
import queue
import random
import threading
import time

import numpy as np
import soundfile as sf
import torch
from torch import nn
import torch.nn.functional as F

from research.runevox_v7.data import F0_KNOT_SCALE_ST, RMS_KNOT_SCALE
from research.runevox_v7.features import (
    apply_voicing_morphology_np,
    build_acoustic_knot_spans,
    extract_phone_side_features_v7,
    phone_classes_np,
    render_shared_knots_np,
)
from research.stage2_v3.features import (
    F0_REF_HZ,
    build_frame_expansion_indices,
    interpolate_voicing_logits_to_frames,
    is_separator_phone,
    is_stress_phone,
)
from research.stage2_v5.model import ModelEMA
from research.stage2_v5.train import make_smooth_f0_jitter
from research.vocos_v4.features import MEL_FLOOR, periodic_hann
from research.vocos_v4.losses import (
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
    sample_pair_aug,
)

from .losses44k import (
    CRITIC_WEIGHTS_44K,
    AntiWrappingPhaseLoss44k,
    Discriminators44k,
    HighBandEnvelopeLoss44k,
    MultiResSpectralLoss44k,
    QuietRegionLoss44k,
    YINAlignedHarmonicCurvatureLoss44k,
    aux_mel_sharpness_loss_44k,
    log_rms_envelope_loss_44k,
    slaney_mel_basis_44k,
)
from .model_v8 import RuneVoxV8Base, S_AC_DIM, S_PLAN_DIM, TRUNK_DIM, VoiceControls
from .source44k import (
    HOP_LENGTH_44K,
    SAMPLE_RATE_44K,
    collate_source_states_44k,
    prefix_source_state_44k,
)
from .train_planner_v8 import MultiSpeakerCorpusV8


def _read_crop_44k(args: tuple[str, int, int]) -> np.ndarray:
    path, start_f, total_f = args
    wav, _ = sf.read(path, start=start_f * HOP_LENGTH_44K, frames=total_f * HOP_LENGTH_44K, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    need = total_f * HOP_LENGTH_44K
    if len(wav) < need:
        wav = np.pad(wav, (0, need - len(wav)))
    return wav


def build_acoustic_batch(
    corpus: MultiSpeakerCorpusV8,
    indices: list[int],
    crop_frames: int,
    ctx_frames: int,
    device: torch.device,
    rng: np.random.Generator,
    io_pool: concurrent.futures.ThreadPoolExecutor,
) -> dict:
    """Cropped acoustic batch builder (used by QAT & `.rvvoice` enrollment)."""
    b_blob = corpus.blob
    p_off = b_blob["phone_offsets"]
    f_off = b_blob["frame_offsets"]
    total_f = crop_frames + ctx_frames
    B = len(indices)

    ph_list, du_list, lefts, read_reqs = [], [], [], []
    start_frames = b_blob.get("start_frames")
    for idx in indices:
        p0, p1 = int(p_off[idx]), int(p_off[idx + 1])
        ph = b_blob["phones_flat"][p0:p1].astype(np.int64)
        du = b_blob["durations_flat"][p0:p1].astype(np.int64)
        T = int(b_blob["frames"][idx])
        sf0 = int(start_frames[idx]) if start_frames is not None else 0
        left = int(rng.integers(0, max(1, T - total_f + 1))) if T > total_f else 0
        ph_list.append(ph)
        du_list.append(du)
        lefts.append(left)
        read_reqs.append((b_blob["wav_paths"][idx], sf0 + left, total_f))

    wavs = list(io_pool.map(_read_crop_44k, read_reqs))
    P_max = max(len(x) for x in ph_list)

    phones = np.zeros((B, P_max), dtype=np.int64)
    pclass = np.zeros((B, P_max), dtype=np.int64)
    side_22 = np.zeros((B, P_max, 22), dtype=np.float32)
    phone_mask = np.zeros((B, P_max), dtype=np.bool_)
    spk_ids = np.zeros((B,), dtype=np.int64)

    p_idx_crop = np.zeros((B, total_f), dtype=np.int64)
    timing_crop = np.zeros((B, total_f, 5), dtype=np.float32)
    f0_st_crop = np.zeros((B, total_f), dtype=np.float32)
    voiced_crop = np.zeros((B, total_f), dtype=np.float32)
    rms_crop = np.zeros((B, total_f), dtype=np.float32)
    states = []
    seeds = []

    for b, idx in enumerate(indices):
        ph, du, left = ph_list[b], du_list[b], lefts[b]
        P, T = len(ph), int(b_blob["frames"][idx])
        phones[b, :P] = ph
        pclass[b, :P] = phone_classes_np(ph)
        side_22[b, :P] = extract_phone_side_features_v7(ph)
        phone_mask[b, :P] = True
        spk_ids[b] = corpus.spk_to_id.get(b_blob["speakers"][idx], 0)

        p_idx_full, tim_full = build_frame_expansion_indices(du)
        f0, f1 = int(f_off[idx]), int(f_off[idx + 1])
        f0_full = b_blob["f0_st_flat"][f0:f1].astype(np.float32)
        v_full = b_blob["voiced_flat"][f0:f1].astype(np.float32)
        r_full = b_blob["log_rms_flat"][f0:f1].astype(np.float32)

        right = min(T, left + total_f)
        span = right - left
        p_idx_crop[b, :span] = p_idx_full[left:right]
        timing_crop[b, :span] = tim_full[left:right]
        f0_st_crop[b, :span] = f0_full[left:right]
        voiced_crop[b, :span] = v_full[left:right]
        rms_crop[b, :span] = r_full[left:right]
        if span < total_f:
            p_idx_crop[b, span:] = p_idx_full[right - 1]
            timing_crop[b, span:] = tim_full[right - 1]
            f0_st_crop[b, span:] = f0_full[right - 1]
            rms_crop[b, span:] = r_full[right - 1]

        f0_hz_full = float(F0_REF_HZ) * np.power(2.0, f0_full / 12.0)
        states.append(prefix_source_state_44k(f0_hz_full, v_full, left, device))
        seeds.append(int(rng.integers(1, 2**31 - 1)))

    return dict(
        spk_ids=torch.from_numpy(spk_ids).to(device),
        phones=torch.from_numpy(phones).to(device),
        pclass=torch.from_numpy(pclass).to(device),
        side_feats_22=torch.from_numpy(side_22).to(device),
        phone_mask=torch.from_numpy(phone_mask).to(device),
        p_idx_crop=torch.from_numpy(p_idx_crop).to(device),
        timing_crop=torch.from_numpy(timing_crop).to(device),
        f0_st_crop=torch.from_numpy(f0_st_crop).to(device),
        voiced_crop=torch.from_numpy(voiced_crop).to(device),
        rms_crop=torch.from_numpy(rms_crop).to(device),
        gt_wav=torch.from_numpy(np.stack(wavs, axis=0)).unsqueeze(1).to(device),
        src_state=collate_source_states_44k(states),
        seeds=seeds,
    )


def build_full_utterance_acoustic_batch(
    corpus: MultiSpeakerCorpusV8,
    indices: list[int],
    crop_frames: int,
    ctx_frames: int,
    max_utt_frames: int,
    device: torch.device,
    rng: np.random.Generator,
    io_pool: concurrent.futures.ThreadPoolExecutor,
    onset_prob: float = 0.15,
) -> dict:
    """Full-utterance acoustic batch so the causal trunk always sees its true 69-frame (800 ms) RF + `aux_mel`."""
    b_blob = corpus.blob
    p_off = b_blob["phone_offsets"]
    f_off = b_blob["frame_offsets"]
    total_f = crop_frames + ctx_frames
    B = len(indices)

    onset_batch = bool(onset_prob > 0.0 and rng.random() < onset_prob)
    score_ctx = 0 if onset_batch else ctx_frames

    ph_list, du_list, utt_lens, crop_lefts, read_reqs = [], [], [], [], []
    start_frames = b_blob.get("start_frames")
    for idx in indices:
        p0, p1 = int(p_off[idx]), int(p_off[idx + 1])
        ph = b_blob["phones_flat"][p0:p1].astype(np.int64)
        du = b_blob["durations_flat"][p0:p1].astype(np.int64)
        T = min(int(b_blob["frames"][idx]), max_utt_frames)
        sf0 = int(start_frames[idx]) if start_frames is not None else 0
        left = 0 if (onset_batch or T <= total_f) else int(rng.integers(0, max(1, T - total_f + 1)))
        ph_list.append(ph)
        du_list.append(du)
        utt_lens.append(T)
        crop_lefts.append(left)
        read_reqs.append((b_blob["wav_paths"][idx], sf0, T))

    wavs_full = list(io_pool.map(_read_crop_44k, read_reqs))
    P_max = max(len(x) for x in ph_list)
    T_max = max(max(utt_lens), total_f)

    phones = np.zeros((B, P_max), dtype=np.int64)
    pclass = np.zeros((B, P_max), dtype=np.int64)
    side_22 = np.zeros((B, P_max, 22), dtype=np.float32)
    phone_mask = np.zeros((B, P_max), dtype=np.bool_)
    phone_lens = np.zeros((B,), dtype=np.int64)
    is_stress = np.zeros((B, P_max), dtype=np.bool_)
    is_sep = np.zeros((B, P_max), dtype=np.bool_)
    spk_ids = np.zeros((B,), dtype=np.int64)
    spk_names = []

    p_idx_full_b = np.zeros((B, T_max), dtype=np.int64)
    timing_full_b = np.zeros((B, T_max, 5), dtype=np.float32)
    f0_st_full_b = np.zeros((B, T_max), dtype=np.float32)
    voiced_full_b = np.zeros((B, T_max), dtype=np.float32)
    rms_full_b = np.zeros((B, T_max), dtype=np.float32)
    frame_mask = np.zeros((B, T_max), dtype=np.bool_)
    pad2048 = (2048 - HOP_LENGTH_44K) // 2
    wav_full_b = np.zeros((B, T_max * HOP_LENGTH_44K + 2 * pad2048), dtype=np.float32)

    f0_st_crop = np.zeros((B, total_f), dtype=np.float32)
    voiced_crop = np.zeros((B, total_f), dtype=np.float32)
    rms_crop = np.zeros((B, total_f), dtype=np.float32)
    gt_wav_crop = np.zeros((B, total_f * HOP_LENGTH_44K), dtype=np.float32)
    states = []
    seeds = []

    for b, idx in enumerate(indices):
        ph, du, T, left = ph_list[b], du_list[b], utt_lens[b], crop_lefts[b]
        P = len(ph)
        phones[b, :P] = ph
        pclass[b, :P] = phone_classes_np(ph)
        side_22[b, :P] = extract_phone_side_features_v7(ph)
        phone_mask[b, :P] = True
        phone_lens[b] = P
        is_stress[b, :P] = is_stress_phone(ph)
        is_sep[b, :P] = is_separator_phone(ph)
        spk_name = b_blob["speakers"][idx]
        spk_names.append(spk_name)
        spk_ids[b] = corpus.spk_to_id.get(spk_name, 0)

        p_idx_u, tim_u = build_frame_expansion_indices(du)
        f0, f1 = int(f_off[idx]), int(f_off[idx + 1])
        f0_u = b_blob["f0_st_flat"][f0:f1].astype(np.float32)[:T]
        v_u = b_blob["voiced_flat"][f0:f1].astype(np.float32)[:T]
        r_u = b_blob["log_rms_flat"][f0:f1].astype(np.float32)[:T]

        p_idx_full_b[b, :T] = p_idx_u[:T]
        timing_full_b[b, :T] = tim_u[:T]
        f0_st_full_b[b, :T] = f0_u
        voiced_full_b[b, :T] = v_u
        rms_full_b[b, :T] = r_u
        frame_mask[b, :T] = True
        wav_u = wavs_full[b][: T * HOP_LENGTH_44K]
        if len(wav_u) > pad2048:
            wav_u_pad = np.pad(wav_u, (pad2048, pad2048), mode="reflect")
        else:
            wav_u_pad = np.pad(wav_u, (pad2048, pad2048), mode="edge")
        wav_full_b[b, : len(wav_u_pad)] = wav_u_pad

        right = min(T, left + total_f)
        span = right - left
        f0_st_crop[b, :span] = f0_u[left:right]
        voiced_crop[b, :span] = v_u[left:right]
        rms_crop[b, :span] = r_u[left:right]
        gt_wav_crop[b, : span * HOP_LENGTH_44K] = wavs_full[b][left * HOP_LENGTH_44K : right * HOP_LENGTH_44K]
        if span < total_f:
            f0_st_crop[b, span:] = f0_u[right - 1]
            rms_crop[b, span:] = r_u[right - 1]

        f0_hz_u = float(F0_REF_HZ) * np.power(2.0, f0_u / 12.0)
        states.append(prefix_source_state_44k(f0_hz_u, v_u, left, device))
        seeds.append(int(rng.integers(1, 2**31 - 1)))

    return dict(
        spk_ids=torch.from_numpy(spk_ids).to(device),
        spk_names=spk_names,
        phones=torch.from_numpy(phones).to(device),
        pclass=torch.from_numpy(pclass).to(device),
        side_feats_22=torch.from_numpy(side_22).to(device),
        phone_mask=torch.from_numpy(phone_mask).to(device),
        phone_lens=torch.from_numpy(phone_lens).to(device),
        is_stress=torch.from_numpy(is_stress).to(device),
        is_sep=torch.from_numpy(is_sep).to(device),
        phones_np=ph_list,
        durs_np=du_list,
        p_idx_full=torch.from_numpy(p_idx_full_b).to(device),
        timing_full=torch.from_numpy(timing_full_b).to(device),
        f0_st_full=torch.from_numpy(f0_st_full_b).to(device),
        voiced_full=torch.from_numpy(voiced_full_b).to(device),
        rms_full=torch.from_numpy(rms_full_b).to(device),
        frame_mask=torch.from_numpy(frame_mask).to(device),
        utt_lens=utt_lens,
        crop_lefts=crop_lefts,
        score_ctx=score_ctx,
        wav_full=torch.from_numpy(wav_full_b).to(device),
        f0_st_crop=torch.from_numpy(f0_st_crop).to(device),
        voiced_crop=torch.from_numpy(voiced_crop).to(device),
        rms_crop=torch.from_numpy(rms_crop).to(device),
        gt_wav=torch.from_numpy(gt_wav_crop).unsqueeze(1).to(device),
        src_state=collate_source_states_44k(states),
        seeds=seeds,
    )


@torch.no_grad()
def batch_predicted_prosody_exposure_v8(
    model: RuneVoxV8Base,
    corpus: MultiSpeakerCorpusV8,
    batch: dict,
    vc: VoiceControls,
    h_phone_det: torch.Tensor,
    exp_indices: np.ndarray,
    v_tr: torch.Tensor,
    f0_tr: torch.Tensor,
    rms_tr: torch.Tensor,
    flow_steps: int = 4,
    prosody_temp: float = 0.70,
    spk_stats: dict | None = None,
) -> None:
    """Port of v7 `batch_predicted_prosody_exposure`: replace trunk prosody on `exp_indices` with frozen-planner samples."""
    if len(exp_indices) == 0:
        return
    stats_map = corpus.spk_stats if spk_stats is None else spk_stats
    dev = h_phone_det.device
    M = len(exp_indices)
    idx_t = torch.from_numpy(exp_indices.astype(np.int64)).to(dev)
    vc_sub = VoiceControls(**{k: getattr(vc, k)[idx_t] for k in vc.__dataclass_fields__})
    h_sub = h_phone_det[idx_t]

    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        db = model.planner.forward_duration_and_baseline(
            h_sub,
            batch["phone_mask"][idx_t],
            batch["phone_lens"][idx_t],
            batch["is_stress"][idx_t],
            batch["is_sep"][idx_t],
            batch["side_feats_22"][idx_t],
            vc_sub,
        )
    base_sub = db["base_mean"].float()

    ac_idx_list, ac_span_list, a_fidx_list, a_u_list, T_tot_list = [], [], [], [], []
    for b in exp_indices:
        ph = batch["phones_np"][int(b)]
        du = batch["durs_np"][int(b)]
        ac_i, st, en = build_acoustic_knot_spans(ph, du)
        ac_sd = np.maximum(np.round(en - st).astype(np.int64), 1)
        af, at = build_frame_expansion_indices(ac_sd)
        ac_idx_list.append(ac_i)
        ac_span_list.append(ac_sd)
        a_fidx_list.append(af)
        a_u_list.append(at[:, 0].astype(np.float32))
        T_tot_list.append(int(du.sum()))

    N_max = max(len(x) for x in ac_idx_list)
    T_max_s = max(T_tot_list)
    ac_idx = np.zeros((M, N_max), dtype=np.int64)
    ac_mask = np.zeros((M, N_max), dtype=np.bool_)
    ac_lens = np.zeros((M,), dtype=np.int64)
    kn_mask = np.zeros((M, N_max + 1), dtype=np.bool_)
    ld_np = np.zeros((M, N_max + 1), dtype=np.float32)
    a_fidx = np.zeros((M, T_max_s), dtype=np.int64)
    a_u = np.zeros((M, T_max_s), dtype=np.float32)
    inv_log64 = 1.0 / math.log(64.0)

    for j in range(M):
        N = len(ac_idx_list[j])
        Tt = T_tot_list[j]
        ac_idx[j, :N] = ac_idx_list[j]
        ac_mask[j, :N] = True
        ac_lens[j] = N
        kn_mask[j, : N + 1] = True
        ld_np[j, :N] = np.log(np.maximum(ac_span_list[j].astype(np.float32), 1.0)) * inv_log64
        a_fidx[j, :Tt] = a_fidx_list[j][:Tt]
        a_u[j, :Tt] = a_u_list[j][:Tt]

    ac_idx_t = torch.from_numpy(ac_idx).to(dev)
    ac_mask_t = torch.from_numpy(ac_mask).to(dev)
    ac_lens_t = torch.from_numpy(ac_lens).to(dev)
    kn_mask_t = torch.from_numpy(kn_mask).to(dev)
    ld_t = torch.from_numpy(ld_np).to(dev)

    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        h_ac_seq = model.planner.gather_acoustic_context(h_sub, ac_idx_t, ac_mask_t, ac_lens_t)
        v_knots = model.planner.forward_voicing(h_ac_seq, ld_t, ac_mask_t, vc_sub)
    v_logits = interpolate_voicing_logits_to_frames(
        v_knots, torch.from_numpy(a_fidx).to(dev), torch.from_numpy(a_u).to(dev), phone_mask=ac_mask_t
    ).cpu().numpy()

    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        y_hat = model.planner.sample_flow(
            h_ac_seq, ld_t, base_sub, kn_mask_t, vc_sub, steps=flow_steps, temperature=prosody_temp
        )
    y_np = y_hat.float().cpu().numpy()
    base_np = base_sub.cpu().numpy()

    for j, b in enumerate(exp_indices):
        bi = int(b)
        ph = batch["phones_np"][bi]
        du = batch["durs_np"][bi]
        N = len(ac_idx_list[j])
        Tt = T_tot_list[j]
        T_use = min(int(batch["utt_lens"][bi]), Tt)
        calib = stats_map[batch["spk_names"][bi]]
        mu_mean = float(calib["mu_mean"])
        mu_u = mu_mean + float(base_np[j, 0]) * float(calib["mu_std"])
        rmed_u = float(calib["rmed_mean"]) + float(base_np[j, 1]) * float(calib["rmed_std"])
        f0_lo = float(calib.get("f0_p005_st", mu_mean - 10.0))
        f0_hi = float(calib.get("f0_p995_st", mu_mean + 10.0))

        v_bool = apply_voicing_morphology_np(v_logits[j, :Tt] > 0.0, min_voiced_run=2, max_uv_gap=2)
        kf0 = np.empty((2 * N + 1,), dtype=np.float32)
        krms = np.empty((2 * N + 1,), dtype=np.float32)
        kf0[0 : 2 * N : 2] = y_np[j, :N, 0] * F0_KNOT_SCALE_ST + mu_u
        kf0[1 : 2 * N : 2] = y_np[j, :N, 1] * F0_KNOT_SCALE_ST + mu_u
        kf0[2 * N] = y_np[j, N, 0] * F0_KNOT_SCALE_ST + mu_u
        krms[0 : 2 * N : 2] = y_np[j, :N, 2] * RMS_KNOT_SCALE + rmed_u
        krms[1 : 2 * N : 2] = y_np[j, :N, 3] * RMS_KNOT_SCALE + rmed_u
        krms[2 * N] = y_np[j, N, 2] * RMS_KNOT_SCALE + rmed_u

        f0_f = np.clip(render_shared_knots_np(kf0, ph, du, smooth=True), f0_lo - 2.0, f0_hi + 2.0)
        rms_f = np.clip(render_shared_knots_np(krms, ph, du, smooth=True), -10.0, 0.0)
        v_tr[bi, :T_use] = torch.from_numpy(v_bool[:T_use].astype(np.float32)).to(dev, non_blocking=True)
        f0_tr[bi, :T_use] = torch.from_numpy(f0_f[:T_use]).to(dev, non_blocking=True)
        rms_tr[bi, :T_use] = torch.from_numpy(rms_f[:T_use]).to(dev, non_blocking=True)


def forward_acoustic_crop(model: RuneVoxV8Base, batch: dict, vc) -> torch.Tensor:
    with torch.no_grad():
        h_phone = model.planner.encode_linguistic(
            batch["phones"], batch["pclass"], batch["side_feats_22"], batch["phone_mask"]
        )
    h_ac = model.adapter(h_phone, batch["phones"], batch["side_feats_22"], batch["phone_mask"], vc)
    B, T = batch["p_idx_crop"].shape
    h_exp = torch.gather(h_ac, 1, batch["p_idx_crop"].unsqueeze(-1).expand(B, T, model.adapter.out_dim))
    pros, f0_hz = model.shared_physical_prosody_features(batch["voiced_crop"], batch["f0_st_crop"], batch["rms_crop"])
    frame_in = torch.cat([h_exp, pros.to(h_exp.dtype), batch["timing_crop"].to(h_exp.dtype)], dim=-1).transpose(1, 2).contiguous()
    frame_in = model.shift_frame_input_lookahead(frame_in)
    z, _ = model.trunk(frame_in, vc, states=None)
    return model.head.forward_conditioned(z, f0_hz, batch["voiced_crop"], batch["seeds"], vc, src_state=batch["src_state"])


def forward_full_utterance_and_head_crop(
    model: RuneVoxV8Base,
    batch: dict,
    vc,
    total_f: int,
    return_gains: bool = True,
    head_crops: int | None = None,
    h_phone_det: torch.Tensor | None = None,
    v_tr_full: torch.Tensor | None = None,
    f0_tr_full: torch.Tensor | None = None,
    rms_tr_full: torch.Tensor | None = None,
):
    """Run adapter + trunk over the full utterance (`B`), then crop `z` on `[:head_crops]` for the waveform head."""
    if h_phone_det is None:
        with torch.no_grad():
            h_phone_det = model.planner.encode_linguistic(
                batch["phones"], batch["pclass"], batch["side_feats_22"], batch["phone_mask"]
            )
    h_ac = model.adapter(h_phone_det, batch["phones"], batch["side_feats_22"], batch["phone_mask"], vc)
    B, T_max = batch["p_idx_full"].shape
    h_exp = torch.gather(h_ac, 1, batch["p_idx_full"].unsqueeze(-1).expand(B, T_max, model.adapter.out_dim))
    v_in = batch["voiced_full"] if v_tr_full is None else v_tr_full
    f0_in = batch["f0_st_full"] if f0_tr_full is None else f0_tr_full
    r_in = batch["rms_full"] if rms_tr_full is None else rms_tr_full
    pros_full, _ = model.shared_physical_prosody_features(v_in, f0_in, r_in)
    frame_in = torch.cat([h_exp, pros_full.to(h_exp.dtype), batch["timing_full"].to(h_exp.dtype)], dim=-1).transpose(1, 2).contiguous()
    if model.input_lookahead > 0:
        L = model.input_lookahead
        shifted = frame_in.clone()
        for b, tb in enumerate(batch["utt_lens"]):
            if tb > L:
                shifted[b, :, : tb - L] = frame_in[b, :, L:tb]
                shifted[b, :, tb - L : tb] = frame_in[b, :, tb - 1 : tb]
        frame_in = shifted
    frame_in = frame_in * batch["frame_mask"][:, None, :].to(frame_in.dtype)
    z_full, _ = model.trunk(frame_in, vc, states=None)

    nh = B if (head_crops is None or head_crops >= B) else int(head_crops)
    z_crops = [z_full[b, :, left : left + total_f] for b, left in enumerate(batch["crop_lefts"][:nh])]
    z_crop = torch.stack(z_crops, dim=0)
    _, f0_hz_crop = model.shared_physical_prosody_features(
        batch["voiced_crop"][:nh], batch["f0_st_crop"][:nh], batch["rms_crop"][:nh]
    )
    vc_h = vc
    if nh < B:
        from .model_v8 import VoiceControls
        vc_h = VoiceControls(**{k: getattr(vc, k)[:nh] for k in vc.__dataclass_fields__})
    src_st = batch["src_state"]
    if nh < B:
        from research.runevox_v6.source import SourceState
        from .source44k import SourceState44k
        hs = src_st.harm_src
        src_st = SourceState44k(
            harm_src=SourceState(
                phase_f64=hs.phase_f64[:nh],
                prev_f0_hz=hs.prev_f0_hz[:nh],
                prev_voiced=hs.prev_voiced[:nh],
                sample_index=hs.sample_index,
                started=hs.started[:nh] if isinstance(hs.started, torch.Tensor) else hs.started,
            ),
            noise_sample_index=src_st.noise_sample_index,
        )
    head_out = model.head.forward_conditioned(
        z_crop, f0_hz_crop, batch["voiced_crop"][:nh], batch["seeds"][:nh], vc_h,
        src_state=src_st, return_gains=return_gains,
    )
    if return_gains:
        wav_pred, g_h, g_n = head_out
        return wav_pred, z_full, g_h, g_n
    return head_out, z_full, None, None


def compute_voiced_hnr_and_quiet_gain_loss(
    g_h: torch.Tensor,
    g_n: torch.Tensor,
    voiced_crop: torch.Tensor,
    gt_wav_crop: torch.Tensor,
    ctx_frames: int,
    crop_frames: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Explicit anti-hiss supervision on `H1024Full513Slim` post-2D harmonic & noise gains.

    - On active voiced subframes in `0-6 kHz` (bins `1..140`), penalizes `log_gn - log_gh > -2.3`
      (`-20 dB` max noise-to-harmonic ratio inside vowels, matching studio-clean `bakeoff_6097`)
      plus a `4-6 kHz` voiced hiss ceiling (`log_gn > -6.8`).
    - On quiet subframes (`gt_rms < -48 dB`), pushes `log_gn` below `-9.5` (`<-82 dB` floor).
    """
    with torch.autocast(g_h.device.type, enabled=False):
        s0 = 2 * ctx_frames
        s1 = None if crop_frames is None else s0 + 2 * crop_frames
        f_end = None if crop_frames is None else ctx_frames + crop_frames
        log_gh = g_h[:, :257, s0:s1].float().clamp_min(1e-7).log()  # [B, 257, 2*crop]
        log_gn = g_n[:, :, s0:s1].float().clamp_min(1e-7).log()     # [B, 513, 2*crop]
        v2 = (voiced_crop[:, ctx_frames:f_end].repeat_interleave(2, dim=1) > 0.5).float()  # [B, 2*crop]

        # Exact causal 1024/256 STFT window energy matching CausalHannSTFT1024Hop256.analysis_full (pad left 768)
        gt_full = gt_wav_crop[:, 0].float()
        if gt_full.shape[-1] >= (ctx_frames * HOP_LENGTH_44K + 256):
            causal_win = F.pad(gt_full, (768, 0)).unfold(-1, 1024, 256)[:, s0:s1, :]  # [B, 2*crop, 1024]
            sub_rms = torch.sqrt(causal_win.square().mean(dim=-1) + 1e-12)
            S = min(sub_rms.shape[-1], log_gn.shape[-1])
            sub_rms = sub_rms[:, :S]
            log_gh = log_gh[:, :, :S]
            log_gn = log_gn[:, :, :S]
            v2 = v2[:, :S]
        else:
            return g_h.sum() * 0.0, g_h.sum() * 0.0

        # Active voiced speech (exclude very quiet frames where F0 voicing may linger)
        active_v = v2 * (sub_rms > 1.5e-2).float()  # [B, S]
        # 1-6 kHz (bins 12..140): enforce noise <= -20 dB below harmonic (`log_gn - log_gh <= -2.3`)
        excess_hnr = F.relu((log_gn[:, 12:140, :] - log_gh[:, 12:140, :]) - (-2.3))
        # 4-8 kHz (bins 93..186): prevent broadband hiss shelf riding over voiced vowels
        excess_vf = F.relu(log_gn[:, 93:186, :] - (-6.8))
        v_denom = active_v.sum().clamp_min(1.0)
        l_hnr = (
            (excess_hnr.mean(dim=1) * active_v).sum() / v_denom
            + 0.5 * (excess_vf.mean(dim=1) * active_v).sum() / v_denom
        )

        # Quiet frames (`< -48 dB` = `3.98e-3`): push noise gain below `-9.5` (`-82.5 dB`!)
        quiet_m = (sub_rms < 3.98e-3).float()
        if float(quiet_m.sum().item()) >= 1.0:
            l_qgn = (F.relu(log_gn - (-9.5)).mean(dim=1) * quiet_m).sum() / quiet_m.sum().clamp_min(1.0)
        else:
            l_qgn = g_h.sum() * 0.0
        return l_hnr, l_qgn


def compute_speaker_snrs(corpus: MultiSpeakerCorpusV8, max_clips_per_spk: int = 20) -> dict[str, float]:
    """Estimate median speech-to-silence SNR (p90 - p05 frame RMS dB) per training speaker."""
    by_spk: dict[str, list[int]] = collections.defaultdict(list)
    for idx, (s, role, sp) in enumerate(
        zip(corpus.blob["speakers"], corpus.blob["roles"], corpus.blob["splits"], strict=True)
    ):
        if role != "unseen_eval" and sp == "train":
            by_spk[s].append(idx)
    out: dict[str, float] = {}
    start_frames = corpus.blob.get("start_frames")
    frames_arr = corpus.blob["frames"]
    for spk, idxs in sorted(by_spk.items()):
        step = max(1, len(idxs) // max_clips_per_spk)
        picks = idxs[::step][:max_clips_per_spk]
        vals = []
        for i in picks:
            sf0 = int(start_frames[i]) if start_frames is not None else 0
            n_f = int(frames_arr[i])
            w, _ = sf.read(
                corpus.blob["wav_paths"][i],
                start=sf0 * HOP_LENGTH_44K,
                frames=n_f * HOP_LENGTH_44K,
                dtype="float32",
            )
            if w.ndim > 1:
                w = w.mean(axis=1)
            if len(w) < 22_050:
                continue
            fr = np.stack([w[j : j + 1024] for j in range(0, len(w) - 1024 + 1, 512)])
            fdb = 20.0 * np.log10(np.sqrt(np.mean(fr**2, axis=-1) + 1e-12))
            vals.append(float(np.percentile(fdb, 90) - np.percentile(fdb, 5)))
        out[spk] = round(float(np.median(vals)), 1) if vals else 0.0
    return out


def filter_corpus_clean_speakers(corpus: MultiSpeakerCorpusV8, min_snr_db: float) -> dict[str, float]:
    """Filter acoustic training pools to clean speakers (`SNR >= min_snr_db`), preserving `spk_to_id` intact."""
    snrs = compute_speaker_snrs(corpus)
    if min_snr_db <= 0.0:
        return snrs
    keep_core = [sid for sid in corpus.core_sids if snrs.get(corpus.id_to_spk[sid], 0.0) >= min_snr_db]
    keep_donor = [sid for sid in corpus.donor_sids if snrs.get(corpus.id_to_spk[sid], 0.0) >= min_snr_db]
    assert keep_core, f"No core speakers passed min_snr_db={min_snr_db}"
    corpus.core_sids = keep_core
    corpus.core_probs = np.array(
        [math.sqrt(max(corpus.spk_stats[corpus.id_to_spk[s]]["hours"], 0.1)) for s in keep_core], dtype=np.float64
    )
    corpus.core_probs /= corpus.core_probs.sum()
    if keep_donor:
        corpus.donor_sids = keep_donor
        corpus.donor_probs = np.array(
            [math.sqrt(max(corpus.spk_stats[corpus.id_to_spk[s]]["hours"], 0.1)) for s in keep_donor], dtype=np.float64
        )
        corpus.donor_probs /= corpus.donor_probs.sum()
    else:
        corpus.donor_sids = []
        corpus.donor_probs = np.array([], dtype=np.float64)
    dropped = [s for s, v in sorted(snrs.items()) if v < min_snr_db]
    print(
        f"[base-v8] SNR filter >= {min_snr_db:.1f} dB: kept {len(keep_core)} core + {len(keep_donor)} donor speakers "
        f"(dropped {len(dropped)}: {', '.join(dropped[:10])}{'...' if len(dropped) > 10 else ''})",
        flush=True,
    )
    return snrs


def prune_short_utterances(corpus: MultiSpeakerCorpusV8, min_frames: int) -> None:
    """Drop utterances shorter than `min_frames` and remove any speakers whose pool becomes empty."""
    frames = corpus.blob["frames"]
    for pool_d in (corpus.core_spk_indices, corpus.donor_spk_indices):
        for sid in list(pool_d.keys()):
            pool_d[sid] = [i for i in pool_d[sid] if int(frames[i]) >= min_frames]
    corpus.core_sids = [sid for sid in corpus.core_sids if corpus.core_spk_indices.get(sid)]
    assert corpus.core_sids, f"No core speakers have utterances >= {min_frames} frames"
    corpus.core_probs = np.array(
        [math.sqrt(max(corpus.spk_stats[corpus.id_to_spk[s]]["hours"], 0.1)) for s in corpus.core_sids], dtype=np.float64
    )
    corpus.core_probs /= corpus.core_probs.sum()
    corpus.donor_sids = [sid for sid in corpus.donor_sids if corpus.donor_spk_indices.get(sid)]
    if corpus.donor_sids:
        corpus.donor_probs = np.array(
            [math.sqrt(max(corpus.spk_stats[corpus.id_to_spk[s]]["hours"], 0.1)) for s in corpus.donor_sids], dtype=np.float64
        )
        corpus.donor_probs /= corpus.donor_probs.sum()
    else:
        corpus.donor_probs = np.array([], dtype=np.float64)


@torch.inference_mode()
def evaluate_multispeaker_44k(
    model: RuneVoxV8Base,
    corpus: MultiSpeakerCorpusV8,
    device: torch.device,
    save_wav_dir: Path | None = None,
    allowed_speakers: set[str] | None = None,
) -> dict:
    model.eval()
    mr_loss = MultiResSpectralLoss44k().to(device)
    hf_env = HighBandEnvelopeLoss44k().to(device)
    quiet_l = QuietRegionLoss44k().to(device)
    curv_l = YINAlignedHarmonicCurvatureLoss44k().to(device)
    win2048 = periodic_hann(2048, dtype=torch.float32).to(device)
    basis128 = slaney_mel_basis_44k(2048, 128).to(device)
    pad2048 = (2048 - HOP_LENGTH_44K) // 2

    if save_wav_dir is not None:
        save_wav_dir.mkdir(parents=True, exist_ok=True)

    # Stratify seen val utterances across BOTH core (`hifi_*`) and donor speakers, sampling evenly
    # across each speaker's sorted length distribution (not shortest-first!).
    by_spk = collections.defaultdict(list)
    for idx in corpus.val_seen_indices:
        s_name = corpus.blob["speakers"][idx]
        if allowed_speakers is not None and s_name not in allowed_speakers:
            continue
        by_spk[s_name].append(idx)
    core_idxs, donor_idxs = [], []
    for spk in sorted(by_spk.keys()):
        items = by_spk[spk]
        if spk.startswith("hifi_"):
            if len(items) <= 2:
                core_idxs.extend(items)
            else:
                core_idxs.extend([items[len(items) // 3], items[(2 * len(items)) // 3]])
        else:
            donor_idxs.append(items[len(items) // 2])
    eval_idxs = core_idxs[:24] + donor_idxs[: max(0, 48 - min(len(core_idxs), 24))]

    mel_l1s, core_mels, donor_mels, mrs, henvs, quiets, curvs = [], [], [], [], [], [], []
    gn_gh_list, v_gn4_11_list, q_gn_list = [], [], []
    b_blob = corpus.blob
    p_off, f_off = b_blob["phone_offsets"], b_blob["frame_offsets"]
    saved_spks = set()

    start_frames = b_blob.get("start_frames")
    for k, idx in enumerate(eval_idxs):
        T = int(b_blob["frames"][idx])
        sf0 = int(start_frames[idx]) if start_frames is not None else 0
        gt, sr = sf.read(b_blob["wav_paths"][idx], start=sf0 * HOP_LENGTH_44K, frames=T * HOP_LENGTH_44K, dtype="float32")
        if gt.ndim > 1:
            gt = gt.mean(axis=1)
        p0, p1 = int(p_off[idx]), int(p_off[idx + 1])
        f0, f1 = int(f_off[idx]), int(f_off[idx + 1])
        ph = b_blob["phones_flat"][p0:p1].astype(np.int64)
        du = b_blob["durations_flat"][p0:p1].astype(np.int64)
        p_idx, tim = build_frame_expansion_indices(du)

        s_name = b_blob["speakers"][idx]
        sid = torch.tensor([corpus.spk_to_id[s_name]], device=device, dtype=torch.long)
        vc, _, _ = model.speaker_controls(sid, noise_std=0.0)

        ph_t = torch.from_numpy(ph)[None].to(device)
        pc_t = torch.from_numpy(phone_classes_np(ph))[None].to(device)
        s22_t = torch.from_numpy(extract_phone_side_features_v7(ph))[None].to(device)
        pm_t = torch.ones((1, len(ph)), dtype=torch.bool, device=device)
        h_phone = model.planner.encode_linguistic(ph_t, pc_t, s22_t, pm_t)
        h_ac = model.adapter(h_phone, ph_t, s22_t, pm_t, vc)
        h_exp = torch.gather(h_ac, 1, torch.from_numpy(p_idx[:T])[None, :, None].to(device).expand(1, T, model.adapter.out_dim))

        f0_t = torch.from_numpy(b_blob["f0_st_flat"][f0:f1].astype(np.float32))[None].to(device)
        v_t = torch.from_numpy(b_blob["voiced_flat"][f0:f1].astype(np.float32))[None].to(device)
        r_t = torch.from_numpy(b_blob["log_rms_flat"][f0:f1].astype(np.float32))[None].to(device)
        pros, f0_hz = model.shared_physical_prosody_features(v_t, f0_t, r_t)
        tim_t = torch.from_numpy(tim[:T])[None].to(device)
        frame_in = torch.cat([h_exp, pros.to(h_exp.dtype), tim_t.to(h_exp.dtype)], dim=-1).transpose(1, 2).contiguous()
        frame_in = model.shift_frame_input_lookahead(frame_in)
        z, _ = model.trunk(frame_in, vc, states=None)
        pred_b, g_h, g_n = model.head.forward_conditioned(z, f0_hz, v_t, [200 + k], vc, return_gains=True)
        pred = pred_b[0, 0].float()
        gt_t = torch.from_numpy(gt[: pred.numel()]).to(device)
        pred = pred[: gt_t.numel()]

        # Track voiced HNR and quiet noise floor
        v2 = v_t[0].repeat_interleave(2) > 0.5
        r2 = r_t[0].repeat_interleave(2)
        q2 = r2 < -5.5
        lgh = g_h[0, :257].float().clamp_min(1e-7).log()
        lgn = g_n[0].float().clamp_min(1e-7).log()
        if v2.any():
            gn_gh_list.append(float((lgn[12:46, v2] - lgh[12:46, v2]).mean().item()))
            v_gn4_11_list.append(float(lgn[93:256, v2].mean().item()))
        if q2.any():
            q_gn_list.append(float(lgn[:, q2].mean().item()))

        lm, _ = mr_loss(pred[None, None], gt_t[None, None])
        mrs.append(float(lm.item()))
        henvs.append(float(hf_env(pred[None, None], gt_t[None, None]).item()))
        quiets.append(float(quiet_l(pred[None, None], gt_t[None, None]).item()))
        curvs.append(float(curv_l(pred[None, None], gt_t[None, None], f0_hz, v_t).item()))

        sp_g = torch.stft(F.pad(gt_t[None, None], (pad2048, pad2048), mode="reflect")[0, 0], 2048, HOP_LENGTH_44K, 2048, win2048, center=False, return_complex=True)
        sp_p = torch.stft(F.pad(pred[None, None], (pad2048, pad2048), mode="reflect")[0, 0], 2048, HOP_LENGTH_44K, 2048, win2048, center=False, return_complex=True)
        mg = torch.matmul(basis128, sp_g.abs()).clamp_min(MEL_FLOOR).log()
        mp = torch.matmul(basis128, sp_p.abs()).clamp_min(MEL_FLOOR).log()
        m_val = float((mp - mg).abs().mean().item())
        mel_l1s.append(m_val)
        if s_name.startswith("hifi_"):
            core_mels.append(m_val)
        else:
            donor_mels.append(m_val)

        if save_wav_dir is not None and s_name.startswith("hifi_") and s_name not in saved_spks and len(saved_spks) < 8:
            saved_spks.add(s_name)
            sf.write(str(save_wav_dir / f"{s_name}_gt.wav"), gt_t.cpu().numpy(), SAMPLE_RATE_44K, subtype="PCM_16")
            sf.write(str(save_wav_dir / f"{s_name}_pred.wav"), pred.clamp(-0.99, 0.99).cpu().numpy(), SAMPLE_RATE_44K, subtype="PCM_16")

    return dict(
        mel128_l1=round(float(np.mean(mel_l1s)), 4),
        core_mel128_l1=round(float(np.mean(core_mels)), 4) if core_mels else 0.0,
        donor_mel128_l1=round(float(np.mean(donor_mels)), 4) if donor_mels else 0.0,
        mr_mel=round(float(np.mean(mrs)), 4),
        hf_env=round(float(np.mean(henvs)), 4),
        quiet_6_22=round(float(np.mean(quiets)), 4),
        curv=round(float(np.mean(curvs)), 4) if curvs else 0.0,
        voiced_gn_minus_gh=round(float(np.mean(gn_gh_list)), 3) if gn_gh_list else 0.0,
        voiced_gn_4_11k=round(float(np.mean(v_gn4_11_list)), 3) if v_gn4_11_list else 0.0,
        quiet_gn=round(float(np.mean(q_gn_list)), 3) if q_gn_list else 0.0,
    )


def _pin_and_to_device(batch: dict, device: torch.device) -> dict:
    """Transfer a CPU-prepared batch dict to `device` asynchronously via pinned memory."""
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        elif k == "src_state":
            hs = v.harm_src
            from research.runevox_v6.source import SourceState
            from .source44k import SourceState44k
            out[k] = SourceState44k(
                harm_src=SourceState(
                    phase_f64=hs.phase_f64.to(device, non_blocking=True),
                    prev_f0_hz=hs.prev_f0_hz.to(device, non_blocking=True),
                    prev_voiced=hs.prev_voiced.to(device, non_blocking=True),
                    sample_index=hs.sample_index,
                    started=hs.started.to(device, non_blocking=True) if isinstance(hs.started, torch.Tensor) else hs.started,
                ),
                noise_sample_index=v.noise_sample_index,
            )
        else:
            out[k] = v
    return out


class AsyncBatchPrefetcher:
    """Overlaps disk WAV reads + NumPy feature prep + pinned CPU tensor creation with GPU compute."""

    def __init__(
        self,
        corpus: MultiSpeakerCorpusV8,
        batch_size: int,
        crop_frames: int,
        ctx_frames: int,
        max_utt_frames: int,
        seed: int,
        core_ratio: float = 0.70,
        queue_size: int = 4,
        io_workers: int = 8,
    ):
        self._q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._err: BaseException | None = None
        self._thread = threading.Thread(
            target=self._worker,
            args=(corpus, batch_size, crop_frames, ctx_frames, max_utt_frames, seed, core_ratio, io_workers),
            daemon=True,
        )
        self._thread.start()

    def _worker(self, corpus, batch_size, crop_frames, ctx_frames, max_utt_frames, seed, core_ratio, io_workers):
        rng = np.random.default_rng(seed)
        cpu = torch.device("cpu")
        pin = torch.cuda.is_available()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=io_workers) as pool:
                while not self._stop.is_set():
                    idxs = corpus.sample_train_indices(batch_size, rng, core_ratio=core_ratio)
                    b = build_full_utterance_acoustic_batch(
                        corpus, idxs, crop_frames, ctx_frames, max_utt_frames, cpu, rng, pool
                    )
                    if pin:
                        for k, v in b.items():
                            if isinstance(v, torch.Tensor):
                                b[k] = v.pin_memory()
                    while not self._stop.is_set():
                        try:
                            self._q.put(b, timeout=0.2)
                            break
                        except queue.Full:
                            continue
        except BaseException as exc:
            self._err = exc

    def next_batch(self, device: torch.device) -> dict:
        while True:
            if self._err is not None:
                raise self._err
            try:
                b = self._q.get(timeout=0.5)
                return _pin_and_to_device(b, device)
            except queue.Empty:
                continue

    def close(self) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=2.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=Path("/scratch/runevox/datasets/multispeaker_44k/corpus_v8_v2.pt"))
    ap.add_argument("--planner-ckpt", type=Path, default=Path("/scratch/runevox/runevox_v8/planner_v8_v2/planner_best.pt"))
    ap.add_argument("--head-warmstart", type=Path, default=Path("/scratch/runevox/runevox_v8/bakeoff_6097/h1024_full513_slim/best.pt"))
    ap.add_argument("--resume", type=Path, default=None, help="Resume model/EMA weights from a previous base_v8 checkpoint.")
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/runevox/runevox_v8/base_v8_v3"))
    ap.add_argument("--steps", type=int, default=70_000)
    ap.add_argument("--freeze-head-steps", type=int, default=10_000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--head-crops", type=int, default=16, help="Waveform head crops per batch (trunk+aux_mel runs on full batch_size).")
    ap.add_argument("--gan-crops", type=int, default=8, help="Discriminator crops per step (matches v7 wave_crops=8 for 3x faster GAN!).")
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--compile", action="store_true", help="Compile discriminators with torch.compile for faster Blackwell/Ada training.")
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--ctx-frames", type=int, default=16)
    ap.add_argument("--max-utt-frames", type=int, default=512)
    ap.add_argument("--min-spk-snr", type=float, default=38.0)
    ap.add_argument("--sac-noise", type=float, default=0.015)
    ap.add_argument("--core-ratio", type=float, default=0.55)
    ap.add_argument("--curv-weight", type=float, default=3.5)
    ap.add_argument("--env-weight", type=float, default=2.0)
    ap.add_argument("--phase-weight", type=float, default=0.0)
    ap.add_argument("--pred-exposure-prob", type=float, default=0.30)
    ap.add_argument("--f0-jitter-st", type=float, default=0.10)
    ap.add_argument("--hnr-weight", type=float, default=0.0)
    ap.add_argument("--qgn-weight", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.resume is not None and not args.resume.exists():
        raise FileNotFoundError(f"--resume checkpoint not found: {args.resume}")

    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    total_f = args.ctx_frames + args.crop_frames
    corpus = MultiSpeakerCorpusV8(args.corpus)
    filter_corpus_clean_speakers(corpus, args.min_spk_snr)
    prune_short_utterances(corpus, total_f)
    clean_spks = {corpus.id_to_spk[s] for s in (*corpus.core_sids, *corpus.donor_sids)}

    model = RuneVoxV8Base(num_train_speakers=corpus.num_train_speakers, planner_dropout=0.0, acoustic_dropout=0.03).to(dev)

    # Load frozen Stage 1 planner + s_plan!
    p_ck = torch.load(args.planner_ckpt, map_location="cpu", weights_only=False)
    if p_ck["spk_to_id"] != corpus.spk_to_id:
        raise ValueError("Stage 1 planner spk_to_id does not match corpus spk_to_id")
    model.planner.load_state_dict(p_ck["planner"], strict=True)
    model.spk_plan_emb.load_state_dict(p_ck["spk_plan_emb"], strict=True)
    model.cond.plan_proj.load_state_dict(p_ck["plan_proj"], strict=True)

    # Warm-start studio-clean H1024Full513Slim head weights from 6097 bakeoff (unless resuming!)
    resumed_disc_sd = None
    resumed_aux_sd = None
    resumed_step = 0
    if args.resume is not None:
        r_ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        if r_ck["spk_to_id"] != corpus.spk_to_id:
            raise ValueError("Resume checkpoint spk_to_id does not match corpus spk_to_id")
        model.load_state_dict(r_ck["model"], strict=True)
        resumed_disc_sd = r_ck.get("disc")
        resumed_aux_sd = r_ck.get("aux_mel_head")
        resumed_step = int(r_ck.get("step", 0))
        print(f"[base-v8] resumed model weights from {args.resume} (prior step={resumed_step})", flush=True)
    elif args.head_warmstart.exists():
        h_ck = torch.load(args.head_warmstart, map_location="cpu", weights_only=False)
        h_sd = {k[len("head.") :]: v for k, v in h_ck["ema"].items() if k.startswith("head.")}
        model.head.load_state_dict(h_sd, strict=True)
        print(f"[base-v8] warm-started H1024Full513Slim head ({len(h_sd)} tensors) from {args.head_warmstart}", flush=True)

    for mod in (model.planner, model.spk_plan_emb, model.cond.plan_proj):
        for p in mod.parameters():
            p.requires_grad_(False)
    model.planner.eval()

    # Training-only auxiliary 128-mel head on full-utterance trunk output (stripped at export: 0 inference MACs!)
    aux_mel_head = nn.Conv1d(TRUNK_DIM, 128, 1).to(dev)
    if resumed_aux_sd is not None:
        aux_mel_head.load_state_dict(resumed_aux_sd, strict=True)
    win2048 = periodic_hann(2048, dtype=torch.float32).to(dev)
    basis128 = slaney_mel_basis_44k(2048, 128).to(dev)

    print(f"[base-v8] size report: {model.size_report()}", flush=True)

    trunk_params = (
        list(model.adapter.parameters())
        + list(model.trunk.parameters())
        + list(model.spk_ac_emb.parameters())
        + list(model.cond.ad_proj.parameters())
        + list(model.cond.tr_proj.parameters())
        + list(model.cond.hd_proj.parameters())
        + list(aux_mel_head.parameters())
    )
    head_params = list(model.head.parameters())
    all_ac_params = trunk_params + head_params

    ema = ModelEMA(model, decay=0.999)
    if args.resume is not None and args.resume.exists():
        ema.ema.load_state_dict(r_ck["ema"], strict=True)
    disc_raw = Discriminators44k().to(dev)
    if resumed_disc_sd is not None:
        disc_raw.load_state_dict(resumed_disc_sd, strict=True)
    disc = torch.compile(disc_raw) if (args.compile and dev.type == "cuda") else disc_raw
    mr_loss = MultiResSpectralLoss44k().to(dev)
    hf_env = HighBandEnvelopeLoss44k().to(dev)
    phase_l = AntiWrappingPhaseLoss44k(1024, 256, max_hz=10_000.0).to(dev)
    quiet_l = QuietRegionLoss44k(1024, 512).to(dev)
    curv_l = YINAlignedHarmonicCurvatureLoss44k().to(dev)

    use_fused = dev.type == "cuda"
    opt_g = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": 3e-4 * args.lr_scale},
            {"params": head_params, "lr": 1e-4 * args.lr_scale},
        ],
        betas=(0.8, 0.99),
        weight_decay=1e-4,
        fused=use_fused,
    )
    opt_d = torch.optim.AdamW(disc_raw.parameters(), lr=2e-4 * args.lr_scale, betas=(0.8, 0.99), weight_decay=1e-4, fused=use_fused)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=2e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(1, args.steps - args.freeze_head_steps), eta_min=2e-5)

    # Start frozen-head phase cleanly
    head_frozen = args.freeze_head_steps > 0
    if head_frozen:
        for p in head_params:
            p.requires_grad_(False)
        print(f"[base-v8] Stage 2a: freezing studio-clean H1024Full513Slim head for {args.freeze_head_steps} steps!", flush=True)

    meta_start = max(args.freeze_head_steps + 2000, int(0.80 * args.steps))
    t0 = time.time()
    best_mel = 1e9
    log_rows = []
    step_offset = resumed_step
    if args.resume is not None and (args.out_dir / "eval_log.json").exists():
        try:
            log_rows = json.loads((args.out_dir / "eval_log.json").read_text())
            if log_rows:
                step_offset = max(step_offset, max(int(r.get("step", 0)) for r in log_rows))
        except Exception:
            log_rows = []
    best_ckpt_path = args.out_dir / "base_v8_best.pt"
    run_has_gan = args.freeze_head_steps < args.steps
    if args.resume is not None and best_ckpt_path.exists():
        try:
            bck = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            # Only inherit best_mel from a prior GAN checkpoint when this run trains GAN (never let a freeze-only
            # checkpoint block saving the best GAN model in split-phase training!)
            prior_is_gan = bck.get("disc") is not None
            if (prior_is_gan or not run_has_gan) and isinstance(bck.get("metrics"), dict) and "mel128_l1" in bck["metrics"]:
                best_mel = float(bck["metrics"]["mel128_l1"])
                print(f"[base-v8] preserved existing best_mel={best_mel:.4f} from {best_ckpt_path}", flush=True)
            del bck
        except Exception:
            pass
    gan_trained = resumed_disc_sd is not None

    prefetcher = AsyncBatchPrefetcher(
        corpus, args.batch_size, args.crop_frames, args.ctx_frames, args.max_utt_frames,
        seed=args.seed + 101, core_ratio=args.core_ratio, queue_size=4, io_workers=8,
    )
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as meta_pool:
            for step in range(1, args.steps + 1):
                if head_frozen and step > args.freeze_head_steps:
                    head_frozen = False
                    for p in head_params:
                        p.requires_grad_(True)
                    print(f"[base-v8] Stage 2b @ step {step}: unfreezing head (0.33x LR) with 44.1 kHz GAN active!", flush=True)

                model.train()
                model.planner.eval()
                if head_frozen:
                    model.head.eval()
                aux_mel_head.train()
                disc_raw.train()

                use_gan = (not head_frozen) and (step > args.freeze_head_steps)
                gan_ramp = min(1.0, (step - args.freeze_head_steps) / 1500.0) if use_gan else 0.0
                is_meta = (step >= meta_start) and (step % 6 == 0)

                if is_meta:
                    sup_idx, qry_idx = corpus.sample_same_speaker_pair(rng, n_sup=4, n_qry=4)
                    sup_b = build_full_utterance_acoustic_batch(corpus, sup_idx, args.crop_frames, args.ctx_frames, args.max_utt_frames, dev, rng, meta_pool)
                    qry_b = build_full_utterance_acoustic_batch(corpus, qry_idx, args.crop_frames, args.ctx_frames, args.max_utt_frames, dev, rng, meta_pool)
                    s_code = torch.zeros((1, S_AC_DIM), device=dev, requires_grad=True)
                    zero_pl = torch.zeros((1, S_PLAN_DIM), device=dev)
                    s_off_s = int(sup_b.get("score_ctx", args.ctx_frames))
                    s0_s = s_off_s * HOP_LENGTH_44K
                    s1_s = (s_off_s + args.crop_frames) * HOP_LENGTH_44K
                    for _ in range(3):
                        vc_sup = model.cond(zero_pl.expand(len(sup_idx), -1), s_code.expand(len(sup_idx), -1))
                        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                            pr_s, _, _, _ = forward_full_utterance_and_head_crop(model, sup_b, vc_sup, total_f, return_gains=False)
                        lm_s, ll_s = mr_loss(pr_s[:, :, s0_s:s1_s], sup_b["gt_wav"][:, :, s0_s:s1_s])
                        l_s = 45.0 * lm_s + 2.0 * ll_s + 0.01 * s_code.square().mean()
                        g_c = torch.autograd.grad(l_s, s_code, create_graph=False)[0]
                        s_code = (s_code - 0.10 * g_c).detach().requires_grad_(True)
                    batch = qry_b
                    s_ac = s_code.detach()
                    vc = model.cond(zero_pl.expand(len(qry_idx), -1), s_ac.expand(len(qry_idx), -1))
                else:
                    batch = prefetcher.next_batch(dev)
                    vc, _, s_ac = model.speaker_controls(batch["spk_ids"], noise_std=args.sac_noise)

                # v7-style trunk prosody exposure (smooth F0 jitter + 30% frozen-planner predicted v/f0/rms);
                # oscillator ALWAYS keeps exact GT f0_crop / voiced_crop for 0-lag paired PCM alignment!
                with torch.no_grad():
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        h_phone_det = model.planner.encode_linguistic(
                            batch["phones"], batch["pclass"], batch["side_feats_22"], batch["phone_mask"]
                        )
                    v_tr = batch["voiced_full"].clone()
                    f0_tr = batch["f0_st_full"].clone()
                    rms_tr = batch["rms_full"].clone()
                    B_cur, T_cur = v_tr.shape
                    if not is_meta and args.f0_jitter_st > 0.0:
                        jit = make_smooth_f0_jitter(B_cur, T_cur, float(args.f0_jitter_st), dev)
                        apply_j = torch.from_numpy(rng.random(B_cur) < 0.50).to(dev)
                        f0_tr = (f0_tr + jit * apply_j[:, None].float()).clamp(-2.0, 42.0) * v_tr
                    p_exp = (
                        float(args.pred_exposure_prob) * min(1.0, (step - args.freeze_head_steps) / 1500.0)
                        if (not is_meta and not head_frozen and args.pred_exposure_prob > 0.0)
                        else 0.0
                    )
                    if p_exp > 0.0:
                        exp_indices = np.flatnonzero(rng.random(B_cur) < p_exp)
                        if len(exp_indices) > 0:
                            batch_predicted_prosody_exposure_v8(
                                model, corpus, batch, vc, h_phone_det, exp_indices, v_tr, f0_tr, rms_tr,
                                flow_steps=4, prosody_temp=0.70,
                            )

                nh = None if is_meta else min(args.head_crops, batch["gt_wav"].shape[0])
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    pred_full, z_full, g_h, g_n = forward_full_utterance_and_head_crop(
                        model, batch, vc, total_f, return_gains=True, head_crops=nh,
                        h_phone_det=h_phone_det, v_tr_full=v_tr, f0_tr_full=f0_tr, rms_tr_full=rms_tr,
                    )
                    aux_mel_pred = aux_mel_head(z_full).float()
                nh_eff = pred_full.shape[0]
                s_off = int(batch.get("score_ctx", args.ctx_frames))
                s0_samp = s_off * HOP_LENGTH_44K
                s1_samp = (s_off + args.crop_frames) * HOP_LENGTH_44K
                pred_crop = pred_full[:, :, s0_samp:s1_samp]
                gt_crop = batch["gt_wav"][:nh_eff, :, s0_samp:s1_samp]

                with torch.no_grad():
                    # batch["wav_full"] is already reflect-padded per utterance in build_full_utterance_acoustic_batch
                    sp_u = torch.stft(batch["wav_full"].float(), 2048, HOP_LENGTH_44K, 2048, win2048, center=False, return_complex=True)
                    gt_mel_u = torch.matmul(basis128, sp_u.abs()).clamp_min(MEL_FLOOR).log()
                    Tm = min(gt_mel_u.shape[-1], aux_mel_pred.shape[-1])
                l_aux = aux_mel_sharpness_loss_44k(
                    aux_mel_pred[:, :, :Tm], gt_mel_u[:, :, :Tm], batch["frame_mask"][:, :Tm],
                    voiced_frame=(batch["voiced_full"][:, :Tm] > 0.5),
                )

                ng = min(args.gan_crops, nh_eff)
                d_loss_val = 0.0
                if use_gan and not is_meta:
                    for p in disc_raw.parameters():
                        p.requires_grad_(True)
                    opt_d.zero_grad(set_to_none=True)
                    aug_d = sample_pair_aug(ng, rng, dev)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        r_outs, f_outs, _, _ = disc(gt_crop[:ng] * aug_d, pred_crop[:ng].detach() * aug_d)
                        d_loss = discriminator_hinge_loss(r_outs, f_outs, critic_weights=CRITIC_WEIGHTS_44K)
                    d_loss.backward()
                    torch.nn.utils.clip_grad_norm_(disc_raw.parameters(), 2.0)
                    opt_d.step()
                    d_loss_val = float(d_loss.item())
                    gan_trained = True

                opt_g.zero_grad(set_to_none=True)
                l_mel, l_lin = mr_loss(pred_crop, gt_crop)
                l_hf = hf_env(pred_crop, gt_crop)
                l_ph = phase_l(pred_crop, gt_crop) if args.phase_weight > 0.0 else pred_crop.sum() * 0.0
                l_qt = quiet_l(pred_crop, gt_crop)
                _, f0_hz_gt_crop = model.shared_physical_prosody_features(
                    batch["voiced_crop"][:nh_eff, s_off : s_off + args.crop_frames],
                    batch["f0_st_crop"][:nh_eff, s_off : s_off + args.crop_frames],
                    batch["rms_crop"][:nh_eff, s_off : s_off + args.crop_frames],
                )
                l_curv = curv_l(
                    pred_crop, gt_crop, f0_hz_gt_crop, batch["voiced_crop"][:nh_eff, s_off : s_off + args.crop_frames]
                )
                l_env = log_rms_envelope_loss_44k(pred_crop, gt_crop, win_len=512, hop_len=128)
                l_hnr, l_qgn = compute_voiced_hnr_and_quiet_gain_loss(
                    g_h, g_n, batch["voiced_crop"][:nh_eff], batch["gt_wav"][:nh_eff], s_off, crop_frames=args.crop_frames
                )
                l_prior = 0.01 * s_ac.square().mean()
                aux_w = 12.0 if head_frozen else 3.0
                mel_w = 45.0 if head_frozen else 40.0
                g_loss = (
                    mel_w * l_mel
                    + 2.0 * l_lin
                    + 2.5 * l_hf
                    + args.phase_weight * l_ph
                    + args.curv_weight * l_curv
                    + args.env_weight * l_env
                    + 2.5 * l_qt
                    + aux_w * l_aux
                    + args.hnr_weight * l_hnr
                    + args.qgn_weight * l_qgn
                    + l_prior
                )

                g_adv_val = 0.0
                if use_gan:
                    # Freeze disc params during G backward and evaluate real & fake under the SAME post-update weights!
                    for p in disc_raw.parameters():
                        p.requires_grad_(False)
                    aug_g = sample_pair_aug(ng, rng, dev)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                        with torch.no_grad():
                            _, r_feats_g = disc_raw.forward_single(gt_crop[:ng] * aug_g)
                        f_outs_g, f_feats_g = disc_raw.forward_single(pred_crop[:ng] * aug_g)
                        l_adv = generator_hinge_loss(f_outs_g, critic_weights=CRITIC_WEIGHTS_44K)
                        l_fm = feature_matching_loss(r_feats_g, f_feats_g, critic_weights=CRITIC_WEIGHTS_44K)
                    g_loss = g_loss + gan_ramp * (1.0 * l_adv + 2.5 * l_fm)
                    g_adv_val = float(l_adv.item())

                g_loss.backward()
                torch.nn.utils.clip_grad_norm_(all_ac_params, 2.0)
                opt_g.step()
                ema.update(model)
                sched_g.step()
                if use_gan and not is_meta:
                    sched_d.step()

                if step % 500 == 0 or step == 1:
                    st_tag = "2a-FRZ" if head_frozen else "2b-GAN"
                    print(
                        f"[base-v8 {st_tag}] step={step:5d}/{args.steps} ({step/max(time.time()-t0,1e-3):.1f} it/s) | "
                        f"mel={l_mel.item():.3f} aux={l_aux.item():.3f} curv={l_curv.item():.3f} env={l_env.item():.3f} "
                        f"hf={l_hf.item():.3f} qt={l_qt.item():.3f} qgn={l_qgn.item():.3f} d={d_loss_val:.2f} adv={g_adv_val:.2f}",
                        flush=True,
                    )

                if step % args.eval_every == 0 or step == args.steps:
                    cum_step = step_offset + step
                    wav_dir = (args.out_dir / f"wavs_step{cum_step}") if (step in (args.freeze_head_steps, args.steps) or step == args.eval_every * 2) else None
                    metrics = evaluate_multispeaker_44k(ema.ema, corpus, dev, save_wav_dir=wav_dir, allowed_speakers=clean_spks)
                    metrics["step"] = step_offset + step
                    metrics["elapsed_s"] = round(time.time() - t0, 1)
                    log_rows.append(metrics)
                    print(f"[base-v8 EVAL @ {step_offset + step}] {json.dumps(metrics)}", flush=True)
                    ckpt_payload = dict(
                        step=step_offset + step,
                        spk_to_id=corpus.spk_to_id,
                        trained_ac_speakers=sorted(clean_spks),
                        speaker_stats=corpus.spk_stats,
                        model=model.state_dict(),
                        ema=ema.ema.state_dict(),
                        disc=disc_raw.state_dict() if gan_trained else None,
                        aux_mel_head=aux_mel_head.state_dict(),
                        metrics=metrics,
                    )
                    torch.save(ckpt_payload, args.out_dir / "base_v8_last.pt")
                    gan_eligible = (step > args.freeze_head_steps) or (args.freeze_head_steps >= args.steps)
                    if gan_eligible and metrics["mel128_l1"] < best_mel:
                        best_mel = metrics["mel128_l1"]
                        torch.save(ckpt_payload, args.out_dir / "base_v8_best.pt")
                    (args.out_dir / "eval_log.json").write_text(json.dumps(log_rows, indent=2) + "\n")
    finally:
        prefetcher.close()

    print(f"[base-v8] FINISHED in {(time.time()-t0)/60:.1f} min | best_mel128_l1={best_mel:.4f}", flush=True)


if __name__ == "__main__":
    main()
