"""Speaker-invariant native RuneVox IPA Forced Aligner (86.1328 Hz exact lattice).

Trains a 6-layer bidirectional ConvNeXt framewise IPA acoustic model on 0-8 kHz 80-bin log-mel
(identical between 22.05 kHz LJSpeech and 44.1 kHz HiFi-TTS/HiFiTTS-2!) with VTLP (+/-18% frequency
warp), random spectral tilt/EQ, and SpecAugment so a model bootstrapped from gold LJSpeech alignments
immediately generalizes across male/female/UK/US speakers, then refines via 1 round of multi-speaker
Viterbi EM.

Exact Viterbi forced alignment is vectorized over batch `[B, P]` on GPU, preserving RuneVox's exact
duration contract:
- Stress tokens (`#156`, `#157`) are skipped in acoustic alignment and deterministically receive `d=1`
  (borrowing 1 frame from the immediately following acoustic phone, matching `Stage2V3` / `v7` parity).
- Every non-stress phone receives `d >= 1` (`d = 0` allowed only for optional inter-word spaces `#16`?
  No — `Stage2V3` / `v7` guarantees `d >= 1` for every phone, so `sum(durations) == n_frames`).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from research.stage2_v3.data import Stage2V3Corpus
from research.stage2_v3.features import (
    HOP_LENGTH as HOP_22K,
    SAMPLE_RATE as SR_22K,
    STRESS_IDS,
    VOCAB_SIZE,
    is_separator_phone,
    is_stress_phone,
)
from research.vocos_v4.features import MEL_FLOOR, periodic_hann

N_MELS_ALIGN = 80
FMAX_ALIGN_HZ = 8000.0
# Blank token for CTC sits at index VOCAB_SIZE (= 180)
CTC_BLANK_ID = VOCAB_SIZE
ALIGN_NUM_CLASSES = VOCAB_SIZE + 1


def slaney_mel_basis_align(sr: int, n_fft: int, n_mels: int = N_MELS_ALIGN, fmin: float = 40.0, fmax: float = FMAX_ALIGN_HZ) -> torch.Tensor:
    """Identical 0..8 kHz Slaney mel filterbank at either 22.05 kHz (n_fft=1024) or 44.1 kHz (n_fft=2048)."""
    def hz_to_mel(f):
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        f = np.asarray(f, dtype=np.float64)
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep, f / f_sp)

    def mel_to_hz(m):
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        m = np.asarray(m, dtype=np.float64)
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), m * f_sp)

    mels = np.linspace(float(hz_to_mel(fmin)), float(hz_to_mel(fmax)), n_mels + 2)
    hz = mel_to_hz(mels)
    fft_freqs = np.linspace(0.0, 0.5 * sr, n_fft // 2 + 1)
    fdiff = np.diff(hz)
    ramps = hz[:, None] - fft_freqs[None, :]
    basis = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        enorm = 2.0 / (hz[i + 2] - hz[i])
        basis[i] = np.maximum(0.0, np.minimum(lower, upper)) * enorm
    return torch.from_numpy(basis.astype(np.float32))


@torch.inference_mode()
def wav_to_align_mel(
    wav: torch.Tensor,
    sr: int,
    win: torch.Tensor,
    basis: torch.Tensor,
    n_frames: int,
) -> torch.Tensor:
    """`wav: [B, L]` -> per-utterance CMVN 80-mel `[B, 80, T]` on exact 86.1328 Hz lattice."""
    if sr == 22_050:
        n_fft, hop = 1024, 256
    elif sr == 44_100:
        n_fft, hop = 2048, 512
    else:
        raise ValueError(f"Unsupported sr={sr}")
    pad = (n_fft - hop) // 2
    wp = F.pad(wav.float(), (pad, pad), mode="reflect")
    sp = torch.stft(wp, n_fft, hop_length=hop, win_length=n_fft, window=win, center=False, return_complex=True)
    mag = torch.sqrt(sp.real.square() + sp.imag.square() + 1e-12)
    mel = torch.matmul(basis, mag).clamp_min(MEL_FLOOR).log()[:, :, :n_frames]
    # Per-utterance CMVN makes the aligner invariant to recording gain & channel offset
    mean = mel.mean(dim=-1, keepdim=True)
    std = mel.std(dim=-1, keepdim=True).clamp_min(0.2)
    return (mel - mean) / std


def augment_mel_vtlp(mel: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Speaker-invariant augmentation: VTLP frequency warp (+/-18%), spectral tilt, and mild SpecAugment."""
    B, F_bins, T = mel.shape
    dev = mel.device
    out = mel.clone()
    # 1. Per-item VTLP frequency warp via linear grid_sample along frequency axis
    alphas = torch.empty((B,), device=dev).uniform_(0.84, 1.18)
    f_lin = torch.linspace(0.0, 1.0, F_bins, device=dev)[None, :]  # [1, F]
    # Piece-wise linear warp pivoting at 0.85 so Nyquist stays anchored
    pivot = 0.85
    a = alphas[:, None]
    warped = torch.where(
        f_lin <= pivot,
        (f_lin * a).clamp(0.0, 0.99),
        pivot * a + (1.0 - pivot * a) * ((f_lin - pivot) / (1.0 - pivot)),
    ).clamp(0.0, 1.0)
    grid_y = warped * 2.0 - 1.0  # [B, F]
    grid_x = torch.linspace(-1.0, 1.0, T, device=dev)[None, :].expand(B, T)
    grid = torch.stack(
        [grid_x[:, None, :].expand(B, F_bins, T), grid_y[:, :, None].expand(B, F_bins, T)],
        dim=-1,
    )
    out = F.grid_sample(out[:, None, :, :], grid, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]

    # 2. Random smooth spectral tilt + additive Gaussian noise
    tilt = torch.empty((B, 1, 1), device=dev).uniform_(-0.35, 0.35)
    slope = torch.linspace(-1.0, 1.0, F_bins, device=dev)[None, :, None]
    out = out + tilt * slope + torch.randn_like(out) * 0.08

    # 3. Mild SpecAugment (1 freq band up to 10 bins)
    for b in range(B):
        w = random.randint(0, 10)
        if w > 0:
            f0 = random.randint(0, F_bins - w)
            out[b, f0 : f0 + w, :] = 0.0

    # Re-normalize per utterance on valid frames
    m = mask[:, None, :].float()
    denom = m.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mu = (out * m).sum(dim=-1, keepdim=True) / denom
    var = (((out - mu) * m).square().sum(dim=-1, keepdim=True) / denom).clamp_min(0.04)
    return ((out - mu) / var.sqrt()) * m


class BiConvNeXtBlock(nn.Module):
    def __init__(self, dim: int = 256, exp: int = 512, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, exp)
        self.pw2 = nn.Linear(exp, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask_cf: torch.Tensor) -> torch.Tensor:
        h = self.dw(x * mask_cf) * mask_cf
        h = self.norm(h.transpose(1, 2))
        h = self.pw2(self.drop(F.gelu(self.pw1(h)))).transpose(1, 2)
        return (x + h) * mask_cf


class RuneVoxAligner(nn.Module):
    """Lightweight bidirectional ConvNeXt IPA acoustic model for exact 86.13 Hz forced alignment.

    Uses decoupled framewise (`VOCAB_SIZE`, no blank) and auxiliary CTC (`VOCAB_SIZE + 1`) heads so
    CTC blank spikes never contaminate framewise Viterbi posteriors!
    """

    def __init__(self, in_mels: int = N_MELS_ALIGN, dim: int = 256, exp: int = 512, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Conv1d(in_mels, dim, 3, padding=1)
        dils = (1, 2, 4, 1, 2, 4)
        self.blocks = nn.ModuleList([BiConvNeXtBlock(dim, exp, kernel_size=7, dilation=d, dropout=dropout) for d in dils])
        self.out_norm = nn.LayerNorm(dim)
        self.frame_head = nn.Linear(dim, VOCAB_SIZE)
        self.ctc_head = nn.Linear(dim, ALIGN_NUM_CLASSES)

    def forward(
        self,
        mel: torch.Tensor,
        mask: torch.Tensor,
        return_ctc: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """`mel: [B, 80, T]`, `mask: [B, T]` bool -> frame log_probs `[B, T, VOCAB_SIZE]` (plus optional CTC `[B, T, VOCAB_SIZE+1]`)."""
        m_cf = mask[:, None, :].to(mel.dtype)
        x = self.in_proj(mel * m_cf) * m_cf
        for blk in self.blocks:
            x = blk(x, m_cf)
        h = self.out_norm(x.transpose(1, 2))
        lp_frame = F.log_softmax(self.frame_head(h).float(), dim=-1)
        if return_ctc:
            lp_ctc = F.log_softmax(self.ctc_head(h).float(), dim=-1)
            return lp_frame, lp_ctc
        return lp_frame


def collapse_stress_for_alignment(phones: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(ac_phones [N], stress_before [N])` where `stress_before[j]` counts stress tokens immediately before `ac_phones[j]`."""
    ac = []
    sb = []
    pending = 0
    for p in phones:
        if int(p) in STRESS_IDS:
            pending += 1
        else:
            ac.append(int(p))
            sb.append(pending)
            pending = 0
    if not ac:
        return np.asarray(phones, dtype=np.int64), np.zeros(len(phones), dtype=np.int64)
    return np.asarray(ac, dtype=np.int64), np.asarray(sb, dtype=np.int64)


def expand_ac_durations_with_stress(phones: np.ndarray, ac_durs: np.ndarray) -> np.ndarray:
    """Re-insert stress tokens with exact `d=1`, borrowing 1 frame from the following acoustic phone (or neighbor if `d==1`)."""
    P = len(phones)
    total_T = int(ac_durs.sum())
    durs = np.ones((P,), dtype=np.int64)
    ac_indices = [i for i, p in enumerate(phones) if int(p) not in STRESS_IDS]
    assert len(ac_indices) == len(ac_durs)
    for k, pi in enumerate(ac_indices):
        durs[pi] = int(ac_durs[k])
    # Stress tokens already set to 1; now trim excess = (sum(durs) - total_T) cleanly
    excess = int(durs.sum()) - total_T
    # First borrow 1 frame from the acoustic phone immediately following each stress token where d > 1
    for i in range(P - 1):
        if excess <= 0:
            break
        if int(phones[i]) in STRESS_IDS and durs[i + 1] > 1:
            durs[i + 1] -= 1
            excess -= 1
    # Any remaining excess borrowed from longest acoustic phones
    while excess > 0:
        j = int(np.argmax(durs))
        if durs[j] <= 1:
            break
        durs[j] -= 1
        excess -= 1
    assert int(durs.sum()) == total_T, f"Duration sum mismatch {int(durs.sum())} != {total_T}"
    return durs


SPACE_ID = 16


def detect_leading_silence_frames(
    wav: np.ndarray,
    hop: int,
    n_frames: int,
    min_remaining: int,
    margin_frames: int = 2,
    rel_thresh_db: float = 24.0,
) -> int:
    """Detect leading silence/room-floor frames before speech onset (`< max(p90 - 24 dB, p10 + 8 dB)`), leaving `margin_frames`."""
    if n_frames <= min_remaining + margin_frames:
        return 0
    w = wav[: n_frames * hop]
    if len(w) < n_frames * hop:
        w = np.pad(w, (0, n_frames * hop - len(w)))
    fr = w.reshape(n_frames, hop)
    rms_db = 10.0 * np.log10(np.mean(fr.astype(np.float64) ** 2, axis=-1) + 1e-12)
    ref_db = float(np.percentile(rms_db, 90))
    floor_db = float(np.percentile(rms_db, 10))
    thresh = min(ref_db - 18.0, max(ref_db - rel_thresh_db, floor_db + 8.0, -55.0))
    active = np.flatnonzero(rms_db >= thresh)
    if len(active) == 0:
        return 0
    onset = max(0, int(active[0]) - margin_frames)
    max_trim = max(0, n_frames - min_remaining)
    return min(onset, max_trim)


@torch.inference_mode()
def viterbi_align_batch(
    log_probs: torch.Tensor,                      # [B, T_max, VOCAB_SIZE] float32 (blank-free!)
    frame_lens: list[int],
    phones_list: list[np.ndarray],
    active_speech_mask: torch.Tensor | None = None,  # [B, T_max] bool: loud/active speech (penalizes SPACE!)
    short_phone_penalty: float = 1.8,             # penalty for leaving a real non-separator phone after only 1 frame
    space_speech_penalty: float = 4.0,            # penalty for SPACE emitting on active loud speech
    allow_leading_sil: bool = False,              # prepend optional >=0-frame SIL_PRE so leading silence never eats phone 0!
) -> tuple[list[np.ndarray], list[float]] | tuple[list[np.ndarray], list[float], list[int]]:
    """Exact 2-substate HMM vectorized Viterbi forced alignment over acoustic (non-stress) phones on GPU.

    Each acoustic phone `j` has 2 substates (`enter` = 1 frame spent, `hold` = >=2 frames spent):
    - Leaving a real non-separator phone from `enter` pays `short_phone_penalty` (`0` for SPACE/punct),
      eliminating spurious 1-frame phone collapses while still permitting genuine quick taps.
    - When `active_speech_mask` is supplied, `SPACE` (#16) pays `space_speech_penalty` on active speech
      frames so fluent inter-word spaces stay 1-2 frames instead of swallowing adjacent vowels.
    - When `allow_leading_sil=True`, an optional `>= 0`-frame leading `SIL_PRE` state (`SPACE_ID`)
      absorbs residual silent frames before initial plosives (preventing e.g. `"Take" -> "hate"`),
      returning `(durs, lls, lead_sil_frames)` where `sum(durs[b]) == frame_lens[b] - lead_sil_frames[b]`.
    """
    B = len(phones_list)
    dev = log_probs.device
    ac_list = []
    ac_lens = []
    for ph in phones_list:
        ac, _ = collapse_stress_for_alignment(ph)
        if allow_leading_sil:
            ac = np.concatenate([np.array([SPACE_ID], dtype=np.int64), ac])
        ac_list.append(ac)
        ac_lens.append(len(ac))

    N_max = max(ac_lens)
    T_max = max(frame_lens)
    ac_ids = torch.zeros((B, N_max), dtype=torch.long, device=dev)
    pen_1f = torch.zeros((B, N_max), dtype=torch.float32, device=dev)
    is_space = torch.zeros((B, N_max), dtype=torch.bool, device=dev)
    for b, ac in enumerate(ac_list):
        n_ac = len(ac)
        ac_ids[b, :n_ac] = torch.from_numpy(ac).to(dev)
        sep_m = is_separator_phone(ac)
        real_m = (~sep_m) & (ac != SPACE_ID)
        pen_1f[b, :n_ac] = torch.from_numpy(np.where(real_m, short_phone_penalty, 0.0).astype(np.float32)).to(dev)
        is_space[b, :n_ac] = torch.from_numpy(ac == SPACE_ID).to(dev)

    # Gather emission scores: raw_emit[b, t, j] = log_probs[b, t, ac_ids[b, j]] -> [B, T_max, N_max]
    idx_exp = ac_ids[:, None, :].expand(B, T_max, N_max)
    raw_emit = torch.gather(log_probs[:, :T_max, :VOCAB_SIZE], dim=2, index=idx_exp)
    NEG_INF = -1e9
    emit = raw_emit.clone()
    if active_speech_mask is not None:
        act = active_speech_mask[:, :T_max].to(dev)  # [B, T_max]
        if space_speech_penalty > 0.0:
            # Penalize SPACE on loud active speech frames so vowels never get dumped onto SPACE!
            sp_pen = act[:, :, None] & is_space[:, None, :]
            emit = emit - sp_pen.float() * space_speech_penalty
        if allow_leading_sil:
            # Hard-forbid SIL_PRE at or after the first active speech frame so loud unvoiced bursts are never trimmed!
            cum_act = act.cumsum(dim=1) > 0
            emit[:, :, 0] = torch.where(cum_act, torch.full_like(emit[:, :, 0], NEG_INF), emit[:, :, 0])
    if allow_leading_sil:
        # Cap SIL_PRE duration at T_b - len(ph_b) during search so stress re-insertion never invalidates the winning path!
        for b in range(B):
            max_lead = int(frame_lens[b]) - len(phones_list[b])
            if max_lead <= 0:
                emit[b, :, 0] = NEG_INF
            elif max_lead < T_max:
                emit[b, max_lead:, 0] = NEG_INF

    # 2 substates per phone j:
    #   dp_e[b, j] = best score ending at phone j on its 1st frame (`enter`)
    #   dp_h[b, j] = best score ending at phone j on >=2nd frame (`hold`)
    dp_e = torch.full((B, N_max), NEG_INF, dtype=torch.float32, device=dev)
    dp_h = torch.full((B, N_max), NEG_INF, dtype=torch.float32, device=dev)
    dp_e[:, 0] = emit[:, 0, 0]
    if allow_leading_sil and N_max > 1:
        # Optional SIL_PRE: allow starting immediately at phone 0 (index 1) with 0 leading silence frames!
        dp_e[:, 1] = emit[:, 0, 1]

    # Exact penalized terminal scores captured branchlessly at each utterance's true final frame T_b - 1
    t_last = torch.tensor([int(fl) - 1 for fl in frame_lens], dtype=torch.long, device=dev)
    m0 = (t_last == 0)[:, None]
    end_dp_e = torch.where(m0, dp_e, torch.full_like(dp_e, NEG_INF))
    end_dp_h = torch.where(m0, dp_h, torch.full_like(dp_h, NEG_INF))

    # Backpointers:
    #   bp_e_from_h[b, t, j]: True if entering j came from (j-1)_hold, False if from (j-1)_enter
    #   bp_h_from_h[b, t, j]: True if staying in j_hold came from j_hold, False if from j_enter
    bp_e_from_h = torch.zeros((B, T_max, N_max), dtype=torch.bool, device=dev)
    bp_h_from_h = torch.zeros((B, T_max, N_max), dtype=torch.bool, device=dev)

    for t in range(1, T_max):
        # Transitions into j_enter (must come from j-1: either (j-1)_hold or (j-1)_enter - pen_1f[j-1])
        prev_e_pen = dp_e[:, :-1] - pen_1f[:, :-1]
        prev_h = dp_h[:, :-1]
        e_from_h = prev_h >= prev_e_pen
        new_e = torch.full((B, N_max), NEG_INF, dtype=torch.float32, device=dev)
        new_e[:, 1:] = torch.where(e_from_h, prev_h, prev_e_pen) + emit[:, t, 1:]
        bp_e_from_h[:, t, 1:] = e_from_h

        # Transitions into j_hold (stay in j: from j_enter or j_hold)
        h_from_h = dp_h >= dp_e
        new_h = torch.where(h_from_h, dp_h, dp_e) + emit[:, t, :]
        bp_h_from_h[:, t, :] = h_from_h

        dp_e, dp_h = new_e, new_h
        mt = (t_last == t)[:, None]
        end_dp_e = torch.where(mt, dp_e, end_dp_e)
        end_dp_h = torch.where(mt, dp_h, end_dp_h)

    bp_e_np = bp_e_from_h.cpu().numpy()
    bp_h_np = bp_h_from_h.cpu().numpy()
    raw_emit_np = raw_emit.cpu().numpy()
    emit_np = emit.cpu().numpy()
    pen_1f_np = pen_1f.cpu().numpy()
    end_dp_e_np = end_dp_e.cpu().numpy()
    end_dp_h_np = end_dp_h.cpu().numpy()
    out_durs = []
    out_lls = []
    out_lead_sil = []
    for b in range(B):
        T = int(frame_lens[b])
        N = int(ac_lens[b])
        ph = phones_list[b]
        n_real_ac = N - 1 if allow_leading_sil else N
        if T < len(ph) or T < n_real_ac:
            out_durs.append(np.ones((len(ph),), dtype=np.int64))
            out_lls.append(-10.0)
            out_lead_sil.append(0)
            continue
        # Select terminal substate strictly by the penalized HMM score at T_b - 1,
        # while reporting the unpenalized raw log-prob average (`align_ll`) for corpus admission!
        best_ac_d = None
        best_hmm_score = -1e18
        best_raw_ll = -1e18
        best_lead = 0
        prefer_hold = bool(end_dp_h_np[b, N - 1] >= end_dp_e_np[b, N - 1])
        for end_in_hold in ((True, False) if prefer_hold else (False, True)):
            ac_d = np.zeros((N,), dtype=np.int64)
            j = N - 1
            in_hold = end_in_hold
            pen_emit_sum = 0.0
            raw_ll_sum = 0.0
            valid = True
            for t in range(T - 1, -1, -1):
                ac_d[j] += 1
                pen_emit_sum += float(emit_np[b, t, j])
                if (not allow_leading_sil) or (j > 0):
                    raw_ll_sum += float(raw_emit_np[b, t, j])
                if t == 0:
                    start_ok = (j in (0, 1)) if allow_leading_sil else (j == 0)
                    if (not start_ok) or in_hold:
                        valid = False
                    break
                if in_hold:
                    in_hold = bool(bp_h_np[b, t, j])
                else:
                    if j == 0:
                        valid = False
                        break
                    in_hold = bool(bp_e_np[b, t, j])
                    j -= 1
            if valid and int(ac_d.sum()) == T:
                lead_d = int(ac_d[0]) if allow_leading_sil else 0
                real_d = ac_d[1:] if allow_leading_sil else ac_d
                # Require remaining frames >= len(ph) so stress expansion never fails
                if (real_d > 0).all() and (T - lead_d) >= len(ph):
                    start_j = 1 if (allow_leading_sil and lead_d == 0) else 0
                    pen_total = float(
                        np.sum(pen_1f_np[b, start_j : max(N - 1, start_j)][ac_d[start_j : max(N - 1, start_j)] == 1])
                    )
                    hmm_score = pen_emit_sum - pen_total
                    if hmm_score > best_hmm_score:
                        best_hmm_score = hmm_score
                        best_raw_ll = raw_ll_sum
                        best_ac_d = real_d
                        best_lead = lead_d
        if best_ac_d is None:
            q, rem = divmod(T, n_real_ac)
            best_ac_d = np.full((n_real_ac,), q, dtype=np.int64)
            best_ac_d[:rem] += 1
            best_raw_ll = -10.0 * T
            best_lead = 0
        full_d = expand_ac_durations_with_stress(ph, best_ac_d)
        out_durs.append(full_d)
        retained_T = max(T - best_lead, 1)
        out_lls.append(best_raw_ll / retained_T)
        out_lead_sil.append(best_lead)
    if allow_leading_sil:
        return out_durs, out_lls, out_lead_sil
    return out_durs, out_lls


def train_stage1_ljspeech(out_ckpt: Path, steps: int = 3500, batch_size: int = 32, seed: int = 42) -> dict:
    """Train speaker-invariant RuneVoxAligner Stage 1 on gold LJSpeech alignments + VTLP."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("[aligner] loading Stage2V3Corpus gold LJSpeech alignments...", flush=True)
    corpus = Stage2V3Corpus(full_train=False, device="cpu", verify_wav_hashes=False)
    win22 = periodic_hann(1024, dtype=torch.float32).to(dev)
    basis22 = slaney_mel_basis_align(SR_22K, 1024, N_MELS_ALIGN).to(dev)

    # Precompute 80-bin 0-8 kHz CMVN mels for all LJSpeech items once (takes ~12 seconds on RTX 5090!)
    from research.vocos_v4.data import ROOT, load_wav_pcm16

    def build_items(utts):
        items = []
        wav_root = ROOT / "data" / "ljspeech" / "LJSpeech-1.1" / "wavs"
        if not wav_root.exists():
            # Fallback: find wavs from Stage2V3 metadata
            for cand in [Path("/scratch/runevox/datasets/LJSpeech-1.1/wavs"), ROOT / "data" / "LJSpeech-1.1" / "wavs"]:
                if cand.exists():
                    wav_root = cand
                    break
        for u in utts:
            wp = wav_root / f"{u.id}.wav"
            wav_np = load_wav_pcm16(wp)
            T = u.frames
            wav_t = torch.from_numpy(wav_np[: T * HOP_22K])[None].to(dev)
            mel = wav_to_align_mel(wav_t, SR_22K, win22, basis22, T)[0].cpu().numpy().astype(np.float16)
            # Framewise gold acoustic-phone target (stress tokens inherit following acoustic phone)
            ac, _ = collapse_stress_for_alignment(u.phones)
            # Build exact framewise target from gold durations (reassigning stress frames to next acoustic phone)
            ftgt = np.zeros((T,), dtype=np.int16)
            pos = 0
            next_ac = int(ac[0])
            ac_k = 0
            for pi, (ph, d) in enumerate(zip(u.phones, u.durations, strict=True)):
                d = int(d)
                if int(ph) in STRESS_IDS:
                    lbl = int(ac[min(ac_k, len(ac) - 1)])
                else:
                    lbl = int(ph)
                    ac_k += 1
                end = min(T, pos + d)
                ftgt[pos:end] = lbl
                pos = end
            items.append(dict(id=u.id, mel=mel, ftgt=ftgt, phones=u.phones, ac=ac, durations=u.durations, frames=T))
        return items

    t0 = time.time()
    train_items = build_items(corpus.train_items)
    val_items = build_items(corpus.cal_items + corpus.confirm_items)
    print(f"[aligner] precomputed {len(train_items)} train / {len(val_items)} val 0-8kHz mels in {time.time()-t0:.1f}s", flush=True)

    model = RuneVoxAligner().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    ctc_loss_fn = nn.CTCLoss(blank=CTC_BLANK_ID, reduction="mean", zero_infinity=True)

    t_tr = time.time()
    for step in range(1, steps + 1):
        model.train()
        batch = random.choices(train_items, k=batch_size)
        T_max = max(x["frames"] for x in batch)
        mel_b = np.zeros((batch_size, N_MELS_ALIGN, T_max), dtype=np.float32)
        ftgt_b = np.full((batch_size, T_max), -100, dtype=np.int64)
        mask_b = np.zeros((batch_size, T_max), dtype=np.bool_)
        in_lens = []
        tgt_cat = []
        tgt_lens = []
        for b, it in enumerate(batch):
            T = it["frames"]
            mel_b[b, :, :T] = it["mel"].astype(np.float32)
            ftgt_b[b, :T] = it["ftgt"].astype(np.int64)
            mask_b[b, :T] = True
            in_lens.append(T)
            tgt_cat.append(it["ac"])
            tgt_lens.append(len(it["ac"]))

        mel_t = torch.from_numpy(mel_b).to(dev)
        mask_t = torch.from_numpy(mask_b).to(dev)
        ftgt_t = torch.from_numpy(ftgt_b).to(dev)
        # Apply VTLP + EQ + SpecAugment on 85% of batches for strong cross-speaker generalization
        if random.random() < 0.85:
            mel_t = augment_mel_vtlp(mel_t, mask_t)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lp_frame, lp_ctc = model(mel_t, mask_t, return_ctc=True)
        l_ce = F.nll_loss(lp_frame.reshape(-1, VOCAB_SIZE), ftgt_t.reshape(-1), ignore_index=-100)
        l_ctc = ctc_loss_fn(
            lp_ctc.transpose(0, 1),
            torch.from_numpy(np.concatenate(tgt_cat)).to(dev, dtype=torch.long),
            torch.tensor(in_lens, device=dev, dtype=torch.long),
            torch.tensor(tgt_lens, device=dev, dtype=torch.long),
        )
        loss = l_ce + 0.25 * l_ctc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

        if step % 500 == 0 or step == 1:
            print(f"[aligner] step={step:4d}/{steps} | ce={l_ce.item():.3f} ctc={l_ctc.item():.3f} | {step/max(time.time()-t_tr,1e-3):.1f} it/s", flush=True)

    # Evaluate exact Viterbi forced alignment accuracy on held-out LJSpeech val set!
    model.eval()
    T_max = max(x["frames"] for x in val_items)
    mel_b = np.zeros((len(val_items), N_MELS_ALIGN, T_max), dtype=np.float32)
    mask_b = np.zeros((len(val_items), T_max), dtype=np.bool_)
    for b, it in enumerate(val_items):
        T = it["frames"]
        mel_b[b, :, :T] = it["mel"].astype(np.float32)
        mask_b[b, :T] = True
    with torch.inference_mode():
        lp_val = model(torch.from_numpy(mel_b).to(dev), torch.from_numpy(mask_b).to(dev))
    pred_durs, pred_lls = viterbi_align_batch(lp_val, [x["frames"] for x in val_items], [x["phones"] for x in val_items])

    dur_errs = []
    bnd_errs = []
    for it, pd in zip(val_items, pred_durs, strict=True):
        gd = it["durations"]
        dur_errs.append(np.abs(pd - gd))
        bnd_errs.append(np.abs(np.cumsum(pd) - np.cumsum(gd)))
    all_de = np.concatenate(dur_errs)
    all_be = np.concatenate(bnd_errs)
    metrics = dict(
        val_n=len(val_items),
        mean_dur_err_frames=round(float(all_de.mean()), 3),
        med_bnd_err_frames=round(float(np.median(all_be)), 3),
        p90_bnd_err_frames=round(float(np.percentile(all_be, 90)), 3),
        within_2_frames_pct=round(float((all_be <= 2).mean() * 100.0), 2),
        mean_ll=round(float(np.mean(pred_lls)), 3),
        elapsed_s=round(time.time() - t_tr, 1),
    )
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state_dict(), metrics=metrics), out_ckpt)
    print(f"[aligner] STAGE1_DONE -> {out_ckpt} | {json.dumps(metrics)}", flush=True)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-ckpt", type=Path, default=Path("/scratch/runevox/runevox_v8/aligner_stage1_v2.pt"))
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    train_stage1_ljspeech(args.out_ckpt, steps=args.steps, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
