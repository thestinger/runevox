"""Stage 2 v3 features: exact per-lag symmetric centered YIN (W=384), glide-robust voicing repair, full 100-bin Slaney harmonic comb (DC + zero-mean AC), shared-boundary continuous voicing, 10-dim phone features, and bounded duration allocator."""
import math
import numpy as np
import torch
import torch.nn.functional as F

from research.vocos_v4.features import (
    HOP_LENGTH,
    MEL_FLOOR,
    MEL_MEAN_12483,
    MEL_STD_12483,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    mel_basis_sha256,
    mel_stats_sha256,
    periodic_hann,
    slaney_mel_basis,
    waveform_to_mel,
)


def mel_stats_12483(device="cpu", dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(MEL_MEAN_12483, device=device, dtype=dtype)
    std = torch.tensor(MEL_STD_12483, device=device, dtype=dtype)
    return mean, std


LOG_MEL_FLOOR = math.log(MEL_FLOOR)
VOCAB_SIZE = 180  # 0 = pad, 1..178 = native 179-symbol frontend IDs
SPACE_ID = 16
PUNCT_IDS = frozenset(range(1, 16))
STRESS_IDS = frozenset((156, 157))
MAX_DURATION = 64
SIDE_FEAT_DIM = 10
F0_MIN_HZ = 65.0
F0_MAX_HZ = 550.0
F0_REF_HZ = 55.0  # A1 reference: 12 * log2(f0 / 55)
MIN_F0_SPAN_ST = 0.5
COMB_ST_MIN = 12.0 * math.log2(F0_MIN_HZ / F0_REF_HZ)  # ~2.892 st
COMB_ST_MAX = 12.0 * math.log2(F0_MAX_HZ / F0_REF_HZ)  # ~39.863 st
COMB_STEPS_PER_ST = 16
COMB_N_ENTRIES = int(math.ceil((COMB_ST_MAX - COMB_ST_MIN) * COMB_STEPS_PER_ST)) + 1  # 593
COMB_MEL_BINS = N_MELS  # Full 100-bin Slaney comb covering 0..11,025 Hz (fixes v2's 40-bin / 1388 Hz cutoff!)


def build_slaney_harmonic_comb_tables(device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute exact 100-bin Slaney log-mel harmonic comb tables [593, 100] over 65..550 Hz (1/16-st grid).

    Returns:
      comb_std [593, 100]: standardized Slaney log-mel harmonic comb (for backbone embedding LUT)
      comb_ac  [593, 100]: local-mean-removed zero-mean harmonic peak/valley comb (for explicit Source-Filter head),
                           tapered smoothly above bin 80 where Slaney bin widths exceed typical harmonic spacing.
    """
    dev = torch.device(device)
    mel_basis = slaney_mel_basis(device=dev)  # [100, 513]
    win = periodic_hann(N_FFT, device=dev, dtype=torch.float32)  # [1024]
    m_mean, m_std = mel_stats_12483(device=dev, dtype=torch.float32)

    st_grid = COMB_ST_MIN + torch.arange(COMB_N_ENTRIES, device=dev, dtype=torch.float32) / float(COMB_STEPS_PER_ST)
    f0_grid = F0_REF_HZ * torch.pow(2.0, st_grid / 12.0)  # [593]
    n_grid = (torch.arange(N_FFT, device=dev, dtype=torch.float32) - 0.5 * float(N_FFT)) / float(SAMPLE_RATE)

    nyq = 0.5 * float(SAMPLE_RATE)
    max_k = int(nyq // F0_MIN_HZ)
    ks = torch.arange(1, max_k + 1, device=dev, dtype=torch.float32)
    amps = torch.pow(ks, -0.7)

    waves = torch.zeros((COMB_N_ENTRIES, N_FFT), device=dev, dtype=torch.float32)
    for start in range(0, COMB_N_ENTRIES, 64):
        end = min(COMB_N_ENTRIES, start + 64)
        f0_c = f0_grid[start:end, None]
        freqs = f0_c * ks[None, :]
        valid = (freqs < nyq).float() * amps[None, :]
        phase = (2.0 * math.pi) * freqs[:, :, None] * n_grid[None, None, :]
        w_c = (torch.cos(phase) * valid[:, :, None]).sum(dim=1)
        rms = torch.sqrt(w_c.square().mean(dim=-1, keepdim=True).clamp_min(1e-12))
        waves[start:end] = w_c * (0.1 / rms)

    spec = torch.fft.rfft(waves * win[None, :], n=N_FFT, dim=-1)
    mag = torch.sqrt(spec.real.square() + spec.imag.square() + 1e-10)
    mel = torch.matmul(mag, mel_basis.transpose(0, 1)).clamp_min(MEL_FLOOR)
    log_mel = torch.log(mel)
    comb_std = ((log_mel - m_mean[None, :]) / m_std[None, :]).contiguous()

    # Zero-mean local harmonic peak/valley contrast along frequency (subtract 7-bin symmetric moving average)
    # Normalize in standardized units and smoothly taper bins 76..92 where harmonic spacing is unresolved.
    pad_lm = F.pad(comb_std.unsqueeze(1), (3, 3), mode="replicate")
    local_mean = F.avg_pool1d(pad_lm, kernel_size=7, stride=1).squeeze(1)
    comb_ac = comb_std - local_mean
    # Normalize RMS across resolved bins 0..75 to ~1.0
    scale = comb_ac[:, :76].square().mean().sqrt().clamp_min(1e-5)
    comb_ac = comb_ac / scale
    bins = torch.arange(N_MELS, device=dev, dtype=torch.float32)
    taper = torch.clamp((90.0 - bins) / 14.0, 0.0, 1.0)  # 1.0 on 0..76, linear taper 76..90, 0.0 on 90..99
    comb_ac = (comb_ac * taper[None, :]).contiguous()
    return comb_std, comb_ac


def standardize_mel(raw_log_mel: torch.Tensor, mean: torch.Tensor | None = None, std: torch.Tensor | None = None) -> torch.Tensor:
    if mean is None or std is None:
        m, s = mel_stats_12483(device=raw_log_mel.device, dtype=raw_log_mel.dtype)
    else:
        m = mean.to(device=raw_log_mel.device, dtype=raw_log_mel.dtype)
        s = std.to(device=raw_log_mel.device, dtype=raw_log_mel.dtype)
    if raw_log_mel.ndim == 2:
        return (raw_log_mel - m[:, None]) / s[:, None]
    return (raw_log_mel - m[None, :, None]) / s[None, :, None]


def unstandardize_for_v4(y_std: torch.Tensor, mean: torch.Tensor | None = None, std: torch.Tensor | None = None) -> torch.Tensor:
    """Exact Stage 2 -> Stage 1 v4 handoff: raw natural-log mel clamped at log(MEL_FLOOR)."""
    if mean is None or std is None:
        m, s = mel_stats_12483(device=y_std.device, dtype=y_std.dtype)
    else:
        m = mean.to(device=y_std.device, dtype=y_std.dtype)
        s = std.to(device=y_std.device, dtype=y_std.dtype)
    if y_std.ndim == 2:
        raw = m[:, None] + s[:, None] * y_std
    else:
        raw = m[None, :, None] + s[None, :, None] * y_std
    return raw.clamp_min(LOG_MEL_FLOOR)


def is_stress_phone(phone_ids: np.ndarray | list[int]) -> np.ndarray:
    arr = np.asarray(phone_ids, dtype=np.int64)
    return (arr == 156) | (arr == 157)


def is_separator_phone(phone_ids: np.ndarray | list[int]) -> np.ndarray:
    arr = np.asarray(phone_ids, dtype=np.int64)
    return (arr == SPACE_ID) | ((arr >= 1) & (arr <= 15))


def extract_word_spans(phone_ids: list[int] | np.ndarray) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = -1
    for i, pid in enumerate(phone_ids):
        p = int(pid)
        is_sep = (p == SPACE_ID) or (p in PUNCT_IDS) or (p == 0)
        if is_sep:
            if start >= 0:
                spans.append((start, i))
                start = -1
        else:
            if start < 0:
                start = i
    if start >= 0:
        spans.append((start, len(phone_ids)))
    return spans


def extract_phone_side_features(phone_ids: list[int] | np.ndarray) -> np.ndarray:
    """Compute 10 deterministic text/structural side features per phone [P, 10] in float32.

    Features:
      0: normalized phrase position (p + 0.5) / P
      1: normalized word position within current lexical word (0 on space/punct)
      2: log1p(distance to preceding punctuation or phrase start) / log1p(256)
      3: log1p(distance to following punctuation or phrase end) / log1p(256)
      4: space flag (id == 16)
      5: punctuation flag (1 <= id <= 15)
      6: immediately preceded by primary stress (156)
      7: immediately preceded by secondary stress (157)
      8: word-final lexical token flag
      9: log1p(current lexical word length) / log1p(32) (0 on space/punct)
    """
    ids = np.asarray(phone_ids, dtype=np.int64)
    P = len(ids)
    feats = np.zeros((P, SIDE_FEAT_DIM), dtype=np.float32)
    if P == 0:
        return feats

    feats[:, 0] = (np.arange(P, dtype=np.float32) + 0.5) / float(P)
    inv_log257 = 1.0 / math.log1p(256.0)
    inv_log33 = 1.0 / math.log1p(32.0)

    for s, e in extract_word_spans(ids):
        wlen = float(e - s)
        feats[s:e, 1] = (np.arange(e - s, dtype=np.float32) + 0.5) / wlen
        feats[e - 1, 8] = 1.0
        feats[s:e, 9] = math.log1p(wlen) * inv_log33

    last_punct = -1
    for i in range(P):
        pid = int(ids[i])
        feats[i, 2] = math.log1p(float(i - last_punct)) * inv_log257
        if pid in PUNCT_IDS:
            last_punct = i

    next_punct = P
    for i in range(P - 1, -1, -1):
        pid = int(ids[i])
        feats[i, 3] = math.log1p(float(next_punct - i)) * inv_log257
        if pid in PUNCT_IDS:
            next_punct = i

    feats[:, 4] = (ids == SPACE_ID).astype(np.float32)
    feats[:, 5] = ((ids >= 1) & (ids <= 15)).astype(np.float32)
    if P > 1:
        feats[1:, 6] = (ids[:-1] == 156).astype(np.float32)
        feats[1:, 7] = (ids[:-1] == 157).astype(np.float32)
    return feats


def _repair_voicing_and_f0_np(
    voiced: np.ndarray,
    f0_st: np.ndarray,
    rms: np.ndarray,
    best_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Repair isolated YIN voicing glitches and apply 3-tap median F0 smoothing strictly inside voiced runs.

    1. Drop isolated 1-frame voiced islands (and 2-frame islands if both have CMNDF > 0.20).
    2. Fill 1-2 frame unvoiced gaps flanked by voiced frames when flanking F0 agrees within 3.0 st
       and gap RMS >= 0.5 * min(flank_left_rms, flank_right_rms), linearly interpolating F0 across fills.
    3. Correct single-frame octave errors and apply 3-tap median filter strictly inside contiguous voiced runs.
    """
    v = np.asarray(voiced, dtype=np.bool_).copy()
    f0 = np.asarray(f0_st, dtype=np.float32).copy()
    r = np.asarray(rms, dtype=np.float32)
    bv = np.asarray(best_val, dtype=np.float32)
    T = len(v)
    if T < 3:
        f0 = np.where(v, f0, np.float32(0.0))
        return v, f0

    # 1. Drop isolated 1-frame voiced islands and weak 2-frame islands
    i = 0
    while i < T:
        if v[i]:
            j = i
            while j < T and v[j]:
                j += 1
            run_len = j - i
            if run_len == 1:
                v[i] = False
            elif run_len == 2 and float(bv[i]) > 0.20 and float(bv[i + 1]) > 0.20:
                v[i:j] = False
            i = j
        else:
            i += 1

    # 2. Fill 1-2 frame unvoiced gaps inside voiced runs (preserving true silent stop closures via RMS test)
    i = 0
    while i < T:
        if not v[i]:
            j = i
            while j < T and not v[j]:
                j += 1
            gap = j - i
            if 1 <= gap <= 2 and i > 0 and j < T and v[i - 1] and v[j]:
                f_l, f_r = float(f0[i - 1]), float(f0[j])
                r_flank = min(float(r[i - 1]), float(r[j]))
                if abs(f_l - f_r) <= 3.0 and float(r[i:j].min()) >= 0.5 * r_flank:
                    v[i:j] = True
                    for k in range(gap):
                        alpha = float(k + 1) / float(gap + 1)
                        f0[i + k] = np.float32((1.0 - alpha) * f_l + alpha * f_r)
            i = j
        else:
            i += 1

    # 3. Local-neighbor 1-2 frame octave-glitch correction & 3-tap median smoothing strictly inside contiguous voiced runs
    # (Never shifts sustained glides — only corrects 1-2 frame spikes where immediate flanking neighbors agree within 3.0 st!)
    f0_min_st = COMB_ST_MIN
    f0_max_st = COMB_ST_MAX
    i = 0
    while i < T:
        if v[i]:
            j = i
            while j < T and v[j]:
                j += 1
            seg = f0[i:j].copy()
            L = len(seg)
            if L >= 3:
                # 1-frame isolated octave glitch: seg[k-1] and seg[k+1] agree within 3.0 st
                for k in range(1, L - 1):
                    fl, fr = float(seg[k - 1]), float(seg[k + 1])
                    if abs(fl - fr) <= 3.0:
                        mid = 0.5 * (fl + fr)
                        if seg[k] - mid > 8.0 and (seg[k] - 12.0) >= f0_min_st:
                            seg[k] -= 12.0
                        elif mid - seg[k] > 8.0 and (seg[k] + 12.0) <= f0_max_st:
                            seg[k] += 12.0
                # 2-frame isolated octave glitch: seg[k-1] and seg[k+2] agree within 3.0 st
                if L >= 4:
                    for k in range(1, L - 2):
                        fl, fr = float(seg[k - 1]), float(seg[k + 2])
                        if abs(fl - fr) <= 3.0:
                            mid = 0.5 * (fl + fr)
                            if (seg[k] - mid > 8.0) and (seg[k + 1] - mid > 8.0):
                                if (seg[k] - 12.0) >= f0_min_st and (seg[k + 1] - 12.0) >= f0_min_st:
                                    seg[k] -= 12.0
                                    seg[k + 1] -= 12.0
                            elif (mid - seg[k] > 8.0) and (mid - seg[k + 1] > 8.0):
                                if (seg[k] + 12.0) <= f0_max_st and (seg[k + 1] + 12.0) <= f0_max_st:
                                    seg[k] += 12.0
                                    seg[k + 1] += 12.0
                # 3-tap median with edge-replicate
                padded = np.pad(seg, (1, 1), mode="edge")
                med3 = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]], axis=0), axis=0)
                f0[i:j] = np.clip(med3, f0_min_st, f0_max_st).astype(np.float32)
            i = j
        else:
            i += 1

    f0 = np.where(v, f0, np.float32(0.0))
    return v, f0


@torch.inference_mode()
def extract_yin_f0_and_rms(
    wav: torch.Tensor,
    n_frames: int,
    device: torch.device | str | None = None,
    repair: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact per-lag symmetric centered CMNDF YIN (W=384, 65..550 Hz) + log-RMS on the v4 1024/256 reflected lattice.

    For every candidate lag tau in [1..341], compares two 384-sample windows starting at:
      a(tau) = (1024 - 384 - tau) // 2   and   a(tau) + tau
    keeping their joint midpoint within <=0.5 sample of the exact mel-frame center (sample 512 = x[t*256 + 128]).
    Eliminates v2's +1.5-frame YIN lag and glide dropouts (lag-0 mel correlation 0.629 -> ~0.796).
    """
    dev = torch.device(device) if device is not None else wav.device
    x = wav.to(device=dev, dtype=torch.float32)
    pad = (N_FFT - HOP_LENGTH) // 2  # 384
    x_pad = F.pad(x.unsqueeze(0).unsqueeze(0), (pad, pad), mode="reflect").squeeze(0).squeeze(0)
    frames = x_pad.unfold(0, N_FFT, HOP_LENGTH)[:n_frames]  # [T, 1024], center at idx 512 = x[t*256 + 128]
    T = frames.shape[0]
    if T != n_frames:
        raise ValueError(f"Expected {n_frames} frames, got {T}")

    rms = torch.sqrt(frames.square().mean(dim=-1).clamp_min(1e-12))
    log_rms = torch.log(rms.clamp_min(1e-5))

    tau_min = int(math.floor(SAMPLE_RATE / F0_MAX_HZ))  # 40
    tau_max = int(math.ceil(SAMPLE_RATE / F0_MIN_HZ))   # 340
    tau_hi = tau_max + 1  # 341
    W = 384

    seg = frames - frames.mean(dim=-1, keepdim=True)
    # Exact symmetric per-lag squared difference chunked along tau to stay light on VRAM
    diff_nz = torch.empty((T, tau_hi), device=dev, dtype=torch.float32)
    k_idx = torch.arange(W, device=dev)[None, :]  # [1, W]
    for ts in range(1, tau_hi + 1, 64):
        te = min(tau_hi + 1, ts + 64)
        tv = torch.arange(ts, te, device=dev)  # [M]
        l0 = (N_FFT - W - tv) // 2             # [M], >= 149 for tau <= 341
        r0 = l0 + tv                           # [M], r0 + W <= 874 < 1024
        li = l0[:, None] + k_idx               # [M, W]
        ri = r0[:, None] + k_idx               # [M, W]
        a = seg[:, li]                         # [T, M, W]
        b = seg[:, ri]                         # [T, M, W]
        diff_nz[:, ts - 1 : te - 1] = (a - b).square().sum(dim=-1)

    cum_diff = diff_nz.cumsum(dim=-1)
    lag_idx = torch.arange(1, tau_hi + 1, device=dev, dtype=torch.float32)[None, :]
    cmndf = diff_nz * lag_idx / cum_diff.clamp_min(1e-12)

    sub = cmndf[:, tau_min - 1 : tau_max]
    sub_left = cmndf[:, tau_min - 2 : tau_max - 1]
    sub_right = cmndf[:, tau_min : tau_max + 1]

    is_local_min = (sub <= sub_left) & (sub < sub_right)
    below = is_local_min & (sub < 0.15)
    has_below = below.any(dim=-1)
    first_below_idx = below.float().argmax(dim=-1)
    min_val, min_idx = sub.min(dim=-1)

    best_idx = torch.where(has_below, first_below_idx, min_idx)
    best_val = sub.gather(1, best_idx[:, None]).squeeze(1)

    y_l = sub_left.gather(1, best_idx[:, None]).squeeze(1)
    y_c = best_val
    y_r = sub_right.gather(1, best_idx[:, None]).squeeze(1)
    denom = y_l - 2.0 * y_c + y_r
    valid_parab = denom > 1e-8
    delta = torch.where(valid_parab, 0.5 * (y_l - y_r) / denom.clamp_min(1e-8), torch.zeros_like(y_c)).clamp(-0.5, 0.5)

    lag_refined = (best_idx.float() + float(tau_min) + delta).clamp(float(tau_min), float(tau_max))
    f0_hz = float(SAMPLE_RATE) / lag_refined
    f0_st = 12.0 * torch.log2(f0_hz / F0_REF_HZ)

    # Low-frequency energy ratio (0..2500 Hz vs full band) protects rapid loud voiced glides from CMNDF rejection
    win = periodic_hann(N_FFT, device=dev, dtype=torch.float32)
    spec = torch.fft.rfft(frames * win[None, :], n=N_FFT, dim=-1)
    mag2 = spec.real.square() + spec.imag.square()
    low_frac = mag2[:, 2:117].sum(dim=-1) / mag2[:, 2:].sum(dim=-1).clamp_min(1e-12)

    voiced = (rms >= 0.012) & ((best_val < 0.30) | ((best_val < 0.55) & (low_frac > 0.70) & (rms >= 0.025)))

    v_np = voiced.cpu().numpy().astype(np.bool_)
    f0_np = torch.where(voiced, f0_st, torch.zeros_like(f0_st)).cpu().numpy().astype(np.float32)
    rms_np = rms.cpu().numpy().astype(np.float32)
    bv_np = best_val.cpu().numpy().astype(np.float32)
    lrms_np = log_rms.cpu().numpy().astype(np.float32)

    if repair:
        v_np, f0_np = _repair_voicing_and_f0_np(v_np, f0_np, rms_np, bv_np)
    return v_np, f0_np, lrms_np


def compute_phrase_style_raw(
    voiced: np.ndarray,
    f0_st: np.ndarray,
    log_rms: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Compute raw 3D phrase style target: [med_voiced_f0_st, log(max(f0_span_st, 0.5)), med_log_rms]."""
    v_f0 = f0_st[voiced]
    has_pitch = len(v_f0) >= 4
    if has_pitch:
        med_f0 = float(np.median(v_f0))
        span_f0 = max(float(np.percentile(v_f0, 90) - np.percentile(v_f0, 10)), MIN_F0_SPAN_ST)
        log_span = math.log(span_f0)
    else:
        med_f0 = 0.0
        log_span = math.log(MIN_F0_SPAN_ST)
    phrase_raw = np.array([med_f0, log_span, float(np.median(log_rms))], dtype=np.float32)
    return phrase_raw, has_pitch


def compute_half_phone_targets_from_frames(
    durations: np.ndarray,
    voiced: np.ndarray,
    f0_st: np.ndarray,
    log_rms: np.ndarray,
    med_f0: float,
    span_f0: float,
    has_pitch: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact half-phone pitch & RMS targets against a given duration vector."""
    durs = np.asarray(durations, dtype=np.int64)
    P = len(durs)
    f0_norm = np.zeros((P, 2), dtype=np.float32)
    f0_obs = np.zeros((P, 2), dtype=np.bool_)
    f0_valid = np.zeros((P, 2), dtype=np.bool_)
    rms_raw = np.zeros((P, 2), dtype=np.float32)

    half_span = max(0.5 * float(span_f0), 0.25)
    cursor = 0
    for i in range(P):
        d = int(durs[i])
        v_seg = voiced[cursor : cursor + d]
        f_seg = f0_st[cursor : cursor + d]
        r_seg = log_rms[cursor : cursor + d]
        cursor += d
        if d == 1:
            rms_val = float(r_seg[0])
            rms_raw[i, 0] = rms_val
            rms_raw[i, 1] = rms_val
            if bool(v_seg[0]) and has_pitch:
                q = float(np.clip((float(f_seg[0]) - med_f0) / half_span, -4.0, 4.0))
                f0_norm[i, 0] = q
                f0_norm[i, 1] = q
                f0_obs[i, 0] = True
                f0_obs[i, 1] = False
                f0_valid[i, 0] = True
                f0_valid[i, 1] = True
        else:
            mid = d // 2
            halves = (
                (v_seg[:mid], f_seg[:mid], r_seg[:mid]),
                (v_seg[mid:], f_seg[mid:], r_seg[mid:]),
            )
            for h_idx, (vh, fh, rh) in enumerate(halves):
                rms_raw[i, h_idx] = float(rh.mean())
                if vh.any() and has_pitch:
                    q = float(np.clip((float(fh[vh].mean()) - med_f0) / half_span, -4.0, 4.0))
                    f0_norm[i, h_idx] = q
                    f0_obs[i, h_idx] = True
                    f0_valid[i, h_idx] = True
    return f0_norm, f0_obs, f0_valid, rms_raw


def _allocate_group_extras(weights: np.ndarray, total_extra: int, cap: int = MAX_DURATION - 1) -> np.ndarray:
    """Capped proportional allocation + deterministic largest-remainder rounding with exact integer sum."""
    K = len(weights)
    out = np.zeros(K, dtype=np.int64)
    if K == 0 or total_extra <= 0:
        return out
    rem = int(min(total_extra, K * cap))
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-4)
    active = np.ones(K, dtype=np.bool_)

    while rem > 0 and active.any():
        idx = np.flatnonzero(active)
        w_act = w[idx]
        raw = float(rem) * (w_act / float(w_act.sum()))
        headroom = (cap - out[idx]).astype(np.float64)
        over = raw >= headroom - 1e-12
        if over.any():
            hit = idx[over]
            added = cap - out[hit]
            out[hit] = cap
            active[hit] = False
            rem -= int(added.sum())
            continue
        fl = np.floor(raw).astype(np.int64)
        frac = raw - fl
        out[idx] += fl
        left = rem - int(fl.sum())
        if left > 0:
            order = sorted(range(len(idx)), key=lambda j: (-float(frac[j]), int(idx[j])))
            for j in order:
                if left <= 0:
                    break
                ti = int(idx[j])
                if out[ti] < cap:
                    out[ti] += 1
                    left -= 1
        rem = 0
    return out


def allocate_bounded_durations(
    exp_dur: np.ndarray,
    is_stress: np.ndarray,
    is_sep: np.ndarray,
    total_extra_raw: float,
    sep_frac: float,
) -> np.ndarray:
    """Deterministic bounded extra-frame budget allocator with exact integer sum and edge-case safety."""
    exp_d = np.asarray(exp_dur, dtype=np.float64)
    stress = np.asarray(is_stress, dtype=np.bool_)
    sep = np.asarray(is_sep, dtype=np.bool_) & (~stress)
    lex = (~stress) & (~sep)
    P = len(exp_d)
    out = np.ones(P, dtype=np.int64)

    n_lex = int(lex.sum())
    n_sep = int(sep.sum())
    n_elig = n_lex + n_sep
    if n_elig == 0:
        return out

    cap = MAX_DURATION - 1  # 63
    E = int(np.clip(int(round(float(total_extra_raw))), 0, cap * n_elig))
    e_sep_lo = max(0, E - cap * n_lex)
    e_sep_hi = min(E, cap * n_sep)
    if n_sep > 0:
        e_sep = int(np.clip(int(round(float(sep_frac) * float(E))), e_sep_lo, e_sep_hi))
    else:
        e_sep = 0
    e_lex = E - e_sep

    excess_w = np.maximum(exp_d - 1.0, 1e-4)
    if n_sep > 0 and e_sep > 0:
        sep_idx = np.flatnonzero(sep)
        out[sep_idx] += _allocate_group_extras(excess_w[sep_idx], e_sep, cap=cap)
    if n_lex > 0 and e_lex > 0:
        lex_idx = np.flatnonzero(lex)
        out[lex_idx] += _allocate_group_extras(excess_w[lex_idx], e_lex, cap=cap)
    return out


def allocate_group_bounded_durations(
    exp_dur: np.ndarray,
    is_stress: np.ndarray,
    is_sep: np.ndarray,
    e_lex_raw: float,
    e_sep_raw: float,
) -> np.ndarray:
    """Deterministic additive + bounded-rate group extra-frame allocator (exact integer sum per group, zero 0/0 edge cases)."""
    exp_d = np.asarray(exp_dur, dtype=np.float64)
    stress = np.asarray(is_stress, dtype=np.bool_)
    sep = np.asarray(is_sep, dtype=np.bool_) & (~stress)
    lex = (~stress) & (~sep)
    P = len(exp_d)
    out = np.ones(P, dtype=np.int64)

    n_lex = int(lex.sum())
    n_sep = int(sep.sum())
    cap = MAX_DURATION - 1  # 63
    excess_w = np.maximum(exp_d - 1.0, 1e-4)

    if n_lex > 0:
        e_lex = int(np.clip(int(round(float(e_lex_raw))), 0, cap * n_lex))
        if e_lex > 0:
            lex_idx = np.flatnonzero(lex)
            out[lex_idx] += _allocate_group_extras(excess_w[lex_idx], e_lex, cap=cap)
    if n_sep > 0:
        e_sep = int(np.clip(int(round(float(e_sep_raw))), 0, cap * n_sep))
        if e_sep > 0:
            sep_idx = np.flatnonzero(sep)
            out[sep_idx] += _allocate_group_extras(excess_w[sep_idx], e_sep, cap=cap)
    return out


def jitter_lexical_durations(
    phone_ids: np.ndarray,
    durations: np.ndarray,
    rng: np.random.Generator,
    p_apply: float = 0.15,
) -> tuple[np.ndarray, bool]:
    """With probability p_apply, move one random adjacent lexical boundary by +/-1 frame."""
    if float(rng.random()) >= p_apply:
        return durations, False
    d = durations.copy()
    P = len(d)
    cands = []
    for i in range(P - 1):
        p0, p1 = int(phone_ids[i]), int(phone_ids[i + 1])
        if p0 in STRESS_IDS or p1 in STRESS_IDS:
            continue
        if p0 == SPACE_ID or p1 == SPACE_ID or p0 in PUNCT_IDS or p1 in PUNCT_IDS:
            continue
        if d[i] >= 2 or d[i + 1] >= 2:
            cands.append(i)
    if not cands:
        return d, False
    idx = cands[int(rng.integers(0, len(cands)))]
    can_right = d[idx] >= 2 and d[idx + 1] < MAX_DURATION
    can_left = d[idx + 1] >= 2 and d[idx] < MAX_DURATION
    if can_right and can_left:
        delta = 1 if int(rng.integers(0, 2)) == 0 else -1
    elif can_right:
        delta = 1
    elif can_left:
        delta = -1
    else:
        return d, False
    d[idx] -= delta
    d[idx + 1] += delta
    return d, True


def build_frame_expansion_indices(durations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build per-frame phone indices [T] and 5 timing features [T, 5]: (u, log(d)/log(64), first, last, 4u(1-u))."""
    durs = np.asarray(durations, dtype=np.int64)
    T = int(durs.sum())
    phone_idx = np.repeat(np.arange(len(durs), dtype=np.int64), durs)
    timing = np.empty((T, 5), dtype=np.float32)
    inv_log64 = 1.0 / math.log(float(MAX_DURATION))
    cursor = 0
    for d in durs:
        di = int(d)
        j = np.arange(di, dtype=np.float32)
        u = (j + 0.5) / float(di)
        timing[cursor : cursor + di, 0] = u
        timing[cursor : cursor + di, 1] = math.log(float(di)) * inv_log64
        timing[cursor : cursor + di, 2] = (j == 0).astype(np.float32)
        timing[cursor : cursor + di, 3] = (j == di - 1).astype(np.float32)
        timing[cursor : cursor + di, 4] = 4.0 * u * (1.0 - u)
        cursor += di
    return phone_idx, timing


def build_shared_boundary_voicing_knots(v_knots: torch.Tensor, phone_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert raw per-phone 3-knot logits [B, P, 3] = (l_i, mid_i, r_i) into boundary-continuous [b_i, mid_i, b_{i+1}].

    At every interior phone edge between phone i-1 and phone i, sets b_i = 0.5 * (r_{i-1} + l_i)
    so voicing logits NEVER jump discontinuously across phone boundaries!
    Returns (v_cont [B, P, 3], interior_edges [B, P-1]).
    """
    vk = v_knots.float()
    B, P, _ = vk.shape
    if P <= 1:
        return vk, torch.zeros((B, 0), device=vk.device, dtype=torch.float32)
    l_k = vk[:, :, 0]
    m_k = vk[:, :, 1]
    r_k = vk[:, :, 2]
    edges = 0.5 * (r_k[:, :-1] + l_k[:, 1:])  # [B, P-1]
    # Keep outer utterance edges from l_0 and r_{last_valid}
    left_edge = torch.cat([l_k[:, :1], edges], dim=1)  # [B, P]
    # For the last valid phone in padded batch, right edge uses its own r_k (not padded neighbor!)
    next_valid = torch.cat([phone_mask[:, 1:], torch.zeros((B, 1), device=vk.device, dtype=torch.bool)], dim=1)
    right_edge_raw = torch.cat([edges, r_k[:, -1:]], dim=1)
    right_edge = torch.where(next_valid, right_edge_raw, r_k)
    v_cont = torch.stack([left_edge, m_k, right_edge], dim=-1)
    return v_cont, edges


def interpolate_voicing_logits_to_frames(
    v_knots: torch.Tensor,
    phone_idx: torch.Tensor,
    u_pos: torch.Tensor,
    phone_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Boundary-continuous piecewise-linear interpolation of voicing logits onto frame centers [B, T]."""
    B, P, _ = v_knots.shape
    pm = torch.ones((B, P), device=v_knots.device, dtype=torch.bool) if phone_mask is None else phone_mask
    v_cont, _ = build_shared_boundary_voicing_knots(v_knots, pm)
    gather_idx = phone_idx.unsqueeze(-1).expand(B, phone_idx.shape[1], 3)
    vk = torch.gather(v_cont, 1, gather_idx)  # [B, T, 3]
    u = u_pos.float()
    t_lo = (2.0 * u).clamp(0.0, 1.0)
    t_hi = (2.0 * (u - 0.5)).clamp(0.0, 1.0)
    lo_val = (1.0 - t_lo) * vk[:, :, 0] + t_lo * vk[:, :, 1]
    hi_val = (1.0 - t_hi) * vk[:, :, 1] + t_hi * vk[:, :, 2]
    return torch.where(u <= 0.5, lo_val, hi_val)


def close_1frame_voicing_gaps_np(v_hard: np.ndarray) -> np.ndarray:
    """Close isolated 1-frame V-U-V holes (1-0-1 -> 1-1-1) deterministically inside the phone plan."""
    v = (np.asarray(v_hard, dtype=np.float32) > 0.5).copy()
    if len(v) >= 3:
        v[1:-1] = v[1:-1] | (v[:-2] & v[2:])
    return v.astype(np.float32)


def interpolate_half_phone_to_frames(
    knots_2: torch.Tensor,
    phone_idx: torch.Tensor,
    u_pos: torch.Tensor,
    valid_2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Linearly interpolate 2 half-phone knots (u=0.25, u=0.75) to frames."""
    B, T = phone_idx.shape
    gather_idx = phone_idx.unsqueeze(-1).expand(B, T, 2)
    k = torch.gather(knots_2.float(), 1, gather_idx)
    k0, k1 = k[:, :, 0], k[:, :, 1]
    if valid_2 is not None:
        v = torch.gather(valid_2, 1, gather_idx)
        v0, v1 = v[:, :, 0], v[:, :, 1]
        k0 = torch.where(v0, k0, k1)
        k1 = torch.where(v1, k1, k0)
    alpha = ((u_pos.float() - 0.25) * 2.0).clamp(0.0, 1.0)
    return (1.0 - alpha) * k0 + alpha * k1


def derive_half_phone_voicing_mask_np(v_hard_frame: np.ndarray, durations: np.ndarray) -> np.ndarray:
    """Derive [P, 2] bool half-phone voiced mask strictly from predicted hard frame voicing."""
    durs = np.asarray(durations, dtype=np.int64)
    vh = np.asarray(v_hard_frame, dtype=np.float32) > 0.5
    P = len(durs)
    out = np.zeros((P, 2), dtype=np.bool_)
    cursor = 0
    for i in range(P):
        d = int(durs[i])
        seg = vh[cursor : cursor + d]
        cursor += d
        if d <= 1:
            flag = bool(seg[0]) if len(seg) > 0 else False
            out[i, 0] = flag
            out[i, 1] = flag
        else:
            mid = d // 2
            out[i, 0] = bool(seg[:mid].any())
            out[i, 1] = bool(seg[mid:].any())
    return out


def interpolate_f0_knots_continuous_np(
    q_knots: np.ndarray,
    durations: np.ndarray,
    valid_2: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth cross-phone continuous linear interpolation of half-phone knots across phone boundaries."""
    durs = np.asarray(durations, dtype=np.int64)
    q = np.asarray(q_knots, dtype=np.float32)
    T = int(durs.sum())
    if T == 0:
        return np.zeros((0,), dtype=np.float32)
    P = len(durs)
    v = np.ones((P, 2), dtype=np.bool_) if valid_2 is None else np.asarray(valid_2, dtype=np.bool_)

    xs: list[float] = []
    ys: list[float] = []
    cursor = 0
    for i in range(P):
        d = int(durs[i])
        if d <= 1:
            if bool(v[i, 0]) or bool(v[i, 1]):
                xs.append(float(cursor) + 0.5)
                ys.append(float(q[i, 0] if v[i, 0] else q[i, 1]))
        else:
            if bool(v[i, 0]):
                xs.append(float(cursor) + 0.25 * float(d))
                ys.append(float(q[i, 0]))
            if bool(v[i, 1]):
                xs.append(float(cursor) + 0.75 * float(d))
                ys.append(float(q[i, 1]))
        cursor += d

    if not xs:
        return np.zeros((T,), dtype=np.float32)
    if len(xs) == 1:
        return np.full((T,), ys[0], dtype=np.float32)
    frame_centers = np.arange(T, dtype=np.float64) + 0.5
    return np.interp(frame_centers, np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)).astype(np.float32)


def derive_half_phone_voicing_mask_batch(
    v_hard: torch.Tensor,
    durations: torch.Tensor,
    phone_lens: torch.Tensor,
) -> torch.Tensor:
    """Batched wrapper for derive_half_phone_voicing_mask_np -> [B, P_max, 2] bool."""
    B, P_max = durations.shape
    out = np.zeros((B, P_max, 2), dtype=np.bool_)
    v_np = v_hard.detach().cpu().numpy()
    d_np = durations.detach().cpu().numpy()
    pl_np = phone_lens.detach().cpu().numpy()
    for b in range(B):
        P = int(pl_np[b])
        d_b = d_np[b, :P]
        T = int(d_b.sum())
        out[b, :P] = derive_half_phone_voicing_mask_np(v_np[b, :T], d_b)
    return torch.from_numpy(out).to(device=v_hard.device, dtype=torch.bool)


def interpolate_f0_knots_continuous_batch(
    q_knots: torch.Tensor,
    durations: torch.Tensor,
    frame_lens: torch.Tensor,
    valid_2: torch.Tensor | None = None,
    phone_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batched smooth cross-phone linear interpolation of half-phone knots -> [B, T_max] FP32."""
    B = q_knots.shape[0]
    T_max = int(frame_lens.max().item())
    out = np.zeros((B, T_max), dtype=np.float32)
    q_np = q_knots.detach().cpu().numpy()
    d_np = durations.detach().cpu().numpy()
    fl_np = frame_lens.detach().cpu().numpy()
    pl_np = None if phone_lens is None else phone_lens.detach().cpu().numpy()
    v_np = None if valid_2 is None else valid_2.detach().cpu().numpy()
    for b in range(B):
        T = int(fl_np[b])
        if pl_np is not None:
            P = int(pl_np[b])
        else:
            cs = np.cumsum(d_np[b])
            P = int(np.searchsorted(cs, T) + 1)
        vb = None if v_np is None else v_np[b, :P]
        out[b, :T] = interpolate_f0_knots_continuous_np(q_np[b, :P], d_np[b, :P], valid_2=vb)
    return torch.from_numpy(out).to(device=q_knots.device, dtype=torch.float32)


def interpolate_rms_knots_continuous_batch(
    rms_knots: torch.Tensor,
    durations: torch.Tensor,
    frame_lens: torch.Tensor,
    phone_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Smooth cross-phone continuous linear interpolation of half-phone RMS knots -> [B, T_max] FP32."""
    return interpolate_f0_knots_continuous_batch(
        rms_knots, durations, frame_lens, valid_2=None, phone_lens=phone_lens
    )


def rescale_pitch_contour_to_frames(
    q_frame: torch.Tensor,
    v_hard: torch.Tensor,
    frame_mask: torch.Tensor,
    med_f0_st: torch.Tensor,
    span_f0_st: torch.Tensor,
    f0_global_mean: float,
    f0_global_std: float,
    max_expansion: float = 2.0,
    jitter_st: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map normalized utterance pitch contour q_frame [B, T] onto exact semitones using phrase register/span."""
    B, T = q_frame.shape
    dev = q_frame.device
    f0_st = torch.zeros((B, T), device=dev, dtype=torch.float32)
    for b in range(B):
        m = (v_hard[b] > 0.5) & frame_mask[b]
        if int(m.sum().item()) >= 4:
            qv = q_frame[b, m].float()
            q10, q50, q90 = torch.quantile(qv, torch.tensor([0.10, 0.50, 0.90], device=dev))
            cur_span = float((q90 - q10).item())
            if cur_span > 1e-3:
                gain = min(float(max_expansion), 2.0 / cur_span)
                q_rescaled = (q_frame[b].float() - q50) * gain
            else:
                q_rescaled = q_frame[b].float() - q50
        else:
            q_rescaled = q_frame[b].float()
        st_b = med_f0_st[b].float() + 0.5 * span_f0_st[b].float().clamp_min(MIN_F0_SPAN_ST) * q_rescaled
        if jitter_st is not None:
            st_b = st_b + jitter_st[b].float()
        f0_st[b] = st_b.clamp(COMB_ST_MIN, COMB_ST_MAX)

    v_f = (v_hard > 0.5).float() * frame_mask.float()
    f0_st = f0_st * v_f
    f0_std = ((f0_st - float(f0_global_mean)) / max(float(f0_global_std), 1e-4)) * v_f
    return f0_std, f0_st
