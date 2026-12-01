"""Extended tonal, confirmed-whine, fricative-whistle, low-band AM, and harmonic phase-curvature audit."""
import numpy as np

from .features import SAMPLE_RATE

# Synthesis grid fundamentals to scan (mel hop 256, 4x hop 64, 16x hop 16, iSTFT-16 hop 4, Nyquist).
GRID_FUNDAMENTALS_HZ = (86.1328125, 344.53125, 1378.125, 5512.5, 11025.0)

# Exact 512-pt FFT bins for the three Stage 1 v3 target grid frequencies:
# 32 * 43.06640625 = 1378.125 Hz, 128 -> 5512.5 Hz, 256 -> 11025.0 Hz.
# All three are multiples of 4, so with hop=128 = 512/4 their bin phase is stationary for pure tones.
TARGET_GRID_BINS_512 = (32, 128, 256)


def _hann_scaled_complex_spec(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Complex periodic-Hann STFT scaled so |Z|^2 matches sinusoidal peak power (dBFS)."""
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    win = np.hanning(n_fft + 1)[:-1].astype(np.float64)
    win_norm = float(np.sum(win))
    n_frames = max(1, (len(x) - n_fft) // hop + 1)
    idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = x[idx].astype(np.float64) * win[None, :]
    spec = np.fft.rfft(frames, axis=1) / (win_norm / 2.0)
    spec[:, 0] *= 0.5
    spec[:, -1] *= 0.5
    return spec


def _hann_power_spec(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    spec = _hann_scaled_complex_spec(x, n_fft, hop)
    return spec.real ** 2 + spec.imag ** 2


def _hann_complex_spec(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    win = np.hanning(n_fft + 1)[:-1].astype(np.float64)
    n_frames = max(1, (len(x) - n_fft) // hop + 1)
    idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = x[idx].astype(np.float64) * win[None, :]
    return np.fft.rfft(frames, axis=1)


def _local_prominence_db(power: np.ndarray, guard: int = 3, outer: int = 10) -> np.ndarray:
    db = 10.0 * np.log10(np.maximum(power, 1e-18))
    n = db.shape[-1]
    out = np.empty_like(db, dtype=np.float64)
    if n > 2 * outer:
        w = np.lib.stride_tricks.sliding_window_view(db, 2 * outer + 1, axis=-1)
        left_idx = np.arange(0, outer - guard + 1)
        right_idx = np.arange(outer + guard, 2 * outer + 1)
        nbrs = np.concatenate((w[..., left_idx], w[..., right_idx]), axis=-1)
        out[..., outer : n - outer] = db[..., outer : n - outer] - np.median(nbrs, axis=-1)
    boundary = list(range(min(outer, n))) + list(range(max(outer, n - outer), n))
    for k in boundary:
        left = db[..., max(0, k - outer) : max(0, k - guard + 1)]
        right = db[..., min(n, k + guard) : min(n, k + outer + 1)]
        nbrs = right if left.shape[-1] == 0 else (left if right.shape[-1] == 0 else np.concatenate((left, right), axis=-1))
        out[..., k] = db[..., k] - np.median(nbrs, axis=-1)
    return out


def _count_contiguous_runs(mask_2d: np.ndarray, min_consec: int, max_consec: int | None = None) -> int:
    events = 0
    for k in range(mask_2d.shape[1]):
        col = mask_2d[:, k]
        if not col.any():
            continue
        run = 0
        for flag in col:
            if flag:
                run += 1
            else:
                if run >= min_consec and (max_consec is None or run <= max_consec):
                    events += 1
                run = 0
        if run >= min_consec and (max_consec is None or run <= max_consec):
            events += 1
    return events


def _precompute_coherence_basis(
    win_len: int, hop: int, df_offsets_hz: np.ndarray
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Precompute complex demodulation rotors and real-Nyquist sinusoid least-squares bases."""
    rel_t = np.arange(win_len, dtype=np.float64) * (hop / float(SAMPLE_RATE))
    rotors = np.exp(-2j * np.pi * df_offsets_hz[:, None] * rel_t[None, :])  # [M, W]
    nyq_bases = []
    for df in sorted({abs(float(d)) for d in df_offsets_hz}):
        if df == 0.0:
            b = np.ones((win_len, 1), dtype=np.float64)
        else:
            theta = 2.0 * np.pi * df * rel_t
            b = np.column_stack((np.cos(theta), np.sin(theta)))
        pinv = np.linalg.pinv(b)
        nyq_bases.append((b, pinv))
    return rotors, nyq_bases


def _window_tone_coherence_and_amp(
    zk_win: np.ndarray,
    k: int,
    n_fft: int,
    hop: int,
    rotors: np.ndarray,
    nyq_bases: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float]:
    """Constant-amplitude sinusoid energy fraction R^2 in [0, 1] and coherent peak amplitude.

    Using R^2 = ||proj||^2 / ||z||^2 tests BOTH linear phase progression AND amplitude constancy,
    separating pure tones (R^2 ~ 0.98-1.00) from Rayleigh-fading band-limited noise.
    """
    w_len = len(zk_win)
    frac = (k * hop) % n_fft
    if frac == 0:
        z_base = zk_win
    else:
        z_base = zk_win * np.exp(-2j * np.pi * (frac / float(n_fft)) * np.arange(w_len, dtype=np.float64))

    if k == 0 or k == n_fft // 2:
        y = z_base.real
        e_tot = float(np.dot(y, y))
        if e_tot < 1e-18:
            return 0.0, 0.0
        best_r2 = 0.0
        best_amp = 0.0
        for b, pinv in nyq_bases:
            coef = pinv @ y
            y_hat = b @ coef
            r2 = min(1.0, float(np.dot(y_hat, y_hat)) / e_tot)
            amp = float(abs(coef[0])) if len(coef) == 1 else float(np.hypot(coef[0], coef[1]))
            if r2 > best_r2:
                best_r2 = r2
                best_amp = amp
        return best_r2, best_amp

    e_tot = float(np.sum(z_base.real ** 2 + z_base.imag ** 2))
    if e_tot < 1e-18:
        return 0.0, 0.0
    best_mag = float(np.max(np.abs(rotors @ z_base)))
    r2 = min(1.0, (best_mag * best_mag / float(w_len)) / e_tot)
    return r2, best_mag / float(w_len)


def _count_coherent_sustained_runs(
    mask_2d: np.ndarray,
    zc_loc: np.ndarray,
    pc_loc: np.ndarray,
    pc_db: np.ndarray,
    min_consec: int,
    n_fft: int,
    hop: int,
    rotors: np.ndarray,
    nyq_bases: list[tuple[np.ndarray, np.ndarray]],
    r2_thresh: float = 0.85,
) -> int:
    """Count contiguous >=min_consec runs that are two-sided narrowband peaks AND sinusoidally coherent."""
    events = 0
    n_f, n_bins = mask_2d.shape
    for k in range(n_bins):
        col = mask_2d[:, k]
        if not col.any():
            continue
        l_sl = slice(max(0, k - 4), max(0, k - 1))
        r_sl = slice(min(n_bins, k + 2), min(n_bins, k + 5))
        t = 0
        while t < n_f:
            if not col[t]:
                t += 1
                continue
            start = t
            while t < n_f and col[t]:
                t += 1
            if t - start < min_consec:
                continue
            zk = zc_loc[:, k]
            coherent = False
            for s in range(start, t - min_consec + 1):
                sl = slice(s, s + min_consec)
                # Two-sided peak check: bin k must stand >6 dB above BOTH left [k-4..k-2] and right [k+2..k+4] means,
                # rejecting band-limited noise edges where only one side drops off.
                l_db = (
                    10.0 * np.log10(np.maximum(pc_loc[sl, l_sl].mean(axis=1), 1e-18))
                    if l_sl.stop > l_sl.start
                    else np.full(min_consec, -180.0)
                )
                r_db = (
                    10.0 * np.log10(np.maximum(pc_loc[sl, r_sl].mean(axis=1), 1e-18))
                    if r_sl.stop > r_sl.start
                    else np.full(min_consec, -180.0)
                )
                if float(np.median(pc_db[sl, k] - np.maximum(l_db, r_db))) <= 6.0:
                    continue
                r2, _ = _window_tone_coherence_and_amp(zk[sl], k, n_fft, hop, rotors, nyq_bases)
                if r2 >= r2_thresh:
                    coherent = True
                    break
            if coherent:
                events += 1
    return events


def _grid_bins(n_fft: int) -> set[int]:
    df = SAMPLE_RATE / n_fft
    bins = set()
    nyq = SAMPLE_RATE / 2.0
    for f0 in GRID_FUNDAMENTALS_HZ:
        m = 1
        while f0 * m <= nyq + 1e-6:
            k = int(round((f0 * m) / df))
            if 1 <= k <= n_fft // 2:
                bins.add(k)
            m += 1
    return bins


def _estimate_f0_per_frame_512(g_unit_frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate voicing flag and F0 (Hz) on unit-gain GT 512-sample frames via normalized autocorrelation."""
    n_f, n_fft = g_unit_frames.shape
    lag_lo = int(SAMPLE_RATE / 400.0)  # 55
    lag_hi = int(SAMPLE_RATE / 75.0)  # 294
    voiced = np.zeros(n_f, dtype=bool)
    f0_hz = np.zeros(n_f, dtype=np.float64)

    rms = np.sqrt(np.mean(g_unit_frames ** 2, axis=1))
    for t in range(n_f):
        if rms[t] < 0.015:
            continue
        seg0 = g_unit_frames[t] - float(np.mean(g_unit_frames[t]))
        best_r = 0.0
        best_lag = 0
        # Prefix/suffix cumulative energies for O(N) normalized lag autocorrelation
        sq = seg0 * seg0
        csum = np.concatenate(([0.0], np.cumsum(sq)))
        ac_full = np.correlate(seg0, seg0, mode="full")[n_fft - 1 :]
        for lag in range(lag_lo, lag_hi + 1):
            e1 = csum[n_fft - lag]
            e2 = csum[n_fft] - csum[lag]
            denom = np.sqrt(e1 * e2)
            if denom < 1e-9:
                continue
            r = float(ac_full[lag] / denom)
            if r > best_r:
                best_r = r
                best_lag = lag
        if best_r >= 0.65 and best_lag > 0:
            voiced[t] = True
            f0_hz[t] = SAMPLE_RATE / float(best_lag)
    return voiced, f0_hz


def harmonic_phase_curvature_error(
    cand: np.ndarray, gt: np.ndarray, gt_unit: np.ndarray | None = None
) -> dict:
    """Measure circular harmonic phase-curvature error on strongly voiced unit-gain GT frames.

    Curvature C_h = wrap(phi_{h-1} - 2*phi_h + phi_{h+1}) cancels global polarity flips
    and linear phase from time shifts. Uses 1024-pt periodic Hann, harmonics h=2..12,
    and weakest-triplet power weighting.
    """
    length = min(len(cand), len(gt))
    c = np.asarray(cand[:length], dtype=np.float64)
    g = np.asarray(gt[:length], dtype=np.float64)
    g_ref = g if gt_unit is None else np.asarray(gt_unit[:length], dtype=np.float64)
    n_fft, hop = 1024, 256
    if length < n_fft:
        return dict(voiced_frames=0, weighted_err=float("nan"))

    n_frames = (length - n_fft) // hop + 1
    idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
    g_ref_frames = g_ref[idx]
    sc = _hann_complex_spec(c, n_fft, hop)
    sg = _hann_complex_spec(g, n_fft, hop)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
    df = SAMPLE_RATE / n_fft

    num = 0.0
    den = 0.0
    voiced_count = 0
    lag_lo, lag_hi = int(SAMPLE_RATE / 400.0), int(SAMPLE_RATE / 75.0)
    for t in range(n_frames):
        seg = g_ref_frames[t]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms < 0.03:
            continue
        seg0 = seg - seg.mean()
        ac = np.correlate(seg0, seg0, mode="full")[n_fft - 1 :]
        if ac[0] < 1e-8:
            continue
        ac /= ac[0]
        peak_rel = int(np.argmax(ac[lag_lo : lag_hi + 1]))
        peak_val = float(ac[lag_lo + peak_rel])
        if peak_val < 0.65:
            continue
        f0 = SAMPLE_RATE / float(lag_lo + peak_rel)
        voiced_count += 1
        h_bins = []
        for h in range(1, 14):
            target_k = int(round(h * f0 / df))
            if target_k < 2 or target_k >= len(freqs) - 2:
                h_bins.append(None)
                continue
            lo = max(1, target_k - 2)
            hi = min(len(freqs) - 1, target_k + 3)
            k_best = lo + int(np.argmax(np.abs(sg[t, lo:hi])))
            h_bins.append(k_best)

        for h in range(2, 13):
            k_prev, k_cur, k_next = h_bins[h - 2], h_bins[h - 1], h_bins[h]
            if k_prev is None or k_cur is None or k_next is None:
                continue
            w = float(min(abs(sg[t, k_prev]) ** 2, abs(sg[t, k_cur]) ** 2, abs(sg[t, k_next]) ** 2))
            if w <= 1e-12:
                continue
            curv_g = np.angle(sg[t, k_prev]) - 2.0 * np.angle(sg[t, k_cur]) + np.angle(sg[t, k_next])
            curv_c = np.angle(sc[t, k_prev]) - 2.0 * np.angle(sc[t, k_cur]) + np.angle(sc[t, k_next])
            err = float(1.0 - np.cos(curv_c - curv_g))
            num += w * err
            den += w

    return dict(voiced_frames=voiced_count, weighted_err=float(num / den) if den > 0 else float("nan"))


def low_band_envelope_mod_2_20hz(
    cand: np.ndarray, gt: np.ndarray, gt_unit: np.ndarray | None = None
) -> dict:
    """Compare 2-20 Hz modulation of 50-500 Hz band energy on unit-gain GT quiet/unvoiced frames."""
    length = min(len(cand), len(gt))
    c = np.asarray(cand[:length], dtype=np.float64)
    g = np.asarray(gt[:length], dtype=np.float64)
    g_ref = g if gt_unit is None else np.asarray(gt_unit[:length], dtype=np.float64)
    n_fft, hop = 512, 128
    pc = _hann_power_spec(c, n_fft, hop)
    pg = _hann_power_spec(g, n_fft, hop)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)
    band = (freqs >= 50.0) & (freqs <= 500.0)
    ec = pc[:, band].sum(axis=1)
    eg = pg[:, band].sum(axis=1)

    n_f = pg.shape[0]
    idx = np.arange(n_fft)[None, :] + np.arange(n_f)[:, None] * hop
    g_pad = np.pad(g_ref, (0, max(0, idx[-1, -1] + 1 - len(g_ref))))
    gf = g_pad[idx]
    rms = np.sqrt(np.mean(gf ** 2, axis=1))
    zcr = np.mean(np.diff(np.signbit(gf), axis=1), axis=1)
    mask = (rms < 0.015) | (zcr > 0.20)

    def mod_stats(env: np.ndarray) -> tuple[float, float]:
        n_m = int(mask.sum())
        if n_m < 16:
            return 0.0, -180.0
        amp = np.sqrt(np.maximum(env, 1e-18))
        mean_val = float(amp[mask].mean())
        if mean_val < 1e-12:
            return 0.0, -180.0
        x0 = (amp - mean_val) * mask.astype(np.float64)
        mod_f = np.fft.rfftfreq(len(x0), hop / SAMPLE_RATE)
        spec_pow = np.abs(np.fft.rfft(x0)) ** 2
        m2_20 = (mod_f >= 2.0) & (mod_f <= 20.0)
        tot = float(spec_pow[1:].sum())
        ratio = float(spec_pow[m2_20].sum() / max(tot, 1e-18))
        n_tot = len(x0)
        band_ms = (2.0 * float(spec_pow[m2_20].sum())) / (n_tot * max(1, n_m))
        mod_rms_db = float(10.0 * np.log10(max(band_ms, 1e-18)))
        return ratio, mod_rms_db

    c_ratio, c_db = mod_stats(ec)
    g_ratio, g_db = mod_stats(eg)
    return dict(
        cand_mod_ratio=c_ratio,
        gt_mod_ratio=g_ratio,
        cand_mod_rms_dbfs=c_db,
        gt_mod_rms_dbfs=g_db,
        delta_mod_rms_db=c_db - g_db,
        quiet_unvoiced_frames=int(mask.sum()),
    )


def audit_pair(cand: np.ndarray, gt: np.ndarray, gt_unit: np.ndarray | None = None) -> dict:
    """Compare a rendered waveform against matched ground truth.

    When `gt_unit` (unscaled unit-gain GT) is supplied, ALL quiet, voicing, and fricative masks
    are derived from `gt_unit` so a loud candidate lowering `shared_gain` never shifts frame masks.
    """
    length = min(len(cand), len(gt))
    c = np.asarray(cand[:length], dtype=np.float64)
    g = np.asarray(gt[:length], dtype=np.float64)
    g_ref = g if gt_unit is None else np.asarray(gt_unit[:length], dtype=np.float64)
    out = {}
    for n_fft, hop in ((2048, 256), (8192, 512)):
        pc = _hann_power_spec(c, n_fft, hop)
        pg = _hann_power_spec(g, n_fft, hop)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / SAMPLE_RATE)

        n_frames = pg.shape[0]
        idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
        g_padded = np.pad(g_ref, (0, max(0, idx[-1, -1] + 1 - len(g_ref))))
        gt_rms = np.sqrt(np.mean(g_padded[idx] ** 2, axis=1))
        quiet = gt_rms < 0.01
        subsets = [("all", np.ones(n_frames, dtype=bool))]
        if quiet.any():
            subsets.append(("quiet", quiet))

        res = {}
        for label, mask in subsets:
            mc = pc[mask].mean(axis=0)
            mg = pg[mask].mean(axis=0)
            prom_c = _local_prominence_db(mc)
            prom_g = _local_prominence_db(mg)
            excess = prom_c - prom_g
            i5512 = n_fft // 4
            i11025 = n_fft // 2
            i1378 = n_fft // 16
            i344 = n_fft // 64
            worst_k = int(np.argmax(excess))
            hi = (freqs >= 6000.0) & (freqs <= 11025.0)
            res[label] = dict(
                frames=int(mask.sum()),
                excess_344_db=float(excess[i344]),
                excess_1378_db=float(excess[i1378]),
                excess_5512_db=float(excess[i5512]),
                excess_11025_db=float(excess[i11025]),
                level_5512_dbfs=float(10.0 * np.log10(max(mc[i5512], 1e-18))),
                level_11025_dbfs=float(10.0 * np.log10(max(mc[i11025], 1e-18))),
                worst_freq_hz=float(freqs[worst_k]),
                worst_excess_db=float(excess[worst_k]),
                band_6_11k_cand_db=float(10.0 * np.log10(max(mc[hi].mean(), 1e-18))),
                band_6_11k_gt_db=float(10.0 * np.log10(max(mg[hi].mean(), 1e-18))),
            )
        out[f"fft_{n_fft}"] = res

    # 512/128 (5.80 ms/frame) time-local detectors:
    # - Confirmed tonal events (zero-false-positive gate):
    #   (1) sustained quiet tones (>=18 quiet windows, any bin, >6 dB prominence excess, >-85 dBFS)
    #   (2) short quiet whistles (4..17 quiet windows at 1378/5512/11025 Hz, >10 dB prom excess, >-70 dBFS, >GT+10 dB)
    #   (3) coherent speech-overlaid whine (18-window runs at 1378/5512/11025 Hz, coherent level >-60 dBFS & >GT+10 dB,
    #       median prom excess >6 dB, phase coherence >=0.90, >=12 windows unvoiced or >1 bin from GT pitch harmonic)
    # - Legacy diagnostics: all-frame events_gt6db, grid_aligned_events_gt6db, and fricative_whistles_20_80ms.
    loc_fft, loc_hop = 512, 128
    zc_loc = _hann_scaled_complex_spec(c, loc_fft, loc_hop)
    pc_loc = zc_loc.real ** 2 + zc_loc.imag ** 2
    pg_loc = _hann_power_spec(g, loc_fft, loc_hop)
    min_consec_100 = max(1, int(np.ceil(0.100 * SAMPLE_RATE / loc_hop)))  # 18 frames
    df512 = SAMPLE_RATE / float(loc_fft)

    local_events = 0
    grid_events = 0
    fric_whistles = 0
    conf_sustained_quiet = 0
    conf_short_quiet = 0
    conf_speech_whine = 0

    n_f = pc_loc.shape[0]
    if n_f >= 4:
        pc_db = 10.0 * np.log10(np.maximum(pc_loc, 1e-18))
        pg_db = 10.0 * np.log10(np.maximum(pg_loc, 1e-18))
        ex_frames = _local_prominence_db(pc_loc) - _local_prominence_db(pg_loc)

        idx = np.arange(loc_fft)[None, :] + np.arange(n_f)[:, None] * loc_hop
        g_pad = np.pad(g_ref, (0, max(0, idx[-1, -1] + 1 - len(g_ref))))
        gf = g_pad[idx]
        rms_unit = np.sqrt(np.mean(gf ** 2, axis=1))
        zcr_unit = np.mean(np.diff(np.signbit(gf), axis=1), axis=1)
        quiet512 = rms_unit < 0.01

        qual = (ex_frames > 6.0) & (pc_db > -85.0)
        narrow_prom_c = _local_prominence_db(pc_loc, guard=2, outer=5)
        if n_f >= min_consec_100:
            local_events = _count_contiguous_runs(qual, min_consec_100)
            gbins = sorted(_grid_bins(loc_fft))
            grid_events = _count_contiguous_runs(qual[:, gbins], min_consec_100)
            # (1) Confirmed sustained quiet tones across all bins:
            # require excess bin energy over GT (>6 dB), narrowband line sharpness (guard=2, outer=5 >6 dB),
            # AND phase coherence >=0.85 (with +/-20 Hz offset compensation) so band-limited noise never triggers.
            sustained_q_mask = qual & ((pc_db - pg_db) > 6.0) & (narrow_prom_c > 6.0) & quiet512[:, None]
            df_q = np.linspace(-20.0, 20.0, 17, dtype=np.float64)
            rot_q, nyq_q = _precompute_coherence_basis(min_consec_100, loc_hop, df_q)
            conf_sustained_quiet = _count_coherent_sustained_runs(
                sustained_q_mask, zc_loc, pc_loc, pc_db, min_consec_100, loc_fft, loc_hop, rot_q, nyq_q, r2_thresh=0.85
            )

        # (2) Confirmed short quiet whistles at 1378.125 / 5512.5 / 11025 Hz (4..17 frames).
        # Require two-sided narrowband sidelobe peak (>10 dB above BOTH left [k-4..k-2] and right [k+2..k+4] means)
        # so band-limited quiet noise around 1378 Hz never false-triggers while pure short whistles pass cleanly.
        tbins = list(TARGET_GRID_BINS_512)
        n_bins = pc_loc.shape[1]
        two_sided_t = np.empty((n_f, len(tbins)), dtype=np.float64)
        for j, k in enumerate(tbins):
            l_sl = slice(max(0, k - 4), max(0, k - 1))
            r_sl = slice(min(n_bins, k + 2), min(n_bins, k + 5))
            l_db = 10.0 * np.log10(np.maximum(pc_loc[:, l_sl].mean(axis=1), 1e-18)) if l_sl.stop > l_sl.start else np.full(n_f, -180.0)
            r_db = 10.0 * np.log10(np.maximum(pc_loc[:, r_sl].mean(axis=1), 1e-18)) if r_sl.stop > r_sl.start else np.full(n_f, -180.0)
            two_sided_t[:, j] = pc_db[:, k] - np.maximum(l_db, r_db)
        short_q_mask = (
            (ex_frames[:, tbins] > 10.0)
            & (two_sided_t > 10.0)
            & (pc_db[:, tbins] > -70.0)
            & ((pc_db[:, tbins] - pg_db[:, tbins]) > 10.0)
            & quiet512[:, None]
        )
        conf_short_quiet = _count_contiguous_runs(short_q_mask, min_consec=4, max_consec=min_consec_100 - 1)

        # (3) Confirmed coherent speech-overlaid whine at 1378.125 / 5512.5 / 11025 Hz (18-window runs).
        # Compensates phase drift across +/-10 Hz (2.5 Hz grid) on BOTH interior bins AND real-only Nyquist
        # (via exact 2-DOF real-sinusoid projection) so near-grid tones (e.g. 5507.5 Hz, 11015 Hz) are caught.
        if n_f >= min_consec_100:
            voiced512, f0_512 = _estimate_f0_per_frame_512(gf)
            n_win = n_f - min_consec_100 + 1
            whine_flags = np.zeros((n_win, len(tbins)), dtype=bool)
            df_offsets_hz = np.array([-10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0], dtype=np.float64)
            rotors, nyq_bases = _precompute_coherence_basis(min_consec_100, loc_hop, df_offsets_hz)
            for j, k in enumerate(tbins):
                f_k = k * df512
                nonharm = np.ones(n_f, dtype=bool)
                for t in range(n_f):
                    if voiced512[t]:
                        h_near = max(1, int(round(f_k / f0_512[t])))
                        if abs(f_k - h_near * f0_512[t]) <= df512:
                            nonharm[t] = False
                zk = zc_loc[:, k]
                pgk = pg_loc[:, k]
                exk = ex_frames[:, k]
                for t in range(n_win):
                    sl = slice(t, t + min_consec_100)
                    if int(nonharm[sl].sum()) < 12:
                        continue
                    if float(np.median(exk[sl])) <= 6.0:
                        continue
                    r2, coh_amp = _window_tone_coherence_and_amp(zk[sl], k, loc_fft, loc_hop, rotors, nyq_bases)
                    if r2 < 0.81:
                        continue
                    coh_db = float(20.0 * np.log10(max(coh_amp, 1e-9)))
                    if coh_db <= -60.0:
                        continue
                    gt_db = float(10.0 * np.log10(max(float(pgk[sl].mean()), 1e-18)))
                    if coh_db <= gt_db + 10.0:
                        continue
                    whine_flags[t, j] = True
            conf_speech_whine = _count_contiguous_runs(whine_flags, min_consec=1)

        # Fricative whistles (20..99 ms, >10 dB prom excess, >-70 dBFS, >=2.5 kHz) inside unit-gain GT fricatives
        fric_mask = (rms_unit > 0.01) & (zcr_unit > 0.25)
        if fric_mask.any():
            freqs512 = np.fft.rfftfreq(loc_fft, 1.0 / SAMPLE_RATE)
            hi_bins = freqs512 >= 2500.0
            w_qual = (ex_frames > 10.0) & (pc_db > -70.0) & fric_mask[:, None] & hi_bins[None, :]
            fric_whistles = _count_contiguous_runs(w_qual, min_consec=4, max_consec=min_consec_100 - 1)

    confirmed_total = conf_sustained_quiet + conf_short_quiet + conf_speech_whine
    out["local_100ms"] = dict(
        n_fft=loc_fft,
        hop=loc_hop,
        min_consec_frames=min_consec_100,
        events_gt6db=local_events,
        grid_aligned_events_gt6db=grid_events,
        fricative_whistles_20_80ms=fric_whistles,
        confirmed_sustained_quiet_tones=conf_sustained_quiet,
        confirmed_short_quiet_whistles=conf_short_quiet,
        confirmed_speech_whine=conf_speech_whine,
        confirmed_tonal_events=confirmed_total,
    )
    out["harmonic_curvature"] = harmonic_phase_curvature_error(c, g, gt_unit=g_ref)
    out["low_band_am_2_20hz"] = low_band_envelope_mod_2_20hz(c, g, gt_unit=g_ref)
    return out


def audit_corpus(
    pairs: list[tuple[str, np.ndarray, np.ndarray]],
    gt_unit_waves: list[np.ndarray] | None = None,
) -> dict:
    if gt_unit_waves is not None and len(gt_unit_waves) != len(pairs):
        raise ValueError(f"gt_unit_waves length {len(gt_unit_waves)} != pairs length {len(pairs)}")
    per_item = [
        dict(id=uid, **audit_pair(c, g, gt_unit=None if gt_unit_waves is None else gt_unit_waves[i]))
        for i, (uid, c, g) in enumerate(pairs)
    ]
    summary = {}
    for fft_key in ("fft_2048", "fft_8192"):
        summary[fft_key] = {}
        for sub in ("all", "quiet"):
            vals = [it[fft_key][sub] for it in per_item if sub in it[fft_key]]
            if not vals:
                continue
            summary[fft_key][sub] = dict(
                total_frames=int(sum(v["frames"] for v in vals)),
                mean_excess_344_db=float(np.mean([v["excess_344_db"] for v in vals])),
                mean_excess_1378_db=float(np.mean([v["excess_1378_db"] for v in vals])),
                mean_excess_5512_db=float(np.mean([v["excess_5512_db"] for v in vals])),
                max_excess_5512_db=float(np.max([v["excess_5512_db"] for v in vals])),
                mean_excess_11025_db=float(np.mean([v["excess_11025_db"] for v in vals])),
                max_excess_11025_db=float(np.max([v["excess_11025_db"] for v in vals])),
                mean_worst_excess_db=float(np.mean([v["worst_excess_db"] for v in vals])),
                max_worst_excess_db=float(np.max([v["worst_excess_db"] for v in vals])),
                mean_band_6_11k_delta_db=float(
                    np.mean([v["band_6_11k_cand_db"] - v["band_6_11k_gt_db"] for v in vals])
                ),
            )
    summary["local_100ms"] = dict(
        n_fft=512,
        hop=128,
        min_consec_frames=max(1, int(np.ceil(0.100 * SAMPLE_RATE / 128))),
        total_events_gt6db=int(sum(it["local_100ms"]["events_gt6db"] for it in per_item)),
        total_grid_aligned_events_gt6db=int(sum(it["local_100ms"]["grid_aligned_events_gt6db"] for it in per_item)),
        total_fricative_whistles_20_80ms=int(sum(it["local_100ms"]["fricative_whistles_20_80ms"] for it in per_item)),
        confirmed_sustained_quiet_tones=int(sum(it["local_100ms"]["confirmed_sustained_quiet_tones"] for it in per_item)),
        confirmed_short_quiet_whistles=int(sum(it["local_100ms"]["confirmed_short_quiet_whistles"] for it in per_item)),
        confirmed_speech_whine=int(sum(it["local_100ms"]["confirmed_speech_whine"] for it in per_item)),
        confirmed_tonal_events=int(sum(it["local_100ms"]["confirmed_tonal_events"] for it in per_item)),
    )
    curvs = [it["harmonic_curvature"]["weighted_err"] for it in per_item if np.isfinite(it["harmonic_curvature"]["weighted_err"])]
    summary["harmonic_curvature"] = dict(
        mean_weighted_err=float(np.mean(curvs)) if curvs else float("nan"),
        total_voiced_frames=int(sum(it["harmonic_curvature"]["voiced_frames"] for it in per_item)),
    )
    summary["low_band_am_2_20hz"] = dict(
        mean_cand_mod_ratio=float(np.mean([it["low_band_am_2_20hz"]["cand_mod_ratio"] for it in per_item])),
        mean_gt_mod_ratio=float(np.mean([it["low_band_am_2_20hz"]["gt_mod_ratio"] for it in per_item])),
        mean_cand_mod_rms_dbfs=float(np.mean([it["low_band_am_2_20hz"]["cand_mod_rms_dbfs"] for it in per_item])),
        mean_gt_mod_rms_dbfs=float(np.mean([it["low_band_am_2_20hz"]["gt_mod_rms_dbfs"] for it in per_item])),
        mean_delta_mod_rms_db=float(np.mean([it["low_band_am_2_20hz"]["delta_mod_rms_db"] for it in per_item])),
    )
    return dict(count=len(per_item), summary=summary, items=per_item)
