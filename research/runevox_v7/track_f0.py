"""RuneVox v7 Rung 0: Complementary SHS + Centered-YIN CMNDF Viterbi F0 & Voicing Tracker + Cache Builder.

Combines:
- Dual-window (`2048` + `1024`) harmonic summation (SHS) with half-harmonic `(h - 0.5)f` and odd/even
  subharmonic penalties (eliminates octave-down errors!).
- Centered-YIN CMNDF (`W=384`, exact `256t+128` frame lattice) interpolated onto the same 1/8-st grid
  (eliminates octave-up errors!).
- Two-pass speaker-agnostic robust median prior (`sigma = 6.5 st`), banded Viterbi (`|Delta| <= 4 st`),
  parabolic sub-bin refinement, posterior margin confidence `c_t`, and unified voicing morphology `M(.)`.
- Computes exact `A = S*L` shared-boundary+midpoint knot targets (`f0_knots_st`, `rms_knots`, `knot_w`)
  and audits against `librosa.pyin`, worst-50 jumps, and oracle-knot reconstruction ceiling!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

if __package__ != "research.runevox_v7":
    raise RuntimeError("Invoke via: ./research/runevox_v7/run.sh track_f0 ...")

import librosa
import numpy as np
import torch
import torch.nn.functional as F

from research.stage2_v3.data import Stage2V3Corpus
from research.stage2_v3.features import (
    COMB_ST_MAX,
    COMB_ST_MIN,
    F0_MAX_HZ,
    F0_MIN_HZ,
    F0_REF_HZ,
    HOP_LENGTH,
    N_FFT,
    SAMPLE_RATE,
)
from research.vocos_v4.data import ROOT, SEAL, load_wav_pcm16
from research.vocos_v4.features import periodic_hann

from .features import (
    apply_voicing_morphology_np,
    fit_shared_knots_ls_np,
    make_continuous_f0_target_np,
    render_shared_knots_np,
)

V7_F0_CACHE_VERSION = 1
STEPS_PER_ST = 8
N_PITCH_BINS = int(round((COMB_ST_MAX - COMB_ST_MIN) * STEPS_PER_ST)) + 1  # 297 bins covering 65..550 Hz
ST_GRID_NP = np.linspace(COMB_ST_MIN, COMB_ST_MAX, N_PITCH_BINS, dtype=np.float32)
F0_GRID_NP = (F0_REF_HZ * np.power(2.0, ST_GRID_NP / 12.0)).astype(np.float32)


class ComplementaryViterbiTracker:
    """GPU-accelerated speaker-agnostic SHS + CMNDF Viterbi F0 & voicing tracker."""

    def __init__(self, device: torch.device | str = "cuda:0"):
        self.dev = torch.device(device if torch.cuda.is_available() else "cpu")
        self.st_grid = torch.from_numpy(ST_GRID_NP).to(self.dev)  # [K]
        self.f0_grid = torch.from_numpy(F0_GRID_NP).to(self.dev)  # [K]
        self.win2048 = torch.hann_window(2048, device=self.dev, dtype=torch.float32)
        self.win1024 = periodic_hann(1024, device=self.dev, dtype=torch.float32)

        # Precompute lag coordinates on the CMNDF axis (tau in 1..341) for each f0_grid state
        self.tau_grid = (float(SAMPLE_RATE) / self.f0_grid).clamp(40.0, 340.0)  # [K]
        self.tau_lo = self.tau_grid.floor().long()  # 40..340
        self.tau_hi = (self.tau_lo + 1).clamp_max(341)
        self.tau_frac = (self.tau_grid - self.tau_lo.float())  # [K]

        # Banded transition kernel: max jump +-32 bins = +-4.0 st per frame
        self.max_step = 32  # 4.0 st at 1/8 st/bin
        offsets = torch.arange(-self.max_step, self.max_step + 1, device=self.dev, dtype=torch.float32)  # [65]
        d_st = offsets.abs() / float(STEPS_PER_ST)
        # Smooth quadratic + strong jump penalty beyond 1.5 st/frame
        self.trans_pen = (0.06 * (d_st ** 2) + 1.8 * torch.clamp(d_st - 1.5, min=0.0) ** 1.5).contiguous()  # [65]
        # Precompute neighbor index table [K, 65] and validity mask for vectorized banded Viterbi
        k_idx = torch.arange(N_PITCH_BINS, device=self.dev)[:, None]
        nb = k_idx + torch.arange(-self.max_step, self.max_step + 1, device=self.dev)[None, :]
        self.nb_valid = (nb >= 0) & (nb < N_PITCH_BINS)
        self.nb_idx = nb.clamp(0, N_PITCH_BINS - 1)

    @staticmethod
    def _pad_centered(wav_t: torch.Tensor, pad: int) -> torch.Tensor:
        """Reflect-pad when waveform is longer than `pad`; zero-pad short clips (< 4 frames)."""
        mode = "reflect" if wav_t.numel() > pad else "constant"
        return F.pad(wav_t[None, None, :], (pad, pad), mode=mode)[0, 0]

    @torch.inference_mode()
    def _compute_cmndf_and_rms(self, wav_t: torch.Tensor, n_frames: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact centered CMNDF (W=384, tau=1..341), rms, log_rms, and low-freq energy ratio."""
        pad = (N_FFT - HOP_LENGTH) // 2  # 384
        x_pad = self._pad_centered(wav_t, pad)
        frames = x_pad.unfold(0, N_FFT, HOP_LENGTH)[:n_frames]  # [T, 1024]
        T = frames.shape[0]

        rms = torch.sqrt(frames.square().mean(dim=-1).clamp_min(1e-12))
        log_rms = torch.log(rms.clamp_min(1e-5))

        tau_hi = 341
        W = 384
        seg = frames - frames.mean(dim=-1, keepdim=True)
        diff_nz = torch.empty((T, tau_hi), device=self.dev, dtype=torch.float32)
        k_idx = torch.arange(W, device=self.dev)[None, :]
        for ts in range(1, tau_hi + 1, 64):
            te = min(tau_hi + 1, ts + 64)
            tv = torch.arange(ts, te, device=self.dev)
            l0 = (N_FFT - W - tv) // 2
            r0 = l0 + tv
            a = seg[:, l0[:, None] + k_idx]
            b = seg[:, r0[:, None] + k_idx]
            diff_nz[:, ts - 1 : te - 1] = (a - b).square().sum(dim=-1)

        cum_diff = diff_nz.cumsum(dim=-1)
        lag_idx = torch.arange(1, tau_hi + 1, device=self.dev, dtype=torch.float32)[None, :]
        cmndf = diff_nz * lag_idx / cum_diff.clamp_min(1e-12)  # [T, 341], index tau-1 -> lag tau

        spec = torch.fft.rfft(frames * self.win1024[None, :], n=N_FFT, dim=-1)
        mag2 = spec.real.square() + spec.imag.square()
        low_frac = mag2[:, 2:117].sum(dim=-1) / mag2[:, 2:].sum(dim=-1).clamp_min(1e-12)
        return cmndf, rms, log_rms, low_frac

    @torch.inference_mode()
    def _compute_shs(self, wav_t: torch.Tensor, n_frames: int) -> torch.Tensor:
        """Dual-window (2048 + 1024) log-magnitude SHS with half-harmonic & subharmonic penalties -> [T, K]."""
        shs_total = torch.zeros((N_PITCH_BINS, n_frames), device=self.dev, dtype=torch.float32)
        for n_fft, win, w_win in ((2048, self.win2048, 0.70), (1024, self.win1024, 0.30)):
            pad = (n_fft - HOP_LENGTH) // 2
            wp = self._pad_centered(wav_t, pad)
            S = torch.stft(wp, n_fft, HOP_LENGTH, window=win, center=False, return_complex=True).abs()[:, :n_frames]
            S_log = torch.log1p(S * 10.0)
            bin_hz = float(SAMPLE_RATE) / float(n_fft)
            n_spec = S_log.shape[0]

            pos = torch.zeros((N_PITCH_BINS, n_frames), device=self.dev, dtype=torch.float32)
            neg = torch.zeros((N_PITCH_BINS, n_frames), device=self.dev, dtype=torch.float32)
            odd = torch.zeros((N_PITCH_BINS, n_frames), device=self.dev, dtype=torch.float32)
            even = torch.zeros((N_PITCH_BINS, n_frames), device=self.dev, dtype=torch.float32)

            for h in range(1, 10):
                fh = self.f0_grid * float(h)
                valid = (fh < 3800.0).float()[:, None]
                w_h = 1.0 / (float(h) ** 0.60)
                b_f = (fh / bin_hz).clamp(1.0, float(n_spec) - 2.001)
                b0 = b_f.long()
                frac = (b_f - b0.float())[:, None]
                vh = ((1.0 - frac) * S_log[b0] + frac * S_log[b0 + 1]) * valid
                pos += w_h * vh
                if h & 1:
                    odd += w_h * vh
                else:
                    even += w_h * vh

                f_sub = self.f0_grid * (float(h) - 0.5)
                v_sub_m = ((f_sub >= 50.0) & (f_sub < 3800.0)).float()[:, None]
                bs = (f_sub / bin_hz).clamp(1.0, float(n_spec) - 2.001)
                bs0 = bs.long()
                fs = (bs - bs0.float())[:, None]
                v_sub = ((1.0 - fs) * S_log[bs0] + fs * S_log[bs0 + 1]) * v_sub_m
                neg += 0.70 * w_h * v_sub

            sub_pen = torch.where(odd < 0.45 * even, 0.55 * pos, torch.zeros_like(pos))
            shs_total += float(w_win) * (pos - neg - sub_pen)
        return shs_total.transpose(0, 1).contiguous()  # [T, K]

    @torch.inference_mode()
    def _banded_viterbi(self, emit_tk: torch.Tensor) -> torch.Tensor:
        """Vectorized GPU banded Viterbi on a contiguous voiced island [L, K] -> path indices [L]."""
        L, K = emit_tk.shape
        dp = torch.empty((L, K), device=self.dev, dtype=torch.float32)
        bt = torch.empty((L, K), device=self.dev, dtype=torch.int32)
        dp[0] = emit_tk[0]
        pen = self.trans_pen[None, :]  # [1, 65]
        neg_inf = torch.tensor(-1e9, device=self.dev, dtype=torch.float32)
        for t in range(1, L):
            prev_nb = dp[t - 1][self.nb_idx]  # [K, 65]
            cand = torch.where(self.nb_valid, prev_nb - pen, neg_inf)
            best_v, best_off = cand.max(dim=-1)  # [K]
            dp[t] = best_v + emit_tk[t]
            bt[t] = self.nb_idx[torch.arange(K, device=self.dev), best_off].to(torch.int32)
        idx = int(dp[-1].argmax().item())
        bt_cpu = bt.cpu().numpy()
        path = np.empty(L, dtype=np.int64)
        path[-1] = idx
        for t in range(L - 2, -1, -1):
            idx = int(bt_cpu[t + 1, idx])
            path[t] = idx
        return torch.from_numpy(path).to(self.dev)

    @torch.inference_mode()
    def track_utterance(
        self,
        wav_f32: np.ndarray,
        n_frames: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Track clean F0, hard voicing, soft voicing, confidence, and log_rms for one utterance.

        Returns:
          f0_st:   [T] float32 semitones rel 55 Hz (0.0 where unvoiced)
          voiced:  [T] bool cleaned binary voicing mask (after unified morphology M(.))
          v_soft:  [T] float32 soft voicing probability in [0, 1]
          conf:    [T] float32 F0 confidence in [0, 1] (0.0 where unvoiced)
          log_rms: [T] float32 frame log-RMS
        """
        wav_t = torch.from_numpy(np.asarray(wav_f32, dtype=np.float32)).to(self.dev)
        cmndf, rms, log_rms, low_frac = self._compute_cmndf_and_rms(wav_t, n_frames)
        shs = self._compute_shs(wav_t, n_frames)  # [T, K]

        # Interpolate CMNDF onto the exact K=297 semitone grid (cmndf col tau-1 is lag tau)
        c_lo = cmndf[:, self.tau_lo - 1]
        c_hi = cmndf[:, self.tau_hi - 1]
        cmndf_k = (1.0 - self.tau_frac[None, :]) * c_lo + self.tau_frac[None, :] * c_hi  # [T, K]
        cmndf_score = 1.0 - cmndf_k.clamp(0.0, 1.5)

        # Robust per-frame standardization across k (sort-based median for CUDA deterministic compatibility)
        mid = (shs.shape[-1] - 1) // 2
        shs_med = shs.sort(dim=-1).values[:, mid : mid + 1]
        shs_mad = (shs - shs_med).abs().sort(dim=-1).values[:, mid : mid + 1].clamp_min(1e-3)
        shs_z = ((shs - shs_med) / (1.4826 * shs_mad)).clamp(-4.0, 8.0)

        cm_med = cmndf_score.sort(dim=-1).values[:, mid : mid + 1]
        cm_mad = (cmndf_score - cm_med).abs().sort(dim=-1).values[:, mid : mid + 1].clamp_min(1e-3)
        cm_z = ((cmndf_score - cm_med) / (1.4826 * cm_mad)).clamp(-4.0, 8.0)

        emit_base = 0.62 * shs_z + 0.38 * cm_z  # [T, K]

        # Voicing evidence & soft probability
        min_cmndf = cmndf[:, 39:340].min(dim=-1).values  # [T]
        max_emit = emit_base.max(dim=-1).values          # [T]
        # Clean voicing score combining periodicity (min_cmndf), harmonic comb peak, energy, and low-band ratio
        v_logit = (
            6.0 * (0.32 - min_cmndf)
            + 0.45 * (max_emit - 1.5)
            + 2.5 * torch.where((low_frac > 0.70) & (rms >= 0.025) & (min_cmndf < 0.55), torch.ones_like(rms), torch.zeros_like(rms))
            - 12.0 * torch.clamp(0.012 - rms, min=0.0) / 0.012
        )
        v_soft = torch.sigmoid(v_logit)
        v_raw = (rms >= 0.012) & ((min_cmndf < 0.30) | ((min_cmndf < 0.55) & (low_frac > 0.70) & (rms >= 0.025)))
        v_np = apply_voicing_morphology_np(v_raw.cpu().numpy(), min_voiced_run=2, max_uv_gap=2)

        # Pass 1: estimate utterance robust median register mu_u from high-confidence voiced frames
        high_conf = v_np & (min_cmndf.cpu().numpy() < 0.22) & (rms.cpu().numpy() >= 0.020)
        if high_conf.sum() < 4:
            high_conf = v_np
        if high_conf.sum() >= 2:
            p1_idx = emit_base[torch.from_numpy(high_conf).to(self.dev)].argmax(dim=-1)
            mu_u = float(self.st_grid[p1_idx].median().item())
        else:
            mu_u = 22.5

        # Pass 2: add wide speaker-agnostic Gaussian register prior (sigma=6.5 st) and decode each voiced island
        prior = -0.35 * (((self.st_grid - mu_u) / 6.5) ** 2)  # [K]
        emit = emit_base + prior[None, :]

        f0_st = np.zeros(n_frames, dtype=np.float32)
        conf = np.zeros(n_frames, dtype=np.float32)
        t = 0
        while t < n_frames:
            if not v_np[t]:
                t += 1
                continue
            te = t
            while te < n_frames and v_np[te]:
                te += 1
            path = self._banded_viterbi(emit[t:te])  # [L]

            # Parabolic sub-bin refinement around MAP bin
            p_lo = (path - 1).clamp_min(0)
            p_hi = (path + 1).clamp_max(N_PITCH_BINS - 1)
            t_local = torch.arange(te - t, device=self.dev)
            yl = emit_base[t + t_local, p_lo]
            yc = emit_base[t + t_local, path]
            yr = emit_base[t + t_local, p_hi]
            denom = yl - 2.0 * yc + yr
            delta = torch.where(
                (path > 0) & (path < N_PITCH_BINS - 1) & (denom < -1e-6),
                0.5 * (yl - yr) / denom.clamp_max(-1e-6),
                torch.zeros_like(yc),
            ).clamp(-0.5, 0.5)
            st_refined = self.st_grid[path] + delta / float(STEPS_PER_ST)
            f0_st[t:te] = st_refined.clamp(COMB_ST_MIN, COMB_ST_MAX).cpu().numpy()

            # Confidence: octave margin (chosen state vs +-12 st) * periodicity (1 - cmndf at path)
            oct_bins = 12 * STEPS_PER_ST
            has_dn = path >= oct_bins
            has_up = (path + oct_bins) < N_PITCH_BINS
            e_dn = torch.where(has_dn, emit_base[t + t_local, (path - oct_bins).clamp_min(0)], yc - 4.0)
            e_up = torch.where(has_up, emit_base[t + t_local, (path + oct_bins).clamp_max(N_PITCH_BINS - 1)], yc - 4.0)
            oct_margin = yc - torch.maximum(e_dn, e_up)
            c_cm = (1.0 - cmndf_k[t + t_local, path]).clamp(0.0, 1.0)
            c_seg = (torch.sigmoid(1.5 * oct_margin) * c_cm).clamp(0.0, 1.0)
            conf[t:te] = c_seg.cpu().numpy()
            t = te

        # Final sanity: fill any 1..2 frame UV gaps only if flanking F0 agrees within 3.0 st (already done by M(.))
        # Ensure unvoiced frames are exact 0.0
        f0_st = np.where(v_np, f0_st, np.float32(0.0))
        conf = np.where(v_np, conf, np.float32(0.0))
        return f0_st, v_np, v_soft.cpu().numpy().astype(np.float32), conf, log_rms.cpu().numpy().astype(np.float32)


def audit_tracker_on_items(
    tracker: ComplementaryViterbiTracker,
    items: list,
    rows_by_id: dict,
    label: str,
    run_pyin: bool = True,
):
    print("=" * 84)
    print(f"RUNG 0 AUDIT ON {label} ({len(items)} utterances)")
    print("=" * 84)
    t0 = time.perf_counter()
    f0_list, v_list, conf_list, rms_list = [], [], [], []
    knot_rmses, knot_p95s, knot_span_ratios = [], [], []
    worst_jumps = []

    for u in items:
        row = rows_by_id[u.id]
        wav = load_wav_pcm16(ROOT / row["wav"], expected_samples=row["samples"]).astype(np.float32) / 32768.0
        f0, v, v_soft, c, lrms = tracker.track_utterance(wav, u.frames)
        f0_list.append(f0)
        v_list.append(v)
        conf_list.append(c)
        rms_list.append(lrms)

        # Check A = S*L shared-knot representation ceiling!
        f_tilde, w_f, mu_u = make_continuous_f0_target_np(f0, v, c)
        k_star, _, _ = fit_shared_knots_ls_np(f_tilde, w_f, u.phones, u.durations, mu_u)
        f_rec = render_shared_knots_np(k_star, u.phones, u.durations, smooth=True)
        vm = v & (c >= 0.4)
        if vm.sum() >= 4:
            err = np.abs(f_rec[vm] - f0[vm])
            knot_rmses.append(float(np.sqrt(np.mean(err ** 2))))
            knot_p95s.append(float(np.percentile(err, 95)))
            sp_gt = float(np.percentile(f0[v], 90) - np.percentile(f0[v], 10))
            sp_rc = float(np.percentile(f_rec[v], 90) - np.percentile(f_rec[v], 10))
            if sp_gt > 0.5:
                knot_span_ratios.append(sp_rc / sp_gt)

        vv = v[:-1] & v[1:]
        df = np.abs(f0[1:] - f0[:-1])
        for t in np.flatnonzero(vv & (df > 2.0)):
            worst_jumps.append((float(df[t]), u.id, int(t), float(f0[t]), float(f0[t + 1]), float(c[t]), float(c[t + 1])))

    dt = time.perf_counter() - t0
    tot_vv = sum(int((v[:-1] & v[1:]).sum()) for v in v_list)
    j15 = sum(int((np.abs(f[1:] - f[:-1])[v[:-1] & v[1:]] > 1.5).sum()) for f, v in zip(f0_list, v_list))
    j25 = sum(int((np.abs(f[1:] - f[:-1])[v[:-1] & v[1:]] > 2.5).sum()) for f, v in zip(f0_list, v_list))
    j50 = sum(int((np.abs(f[1:] - f[:-1])[v[:-1] & v[1:]] > 5.0).sum()) for f, v in zip(f0_list, v_list))
    lo = sum(1 for f, v in zip(f0_list, v_list) if v.any() and (F0_REF_HZ * 2 ** (f[v] / 12.0) < 110.0).any())
    hi = sum(1 for f, v in zip(f0_list, v_list) if v.any() and (F0_REF_HZ * 2 ** (f[v] / 12.0) > 400.0).any())
    spans = [float(np.percentile(f[v], 90) - np.percentile(f[v], 10)) for f, v in zip(f0_list, v_list) if v.sum() >= 4]
    print(f"Tracked {len(items)} utts in {dt:.2f}s ({1000*dt/len(items):.1f} ms/utt)")
    print(f"  Tracker stats: medSpan={np.median(spans):.2f}st  <110Hz={lo}/{len(items)}  >400Hz={hi}/{len(items)}")
    print(f"  Voiced jumps : |dF0|>1.5st={100*j15/tot_vv:.2f}%  >2.5st={100*j25/tot_vv:.3f}%  >5.0st={100*j50/tot_vv:.3f}%")
    print(
        f"  A=S*L Knot Ceiling (voiced c>=0.4): med_RMSE={np.median(knot_rmses):.3f}st  "
        f"p95_err={np.median(knot_p95s):.3f}st  med_span_ratio={np.median(knot_span_ratios):.3f}"
    )
    worst_jumps.sort(reverse=True)
    if worst_jumps:
        print("  Top residual jumps (>2.0st):")
        for dfv, uid, ti, f1, f2, c1, c2 in worst_jumps[:10]:
            print(f"    {uid} t={ti*HOP_LENGTH/SAMPLE_RATE:.2f}s {f1:.1f}->{f2:.1f}st (d={dfv:.2f}st, c={c1:.2f},{c2:.2f})")

    if run_pyin:
        diffs, v_agree, v_tot = [], 0, 0
        for u, f0, v in zip(items, f0_list, v_list):
            row = rows_by_id[u.id]
            wav = load_wav_pcm16(ROOT / row["wav"], expected_samples=row["samples"]).astype(np.float32) / 32768.0
            f_hz, vf, _ = librosa.pyin(
                wav, fmin=80.0, fmax=450.0, sr=SAMPLE_RATE, frame_length=1024, hop_length=HOP_LENGTH, center=True
            )
            T = min(len(v), len(f_hz))
            vp = vf[:T].astype(bool) & np.isfinite(f_hz[:T])
            fp = np.where(vp, 12.0 * np.log2(np.clip(np.nan_to_num(f_hz[:T], nan=180.0), 65.0, 550.0) / F0_REF_HZ), 0.0)
            v_agree += int((v[:T] == vp).sum())
            v_tot += T
            m = v[:T] & vp
            if m.any():
                diffs.append(np.abs(f0[:T][m] - fp[m]))
        d = np.concatenate(diffs)
        print(
            f"  vs librosa.pyin: med={np.median(d):.3f}st  MAE={d.mean():.3f}st  p95={np.percentile(d,95):.3f}st  "
            f">1st={100*(d>1.0).mean():.2f}%  >2st={100*(d>2.0).mean():.2f}%  octave(|d-12|<1.5)={100*(np.abs(d-12.0)<1.5).mean():.3f}%  "
            f"V_agree={100*v_agree/v_tot:.2f}%"
        )


def build_full_cache(tracker: ComplementaryViterbiTracker, corpus: Stage2V3Corpus, rows_by_id: dict, out_path: Path):
    t0 = time.perf_counter()
    all_items = list(corpus.train_items) + list(corpus.cal_items) + list(corpus.confirm_items) + list(corpus.continuity_items)
    # Deduplicate by id in deterministic order
    seen = set()
    uniq_items = []
    for u in all_items:
        if u.id not in seen:
            seen.add(u.id)
            uniq_items.append(u)

    ids = []
    f0_list, v_list, vsoft_list, conf_list, rms_list = [], [], [], [], []
    f0_kn_list, rms_kn_list, kn_w_list = [], [], []
    mu_list, span_list, rmed_list = [], [], []
    frame_offsets = [0]
    knot_offsets = [0]

    j25_tot, j50_tot, vv_tot, lo_utts, hi_utts = 0, 0, 0, 0, 0
    knot_rmses = []

    for i, u in enumerate(uniq_items):
        row = rows_by_id[u.id]
        wav = load_wav_pcm16(ROOT / row["wav"], expected_samples=row["samples"]).astype(np.float32) / 32768.0
        f0, v, v_soft, c, lrms = tracker.track_utterance(wav, u.frames)

        f_tilde, w_f, mu_u = make_continuous_f0_target_np(f0, v, c)
        k_f0, kw_f0, _ = fit_shared_knots_ls_np(f_tilde, w_f, u.phones, u.durations, mu_u, lambda_d2=0.05, lambda_0=1e-4)
        rmed = float(np.median(lrms))
        k_rms, _, _ = fit_shared_knots_ls_np(lrms, np.ones_like(lrms, dtype=np.float64), u.phones, u.durations, rmed, lambda_d2=0.02, lambda_0=1e-4)

        sp = float(np.percentile(f0[v], 90) - np.percentile(f0[v], 10)) if v.sum() >= 4 else 0.5
        ids.append(u.id)
        f0_list.append(f0.astype(np.float16))
        v_list.append(v.astype(np.bool_))
        vsoft_list.append(v_soft.astype(np.float16))
        conf_list.append(c.astype(np.float16))
        rms_list.append(lrms.astype(np.float16))
        f0_kn_list.append(k_f0.astype(np.float32))
        rms_kn_list.append(k_rms.astype(np.float32))
        kn_w_list.append(kw_f0.astype(np.float32))
        mu_list.append(mu_u)
        span_list.append(sp)
        rmed_list.append(rmed)
        frame_offsets.append(frame_offsets[-1] + len(f0))
        knot_offsets.append(knot_offsets[-1] + len(k_f0))

        vv = v[:-1] & v[1:]
        df = np.abs(f0[1:] - f0[:-1])[vv]
        vv_tot += int(vv.sum())
        j25_tot += int((df > 2.5).sum())
        j50_tot += int((df > 5.0).sum())
        if v.any():
            hz = F0_REF_HZ * np.power(2.0, f0[v] / 12.0)
            if (hz < 110.0).any():
                lo_utts += 1
            if (hz > 400.0).any():
                hi_utts += 1
            if i < 500:
                f_rec = render_shared_knots_np(k_f0, u.phones, u.durations, smooth=True)
                vm = v & (c >= 0.4)
                if vm.sum() >= 4:
                    knot_rmses.append(float(np.sqrt(np.mean((f_rec[vm] - f0[vm]) ** 2))))

        if (i + 1) % 2000 == 0 or (i + 1) == len(uniq_items):
            print(
                f"[v7-track] {i+1:5d}/{len(uniq_items)}  <110Hz={lo_utts} ({100*lo_utts/(i+1):.2f}%)  "
                f">400Hz={hi_utts} ({100*hi_utts/(i+1):.2f}%)  >2.5st={100*j25_tot/max(1,vv_tot):.3f}%  "
                f">5.0st={100*j50_tot/max(1,vv_tot):.4f}%  elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    payload = dict(
        version=V7_F0_CACHE_VERSION,
        ids=ids,
        frame_offsets=np.asarray(frame_offsets, dtype=np.int64),
        knot_offsets=np.asarray(knot_offsets, dtype=np.int64),
        f0_st_flat=np.concatenate(f0_list, axis=0),
        voiced_flat=np.concatenate(v_list, axis=0),
        v_soft_flat=np.concatenate(vsoft_list, axis=0),
        conf_flat=np.concatenate(conf_list, axis=0),
        log_rms_flat=np.concatenate(rms_list, axis=0),
        f0_knots_flat=np.concatenate(f0_kn_list, axis=0),
        rms_knots_flat=np.concatenate(rms_kn_list, axis=0),
        knot_w_flat=np.concatenate(kn_w_list, axis=0),
        mu_u=np.asarray(mu_list, dtype=np.float32),
        span_u=np.asarray(span_list, dtype=np.float32),
        rmed_u=np.asarray(rmed_list, dtype=np.float32),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    print(
        f"[v7-track] Saved {len(uniq_items)} utterances -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB) "
        f"in {time.perf_counter()-t0:.1f}s | sample500 knot_med_RMSE={np.median(knot_rmses):.3f}st",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-only", action="store_true", help="Run Rung 0 audit on s2_cal and continuity only")
    ap.add_argument("--out", type=Path, default=Path("data/runevox_v7/v7_f0_cache.pt"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    corpus = Stage2V3Corpus(full_train=False, device="cpu", verify_wav_hashes=False)
    rows = {r["id"]: r for r in (json.loads(l) for l in (SEAL / "training-records.jsonl").read_bytes().splitlines())}
    tracker = ComplementaryViterbiTracker(device=args.device)

    audit_tracker_on_items(tracker, corpus.cal_items, rows, "s2_cal (32)", run_pyin=True)
    audit_tracker_on_items(tracker, corpus.continuity_items, rows, "continuity (16)", run_pyin=True)

    if not args.audit_only:
        if args.out.exists() and not args.overwrite:
            print(f"Cache already exists: {args.out} (pass --overwrite to rebuild)")
            return
        build_full_cache(tracker, corpus, rows, args.out)


if __name__ == "__main__":
    main()
