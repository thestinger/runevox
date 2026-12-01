"""RuneVox v7 sealed corpus loader merging Stage2V3 alignments/mels with v7 clean F0/voicing/shared-knot cache."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

from research.stage2_v3.data import Stage2V3Corpus
from research.stage2_v3.features import (
    build_frame_expansion_indices,
    jitter_lexical_durations,
)

from .features import (
    SIDE_FEAT_DIM_V7,
    build_acoustic_knot_spans,
    extract_phone_side_features_v7,
    fit_shared_knots_ls_np,
    make_continuous_f0_target_np,
    phone_classes_np,
)

F0_KNOT_SCALE_ST = 4.0  # Fixed global semitone scale (no per-utterance span normalization!)
RMS_KNOT_SCALE = 1.0


def default_v7_f0_cache_path() -> Path:
    return Path(os.environ.get("RUNEVOX_V7_CACHE", "data/runevox_v7/v7_f0_cache.pt"))


@dataclass
class V7Utterance:
    id: str
    text: str
    split_tag: str
    phones: np.ndarray            # [P] int64
    pclass: np.ndarray            # [P] int64 in 0..7
    durations: np.ndarray         # [P] int64 (stress tokens keep d=1 for alignment parity)
    side_feats_22: np.ndarray     # [P, 22] float32
    is_stress: np.ndarray         # [P] bool
    is_sep: np.ndarray            # [P] bool
    word_spans: list[tuple[int, int]]
    frames: int
    ac_idx: np.ndarray            # [N] int64 acoustic phone indices (~is_stress)
    ac_span_dur: np.ndarray       # [N] int64 acoustic span durations (sum == frames)
    # Clean v7 targets
    f0_st_frame: np.ndarray       # [T] float32 (0 where unvoiced)
    voiced_frame: np.ndarray      # [T] bool (after unified morphology M(.))
    v_soft_frame: np.ndarray      # [T] float32 in [0, 1]
    conf_frame: np.ndarray        # [T] float32 in [0, 1]
    log_rms_frame: np.ndarray     # [T] float32
    f0_knots_st: np.ndarray       # [2N+1] float32 absolute semitones
    rms_knots: np.ndarray         # [2N+1] float32 log-RMS
    knot_w: np.ndarray            # [2N+1] float32 confidence mass per knot
    mu_u: float                   # utterance median clean voiced F0 (st)
    span_u: float                 # utterance clean p90-p10 F0 span (st)
    rmed_u: float                 # utterance median log-RMS
    has_pitch: bool
    # Acoustic mel from Stage2V3 (for unified Phase 2)
    mel_std: np.ndarray           # [100, T] float16


class RuneVoxV7Corpus:
    """In-RAM corpus for RuneVox v7 pilot (12,355 / 32 / 96 / 16) or full refit."""

    def __init__(
        self,
        f0_cache_path: Path | None = None,
        full_train: bool = False,
        device: str = "cpu",
    ):
        if f0_cache_path is None:
            f0_cache_path = default_v7_f0_cache_path()
        base = Stage2V3Corpus(full_train=False, device=device, verify_wav_hashes=False)
        blob = torch.load(f0_cache_path, map_location="cpu", weights_only=False)
        id_to_idx = {uid: i for i, uid in enumerate(blob["ids"])}
        f_off = blob["frame_offsets"]
        k_off = blob["knot_offsets"]

        self.full_train = bool(full_train)
        self.train_items: list[V7Utterance] = []
        self.cal_items: list[V7Utterance] = []
        self.confirm_items: list[V7Utterance] = []
        self.continuity_items: list[V7Utterance] = []

        def _convert(u) -> V7Utterance:
            idx = id_to_idx[u.id]
            f0, f1 = int(f_off[idx]), int(f_off[idx + 1])
            k0, k1 = int(k_off[idx]), int(k_off[idx + 1])
            f0_f = blob["f0_st_flat"][f0:f1].astype(np.float32)
            v_f = blob["voiced_flat"][f0:f1].astype(np.bool_)
            vs_f = blob["v_soft_flat"][f0:f1].astype(np.float32)
            c_f = blob["conf_flat"][f0:f1].astype(np.float32)
            r_f = blob["log_rms_flat"][f0:f1].astype(np.float32)
            k_f0 = blob["f0_knots_flat"][k0:k1].astype(np.float32)
            k_rms = blob["rms_knots_flat"][k0:k1].astype(np.float32)
            kw = blob["knot_w_flat"][k0:k1].astype(np.float32)
            ac_idx, starts, ends = build_acoustic_knot_spans(u.phones, u.durations)
            ac_span_dur = np.round(ends - starts).astype(np.int64)
            assert len(k_f0) == 2 * len(ac_idx) + 1
            return V7Utterance(
                id=u.id,
                text=u.text,
                split_tag=u.split_tag,
                phones=u.phones,
                pclass=phone_classes_np(u.phones),
                durations=u.durations,
                side_feats_22=extract_phone_side_features_v7(u.phones),
                is_stress=u.is_stress,
                is_sep=u.is_sep,
                word_spans=u.word_spans,
                frames=u.frames,
                ac_idx=ac_idx,
                ac_span_dur=ac_span_dur,
                f0_st_frame=f0_f,
                voiced_frame=v_f,
                v_soft_frame=vs_f,
                conf_frame=c_f,
                log_rms_frame=r_f,
                f0_knots_st=k_f0,
                rms_knots=k_rms,
                knot_w=kw,
                mu_u=float(blob["mu_u"][idx]),
                span_u=float(blob["span_u"][idx]),
                rmed_u=float(blob["rmed_u"][idx]),
                has_pitch=int(v_f.sum()) >= 4,
                mel_std=u.mel_std,
            )

        for u in base.train_items:
            self.train_items.append(_convert(u))
        for u in base.cal_items:
            v = _convert(u)
            self.cal_items.append(v)
            if full_train:
                self.train_items.append(v)
        for u in base.confirm_items:
            v = _convert(u)
            self.confirm_items.append(v)
            if full_train:
                self.train_items.append(v)
        for u in base.continuity_items:
            self.continuity_items.append(_convert(u))

        self.stats = self._compute_stats(self.train_items)
        self._train_order_by_len = np.argsort([u.frames for u in self.train_items]).astype(np.int64)

    @staticmethod
    def _compute_stats(items: list[V7Utterance]) -> dict:
        hp = np.array([u.has_pitch for u in items], dtype=bool)
        mus = np.array([u.mu_u for u in items], dtype=np.float32)
        rmeds = np.array([u.rmed_u for u in items], dtype=np.float32)
        v_f0 = np.concatenate([u.f0_st_frame[u.voiced_frame] for u in items if u.voiced_frame.any()])
        all_rms = np.concatenate([u.log_rms_frame for u in items])
        return dict(
            mu_mean=float(mus[hp].mean()),
            mu_std=float(max(mus[hp].std(), 1e-4)),
            rmed_mean=float(rmeds.mean()),
            rmed_std=float(max(rmeds.std(), 1e-4)),
            local_f0_mean=float(v_f0.mean()),
            local_f0_std=float(max(v_f0.std(), 1e-4)),
            local_rms_mean=float(all_rms.mean()),
            local_rms_std=float(max(all_rms.std(), 1e-4)),
            f0_p005_st=float(np.percentile(v_f0, 0.5)),
            f0_p995_st=float(np.percentile(v_f0, 99.5)),
            f0_p001_st=float(np.percentile(v_f0, 0.1)),
            f0_p999_st=float(np.percentile(v_f0, 99.9)),
            f0_knot_scale=F0_KNOT_SCALE_ST,
            rms_knot_scale=RMS_KNOT_SCALE,
        )

    def collate_items(
        self,
        items: list[V7Utterance],
        device: torch.device | str,
        rng: np.random.Generator | None = None,
        dur_noise_std: float = 0.0,
    ) -> dict:
        dev = torch.device(device)
        B = len(items)
        P_max = max(len(u.phones) for u in items)
        N_max = max(len(u.ac_idx) for u in items)
        T_max = max(u.frames for u in items)

        phones = np.zeros((B, P_max), dtype=np.int64)
        pclass = np.zeros((B, P_max), dtype=np.int64)
        side_22 = np.zeros((B, P_max, SIDE_FEAT_DIM_V7), dtype=np.float32)
        phone_mask = np.zeros((B, P_max), dtype=np.bool_)
        phone_lens = np.zeros((B,), dtype=np.int64)
        is_stress = np.zeros((B, P_max), dtype=np.bool_)
        is_sep = np.zeros((B, P_max), dtype=np.bool_)
        dur_gt = np.ones((B, P_max), dtype=np.int64)

        # Acoustic-phone sequence (length N_b, plus 1 EOS slot -> N_max + 1)
        ac_idx = np.zeros((B, N_max), dtype=np.int64)
        ac_mask = np.zeros((B, N_max), dtype=np.bool_)
        ac_lens = np.zeros((B,), dtype=np.int64)
        ac_span_dur = np.ones((B, N_max), dtype=np.int64)
        ac_log_dur = np.zeros((B, N_max + 1), dtype=np.float32)
        kn_mask = np.zeros((B, N_max + 1), dtype=np.bool_)

        # Target knot pairs Y [B, N_max+1, 4]: [f0_b, f0_m, rms_b, rms_m] (centered by mu_u / rmed_u)
        y_knots = np.zeros((B, N_max + 1, 4), dtype=np.float32)
        w_f0_knots = np.zeros((B, N_max + 1, 2), dtype=np.float32)
        f0_knots_abs = np.zeros((B, 2 * N_max + 1), dtype=np.float32)
        knot_w_flat = np.zeros((B, 2 * N_max + 1), dtype=np.float32)

        # Frame-level targets & acoustic-span expansion for shared-boundary voicing
        frame_mask = np.zeros((B, T_max), dtype=np.bool_)
        frame_lens = np.zeros((B,), dtype=np.int64)
        ac_frame_idx = np.zeros((B, T_max), dtype=np.int64)
        ac_frame_u = np.zeros((B, T_max), dtype=np.float32)
        voiced_frame = np.zeros((B, T_max), dtype=np.bool_)
        v_soft_frame = np.zeros((B, T_max), dtype=np.float32)
        f0_st_frame = np.zeros((B, T_max), dtype=np.float32)
        conf_frame = np.zeros((B, T_max), dtype=np.float32)

        phrase_raw = np.zeros((B, 2), dtype=np.float32)
        phrase_std = np.zeros((B, 2), dtype=np.float32)
        has_pitch = np.zeros((B,), dtype=np.bool_)

        mu_m, mu_s = self.stats["mu_mean"], self.stats["mu_std"]
        rm_m, rm_s = self.stats["rmed_mean"], self.stats["rmed_std"]
        inv_log64 = 1.0 / float(np.log(64.0))

        for b, u in enumerate(items):
            P = len(u.phones)
            N = len(u.ac_idx)
            T = u.frames
            phones[b, :P] = u.phones
            pclass[b, :P] = u.pclass
            side_22[b, :P] = u.side_feats_22
            phone_mask[b, :P] = True
            phone_lens[b] = P
            is_stress[b, :P] = u.is_stress
            is_sep[b, :P] = u.is_sep
            dur_gt[b, :P] = u.durations

            ac_idx[b, :N] = u.ac_idx
            ac_mask[b, :N] = True
            ac_lens[b] = N
            ac_span_dur[b, :N] = u.ac_span_dur
            kn_mask[b, : N + 1] = True

            # Optional mild log-duration conditioning noise so Flow/CRF/Slope generalizes to predicted durations
            ld = np.log(np.maximum(u.ac_span_dur.astype(np.float32), 1.0)) * inv_log64
            if rng is not None and dur_noise_std > 0.0:
                ld = np.clip(ld + rng.normal(0.0, dur_noise_std, size=N).astype(np.float32), 0.0, 1.2)
            ac_log_dur[b, :N] = ld
            ac_log_dur[b, N] = 0.0

            # Pack 2N+1 knots into [N+1, 4]
            kf = (u.f0_knots_st - u.mu_u) / F0_KNOT_SCALE_ST
            kr = (u.rms_knots - u.rmed_u) / RMS_KNOT_SCALE
            y_knots[b, :N, 0] = kf[0 : 2 * N : 2]
            y_knots[b, :N, 1] = kf[1 : 2 * N : 2]
            y_knots[b, N, 0] = kf[2 * N]
            y_knots[b, N, 1] = kf[2 * N]  # dummy duplicate for padded mid of EOS

            y_knots[b, :N, 2] = kr[0 : 2 * N : 2]
            y_knots[b, :N, 3] = kr[1 : 2 * N : 2]
            y_knots[b, N, 2] = kr[2 * N]
            y_knots[b, N, 3] = kr[2 * N]

            w_f0_knots[b, :N, 0] = u.knot_w[0 : 2 * N : 2]
            w_f0_knots[b, :N, 1] = u.knot_w[1 : 2 * N : 2]
            w_f0_knots[b, N, 0] = u.knot_w[2 * N]
            w_f0_knots[b, N, 1] = 0.0

            f0_knots_abs[b, : 2 * N + 1] = u.f0_knots_st
            knot_w_flat[b, : 2 * N + 1] = u.knot_w

            # Acoustic-span frame expansion (for shared-boundary voicing on N acoustic phones)
            a_fidx, a_tim = build_frame_expansion_indices(u.ac_span_dur)
            ac_frame_idx[b, :T] = a_fidx
            ac_frame_u[b, :T] = a_tim[:, 0]
            frame_mask[b, :T] = True
            frame_lens[b] = T
            voiced_frame[b, :T] = u.voiced_frame
            v_soft_frame[b, :T] = u.v_soft_frame
            f0_st_frame[b, :T] = u.f0_st_frame
            conf_frame[b, :T] = u.conf_frame

            phrase_raw[b] = [u.mu_u, u.rmed_u]
            phrase_std[b] = [(u.mu_u - mu_m) / mu_s, (u.rmed_u - rm_m) / rm_s]
            has_pitch[b] = u.has_pitch

        return dict(
            ids=[u.id for u in items],
            items=items,
            word_spans=[u.word_spans for u in items],
            phones=torch.from_numpy(phones).to(dev),
            pclass=torch.from_numpy(pclass).to(dev),
            side_feats_22=torch.from_numpy(side_22).to(dev),
            phone_mask=torch.from_numpy(phone_mask).to(dev),
            phone_lens=torch.from_numpy(phone_lens).to(dev),
            is_stress=torch.from_numpy(is_stress).to(dev),
            is_sep=torch.from_numpy(is_sep).to(dev),
            dur_gt=torch.from_numpy(dur_gt).to(dev),
            ac_idx=torch.from_numpy(ac_idx).to(dev),
            ac_mask=torch.from_numpy(ac_mask).to(dev),
            ac_lens=torch.from_numpy(ac_lens).to(dev),
            ac_span_dur=torch.from_numpy(ac_span_dur).to(dev),
            ac_log_dur=torch.from_numpy(ac_log_dur).to(dev),
            kn_mask=torch.from_numpy(kn_mask).to(dev),
            y_knots=torch.from_numpy(y_knots).to(dev),
            w_f0_knots=torch.from_numpy(w_f0_knots).to(dev),
            f0_knots_abs=torch.from_numpy(f0_knots_abs).to(dev),
            knot_w_flat=torch.from_numpy(knot_w_flat).to(dev),
            frame_mask=torch.from_numpy(frame_mask).to(dev),
            frame_lens=torch.from_numpy(frame_lens).to(dev),
            ac_frame_idx=torch.from_numpy(ac_frame_idx).to(dev),
            ac_frame_u=torch.from_numpy(ac_frame_u).to(dev),
            voiced_frame=torch.from_numpy(voiced_frame).to(dev),
            v_soft_frame=torch.from_numpy(v_soft_frame).to(dev),
            f0_st_frame=torch.from_numpy(f0_st_frame).to(dev),
            conf_frame=torch.from_numpy(conf_frame).to(dev),
            phrase_raw=torch.from_numpy(phrase_raw).to(dev),
            phrase_std=torch.from_numpy(phrase_std).to(dev),
            has_pitch=torch.from_numpy(has_pitch).to(dev),
        )

    def sample_length_bucket_batch(
        self,
        rng: np.random.Generator,
        device: torch.device | str,
        target_frames: int = 8192,
        dur_noise_std: float = 0.04,
    ) -> dict:
        n = len(self.train_items)
        center = int(rng.integers(0, n))
        lo = max(0, center - 128)
        hi = min(n, center + 128)
        pool = self._train_order_by_len[lo:hi]
        chosen = []
        max_f = 0
        while True:
            idx = int(pool[int(rng.integers(0, len(pool)))])
            u = self.train_items[idx]
            new_max = max(max_f, u.frames)
            if chosen and (len(chosen) + 1) * new_max > target_frames:
                break
            chosen.append(u)
            max_f = new_max
            if len(chosen) >= 32:
                break
        return self.collate_items(chosen, device=device, rng=rng, dur_noise_std=dur_noise_std)
