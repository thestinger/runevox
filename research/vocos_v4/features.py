"""Full-band 100-bin Slaney log-mel frontend, frozen 12,483-recording standardization stats, and exact same-padded iSTFT.

The two-fold F.fold overlap-add pattern in `istft_same_ola` is adapted from Vocos v0.1.0
(`vocos/spectral_ops.py`, MIT License, Copyright (c) 2023 Charactr Inc.; see root CREDITS),
modified to crop `[pad_half, pad_half + hop * T)` before dividing by the retained squared-Hann envelope.
"""
import hashlib
from functools import lru_cache

import librosa
import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
PAD_HALF = (N_FFT - HOP_LENGTH) // 2  # 384 samples
N_MELS = 100
MEL_FLOOR = 1e-5
SPECTRAL_BINS = N_FFT // 2 + 1  # 513

# Frozen training-corpus per-bin log-mel mean and std across all 12,483 training recordings (7,062,599 frames;
# training-records.jsonl SHA-256 6ce383d906b0629d129a2271a99f7ec74c281a1984b937dd7b71ffea5e8453ee).
MEL_MEAN_12483 = (
    -7.25574446, -6.34050035, -5.56561708, -4.61396599, -4.0669179,
    -3.67226362, -3.68909121, -3.70469475, -3.7346282, -3.80871415,
    -3.72447324, -3.82277107, -3.55656362, -3.65249538, -3.49858141,
    -3.78536415, -3.69312024, -4.08517694, -4.01703882, -4.28065634,
    -4.22640371, -4.42709208, -4.47599745, -4.68861389, -4.87839031,
    -5.01126957, -5.10147238, -5.10796881, -5.24970484, -5.16548586,
    -5.32173109, -5.29458857, -5.44584608, -5.53578186, -5.57928419,
    -5.68739796, -5.77717972, -5.83032227, -5.87582731, -5.90190935,
    -5.86482811, -5.70136786, -5.6779747, -5.59666586, -5.61170197,
    -5.52233076, -5.51372576, -5.49691582, -5.55711508, -5.67589569,
    -5.79900217, -5.89481068, -6.00022936, -6.04879904, -6.05034637,
    -6.01429129, -6.00077581, -5.94923496, -5.88998413, -5.80824566,
    -5.75333691, -5.74116516, -5.80370045, -5.88165712, -5.93768072,
    -5.96705961, -5.9689908, -5.92773008, -5.92603493, -5.94030952,
    -5.98420811, -6.0576334, -6.12723589, -6.18317318, -6.24220991,
    -6.28667974, -6.33507633, -6.44741821, -6.65773439, -6.91658354,
    -7.141294, -7.30113268, -7.38583851, -7.37632608, -7.31980467,
    -7.16768074, -6.96857166, -6.77548122, -6.6515193, -6.60771084,
    -6.58636141, -6.6094389, -6.80200529, -7.04121256, -7.21673489,
    -7.36439466, -7.50147867, -7.55245352, -7.73539495, -8.69608021,
)

MEL_STD_12483 = (
    0.97052586, 0.81439722, 0.88249522, 1.2848506, 1.72942626,
    1.84813237, 1.78138602, 1.68719578, 1.69743001, 1.8215183,
    1.88503385, 1.89033628, 1.79159737, 1.77726758, 1.78277326,
    1.81229722, 1.7868669, 1.76705515, 1.76738238, 1.79136598,
    1.79058707, 1.77387309, 1.75499725, 1.74758911, 1.790241,
    1.79611659, 1.7763387, 1.79395795, 1.80154848, 1.79407752,
    1.77179646, 1.75116479, 1.75062418, 1.73430502, 1.70563352,
    1.73078287, 1.75355351, 1.75777709, 1.74943352, 1.73857212,
    1.72231555, 1.70535243, 1.72348535, 1.73569262, 1.74497318,
    1.75153995, 1.75473678, 1.74906242, 1.72761345, 1.69660151,
    1.67439461, 1.66227174, 1.66156948, 1.66466701, 1.68762469,
    1.73148739, 1.7662816, 1.78184044, 1.79518127, 1.79587126,
    1.82402468, 1.85203445, 1.82726395, 1.78027523, 1.73161769,
    1.70347667, 1.708552, 1.72931039, 1.73687005, 1.74798715,
    1.77527058, 1.80892968, 1.82991731, 1.83334911, 1.83313835,
    1.84993792, 1.88245773, 1.91759431, 1.95037127, 1.99666965,
    2.06418467, 2.11817431, 2.19042802, 2.18284965, 2.15960312,
    2.14334559, 2.14816976, 2.16101909, 2.16341019, 2.13707757,
    2.10679197, 2.06994653, 2.02968764, 1.99816644, 1.95403445,
    1.93975246, 1.95001626, 1.97514713, 1.99466383, 1.94423354,
)


def mel_stats_sha256() -> str:
    arr = np.asarray(MEL_MEAN_12483 + MEL_STD_12483, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def periodic_hann(n_fft: int = N_FFT, dtype=torch.float32, device="cpu") -> torch.Tensor:
    return torch.hann_window(n_fft, periodic=True, dtype=dtype, device=device)


@lru_cache(maxsize=8)
def slaney_mel_basis_np(
    n_fft: int = N_FFT, n_mels: int = N_MELS, sr: int = SAMPLE_RATE, fmin: float = 0.0, fmax: float = 11025.0
) -> np.ndarray:
    """Frozen FP32 Slaney-scale, Slaney area-normalized mel matrix [n_mels, n_fft//2+1]."""
    basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax, htk=False, norm="slaney")
    return np.ascontiguousarray(basis, dtype=np.float32)


def slaney_mel_basis(
    n_fft: int = N_FFT, n_mels: int = N_MELS, device="cpu", dtype=torch.float32
) -> torch.Tensor:
    return torch.from_numpy(slaney_mel_basis_np(n_fft=n_fft, n_mels=n_mels)).to(device=device, dtype=dtype)


def mel_basis_sha256(n_fft: int = N_FFT, n_mels: int = N_MELS) -> str:
    return hashlib.sha256(slaney_mel_basis_np(n_fft=n_fft, n_mels=n_mels).tobytes()).hexdigest()


def reflect_pad_1d(x: torch.Tensor, left: int, right: int) -> torch.Tensor:
    if left == 0 and right == 0:
        return x
    if x.shape[-1] == 0:
        raise ValueError("Cannot reflect-pad an empty waveform")
    if x.shape[-1] == 1:
        return F.pad(x, (left, right), mode="replicate")
    out = x
    rem_l, rem_r = left, right
    while rem_l > 0 or rem_r > 0:
        max_step = out.shape[-1] - 1
        step_l = min(rem_l, max_step)
        step_r = min(rem_r, max_step)
        out = F.pad(out, (step_l, step_r), mode="reflect")
        rem_l -= step_l
        rem_r -= step_r
    return out


def analysis_stft(
    wav: torch.Tensor,
    window: torch.Tensor | None = None,
    n_frames: int | None = None,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> torch.Tensor:
    squeeze = wav.ndim == 1
    x = wav.unsqueeze(0) if squeeze else wav
    if x.ndim == 3 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 2:
        raise ValueError(f"Expected 1D/2D/3D waveform, got shape {tuple(wav.shape)}")
    t_expected = x.shape[-1] // hop_length if n_frames is None else n_frames
    if t_expected <= 0:
        raise ValueError(f"Waveform too short for one hop ({x.shape[-1]} samples)")
    pad_half = (n_fft - hop_length) // 2
    real_dtype = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
    x = x.to(real_dtype)
    win = periodic_hann(n_fft, dtype=real_dtype, device=x.device) if window is None else window.to(dtype=real_dtype, device=x.device)
    padded = reflect_pad_1d(x, pad_half, pad_half)
    spec = torch.stft(
        padded,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=win,
        center=False,
        normalized=False,
        return_complex=True,
    )
    spec = spec[..., :t_expected]
    if spec.shape[-1] != t_expected:
        raise ValueError(f"STFT produced {spec.shape[-1]} frames, expected {t_expected}")
    return spec[0] if squeeze else spec


def waveform_to_mel(
    wav: torch.Tensor,
    mel_basis: torch.Tensor | None = None,
    window: torch.Tensor | None = None,
    n_frames: int | None = None,
) -> torch.Tensor:
    squeeze = wav.ndim == 1
    spec = analysis_stft(wav.float(), window=window, n_frames=n_frames, n_fft=N_FFT, hop_length=HOP_LENGTH)
    if squeeze:
        spec = spec.unsqueeze(0)
    basis = slaney_mel_basis(device=spec.device) if mel_basis is None else mel_basis
    mag = spec.abs()
    mel = torch.matmul(basis, mag).clamp_min(MEL_FLOOR).log()
    return mel[0] if squeeze else mel


def istft_same_ola(
    spec: torch.Tensor,
    window: torch.Tensor | None = None,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> torch.Tensor:
    squeeze = spec.ndim == 2
    s = spec.unsqueeze(0) if squeeze else spec
    if s.ndim != 3 or s.shape[1] != n_fft // 2 + 1:
        raise ValueError(f"Expected complex [B, {n_fft // 2 + 1}, T], got {tuple(spec.shape)}")
    bsz, _, n_frames = s.shape
    if n_frames == 0:
        real_dtype = torch.float64 if s.dtype == torch.complex128 else torch.float32
        empty = torch.empty((bsz, 0), dtype=real_dtype, device=s.device)
        return empty[0] if squeeze else empty

    real_dtype = torch.float64 if s.dtype == torch.complex128 else torch.float32
    win = periodic_hann(n_fft, dtype=real_dtype, device=s.device) if window is None else window.to(dtype=real_dtype, device=s.device)
    pad_half = (n_fft - hop_length) // 2

    frames = torch.fft.irfft(s, n=n_fft, dim=1, norm="backward") * win[None, :, None]
    out_len = (n_frames - 1) * hop_length + n_fft
    sig = F.fold(frames, output_size=(1, out_len), kernel_size=(1, n_fft), stride=(1, hop_length))[:, 0, 0, :]

    win_sq = (win * win)[None, :, None].expand(1, n_fft, n_frames)
    env = F.fold(win_sq, output_size=(1, out_len), kernel_size=(1, n_fft), stride=(1, hop_length))[0, 0, 0, :]

    sig_crop = sig[:, pad_half : pad_half + n_frames * hop_length]
    env_crop = env[pad_half : pad_half + n_frames * hop_length]
    out = sig_crop / env_crop[None, :]
    return out[0] if squeeze else out


class StreamingOLA:
    """Exact streaming overlap-add matching `istft_same_ola` for any 4x-overlap (n_fft, hop_length)."""

    def __init__(self, n_fft: int = 16, hop_length: int = 4, device="cpu", dtype=torch.float32):
        if n_fft != 4 * hop_length:
            raise ValueError(f"StreamingOLA expects 4x overlap (n_fft == 4*hop_length), got {(n_fft, hop_length)}")
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.pad_half = (n_fft - hop_length) // 2
        self.tail_len = n_fft - hop_length
        self.device = torch.device(device)
        self.dtype = dtype
        self.window = periodic_hann(n_fft, dtype=dtype, device=self.device)
        self.win_sq = self.window * self.window
        self.reset()

    def reset(self):
        self.sig_tail = torch.zeros(self.tail_len, dtype=self.dtype, device=self.device)
        self.env_tail = torch.zeros(self.tail_len, dtype=self.dtype, device=self.device)
        self.total_frames = 0
        self.emitted_samples = 0
        self.flushed = False

    def push(self, spec_chunk: torch.Tensor) -> torch.Tensor:
        if self.flushed:
            raise RuntimeError("StreamingOLA already flushed; call reset() before pushing new frames")
        s = spec_chunk[0] if spec_chunk.ndim == 3 else spec_chunk
        c = s.shape[-1]
        if c == 0:
            return torch.empty(0, dtype=self.dtype, device=self.device)

        frames = torch.fft.irfft(s, n=self.n_fft, dim=0, norm="backward").to(self.dtype) * self.window[:, None]
        buf_len = (c - 1) * self.hop_length + self.n_fft
        sig = F.fold(
            frames.unsqueeze(0), output_size=(1, buf_len), kernel_size=(1, self.n_fft), stride=(1, self.hop_length)
        )[0, 0, 0]
        env = F.fold(
            self.win_sq[None, :, None].expand(1, self.n_fft, c),
            output_size=(1, buf_len),
            kernel_size=(1, self.n_fft),
            stride=(1, self.hop_length),
        )[0, 0, 0]
        sig[: self.tail_len] += self.sig_tail
        env[: self.tail_len] += self.env_tail

        buf_global_start = self.total_frames * self.hop_length
        next_frames = self.total_frames + c
        safe_global_end = next_frames * self.hop_length
        emit_global_start = self.pad_half + self.emitted_samples
        emit_global_end = safe_global_end

        if emit_global_end > emit_global_start:
            lo = emit_global_start - buf_global_start
            hi = emit_global_end - buf_global_start
            out = sig[lo:hi] / env[lo:hi]
            self.emitted_samples += hi - lo
        else:
            out = torch.empty(0, dtype=self.dtype, device=self.device)

        self.sig_tail = sig[c * self.hop_length : c * self.hop_length + self.tail_len].clone()
        self.env_tail = env[c * self.hop_length : c * self.hop_length + self.tail_len].clone()
        self.total_frames = next_frames
        return out

    def flush(self) -> torch.Tensor:
        if self.flushed:
            raise RuntimeError("StreamingOLA already flushed; call reset() for a new stream")
        self.flushed = True
        target_samples = self.total_frames * self.hop_length
        rem = target_samples - self.emitted_samples
        if rem <= 0:
            return torch.empty(0, dtype=self.dtype, device=self.device)
        tail_global_start = self.total_frames * self.hop_length
        emit_global_start = self.pad_half + self.emitted_samples
        lo = emit_global_start - tail_global_start
        hi = lo + rem
        if lo < 0:
            raise RuntimeError(f"Unexpected negative tail offset {lo}")
        out = self.sig_tail[lo:hi] / self.env_tail[lo:hi]
        self.emitted_samples += rem
        return out


def ola_consistency_metrics(
    spec_pred: torch.Tensor,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor | None = None,
) -> dict:
    with torch.no_grad():
        s = spec_pred[0] if spec_pred.ndim == 3 else spec_pred
        n_frames = s.shape[-1]
        win = periodic_hann(n_fft, dtype=torch.float32, device=s.device) if window is None else window
        y = istft_same_ola(s, window=win, n_fft=n_fft, hop_length=hop_length)
        s_re = analysis_stft(y, window=win, n_frames=n_frames, n_fft=n_fft, hop_length=hop_length)
        rel_err = float(torch.linalg.vector_norm(s - s_re) / torch.linalg.vector_norm(s_re).clamp_min(1e-12))
        log_bin_db = float(20.0 * torch.log10(s.abs().clamp_min(1e-5) / s_re.abs().clamp_min(1e-5)).mean().item())
        p_pred = s[1:-1].abs().square().sum().clamp_min(1e-18)
        p_re = s_re[1:-1].abs().square().sum().clamp_min(1e-18)
        power_ratio_db = float(10.0 * torch.log10(p_pred / p_re).item())
        return dict(
            rel_complex_inconsistency=rel_err,
            mean_log_bin_ratio_db=log_bin_db,
            interior_power_ratio_db=power_ratio_db,
        )
