"""Stage 1 v4 Hybrid Mel-ConvNeXt + SnakeBeta-MRF + 16-pt iSTFT Generator.

Combines:
1. Frozen 12,483-recording per-bin log-mel standardization (`MEL_MEAN_12483`, `MEL_STD_12483`)
2. Causal 6-block mel-rate ConvNeXt trunk (`dim=256`, `ffn=768`, `k=7`, ~2.5M MACs/mel frame)
3. Learned `ConvTranspose1d [8, 8]` (`192->96->48`) + dense `SnakeBeta` MRF (`k=3,7,11`, `d=1,3,5`,
   `c1` causal, `c2` causal at 8x and symmetric at 64x)
4. Corpus-RMS-scaled Cartesian `16`-pt / `hop=4` periodic-Hann iSTFT head in IEEE FP32

Total: ~4.45M params, ~31.7M MACs/mel frame (1.64x cheaper than Full Mini FP32's 52.0M MACs/frame),
exact 1-mel-frame (11.61 ms) worst-case whole-hop lookahead (7 input mels finalize 1,570 >= 1,536 samples),
and exact FP32 stateful streaming parity (< 1e-5).

Notice of modifications: MRF `ResBlock1` pattern adapted from HiFi-GAN (MIT, Copyright (c) 2020 Jungil Kong),
VITS (MIT, Copyright (c) 2021 Jaehyeon Kim), and MB-iSTFT-VITS (Apache-2.0, Masaya Kawamura); modified with
causal mel-rate ConvNeXt conditioning, `SnakeBeta` periodic activations, causal first/8x convolutions,
Cartesian corpus-RMS-scaled 16-pt iSTFT head, and exact stateful streaming. See root `CREDITS`.
"""
import copy
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from .features import MEL_MEAN_12483, MEL_STD_12483, N_MELS, StreamingOLA, istft_same_ola, periodic_hann

MRF_KERNELS = (3, 7, 11)
MRF_DILATIONS = (1, 3, 5)

ISTFT16_BIN_SCALES = (
    0.43386399,  # bin 0 (DC, real)
    0.20207701,  # bin 1 (Re/Im)
    0.06127882,  # bin 2
    0.03943740,  # bin 3
    0.04976750,  # bin 4 (5,512.5 Hz)
    0.07158658,  # bin 5
    0.06411617,  # bin 6
    0.03314276,  # bin 7
    0.02604103,  # bin 8 (11,025 Hz Nyquist, real)
)


class SnakeBeta1d(nn.Module):
    """Per-channel periodic activation `x + sin^2(e^alpha * x) / (e^beta + 1e-6)` computed in FP32."""

    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.autocast(x.device.type, enabled=False):
            xf = x.float()
            a = self.alpha.float().clamp(-6.0, 6.0).exp()
            b = self.beta.float().clamp(-6.0, 6.0).exp()
            y = xf + torch.sin(a * xf).square() / (b + 1e-6)
        return y.to(orig_dtype)


class ChannelLayerNorm(nn.Module):
    """Channel-only LayerNorm over [B, C, T] executed in FP32."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.autocast(x.device.type, enabled=False):
            y = self.norm(x.transpose(1, 2).float()).transpose(1, 2)
        return y.to(orig_dtype)


class CausalMelConvNeXtBlock(nn.Module):
    """Causal mel-rate ConvNeXt block with exact stateful streaming."""

    def __init__(self, dim: int = 256, ffn_dim: int = 768, kernel_size: int = 7, layer_scale_init: float = 1e-2):
        super().__init__()
        self.dim = dim
        self.pad = kernel_size - 1
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, ffn_dim)
        self.pwconv2 = nn.Linear(ffn_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), layer_scale_init, dtype=torch.float32))

    def forward(self, x: torch.Tensor, history: torch.Tensor | None = None):
        residual = x
        if history is None:
            x_pad = F.pad(x, (self.pad, 0))
            next_hist = None
        else:
            x_pad = torch.cat((history, x), dim=-1)
            next_hist = x_pad[:, :, -self.pad :].detach().clone()
        h = self.dwconv(x_pad).transpose(1, 2)  # [B, T, C]
        h_dtype = h.dtype
        with torch.autocast(x.device.type, enabled=False):
            h_n = self.norm(h.float())
        h = self.pwconv2(F.gelu(self.pwconv1(h_n.to(h_dtype)), approximate="tanh"))
        h = h * self.gamma.to(h.dtype)
        out = residual + h.transpose(1, 2)
        return (out, next_hist) if history is not None else out

    def init_state(self, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros((1, self.dim, self.pad), dtype=dtype, device=device)


class _DelayQueue:
    """Exact FIFO buffer aligning residual skips and parallel MRF branches."""

    def __init__(self, channels: int, device: torch.device, dtype: torch.dtype = torch.float32):
        self.buf = torch.empty((1, channels, 0), dtype=dtype, device=device)

    def push(self, x: torch.Tensor):
        if x.shape[-1] > 0:
            self.buf = torch.cat((self.buf, x), dim=-1)

    def pop(self, n: int) -> torch.Tensor:
        if n <= 0:
            return torch.empty((1, self.buf.shape[1], 0), dtype=self.buf.dtype, device=self.buf.device)
        if self.buf.shape[-1] < n:
            raise RuntimeError(f"DelayQueue underflow: requested {n}, have {self.buf.shape[-1]}")
        out = self.buf[:, :, :n]
        self.buf = self.buf[:, :, n:]
        return out

    def remaining(self) -> int:
        return self.buf.shape[-1]


class StreamableConv1d(nn.Module):
    """Conv1d (optionally weight-normalized) with explicit (left_pad, right_pad) and exact streaming."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        dilation: int = 1,
        left_pad: int = 0,
        right_pad: int = 0,
        use_weight_norm: bool = True,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.left_pad = left_pad
        self.right_pad = right_pad
        c = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, dilation=dilation, padding=0)
        self.conv = weight_norm(c, dim=0) if use_weight_norm else c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_pad, self.right_pad)))

    def init_state(self, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros((1, self.in_ch, self.left_pad), dtype=dtype, device=device)

    def stream_step(self, x: torch.Tensor, buf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-1] == 0:
            return torch.empty((1, self.out_ch, 0), dtype=x.dtype, device=x.device), buf
        cat = torch.cat((buf, x), dim=-1)
        span = self.left_pad + self.right_pad
        n_out = cat.shape[-1] - span
        if n_out <= 0:
            return torch.empty((1, self.out_ch, 0), dtype=x.dtype, device=x.device), cat
        out = self.conv(cat)
        next_buf = cat[:, :, n_out:].detach().clone()
        return out, next_buf

    def stream_flush(self, buf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.right_pad == 0:
            return torch.empty((1, self.out_ch, 0), dtype=buf.dtype, device=buf.device), buf
        zeros = torch.zeros((1, self.in_ch, self.right_pad), dtype=buf.dtype, device=buf.device)
        return self.stream_step(zeros, buf)


@dataclass
class _TransposeState:
    pending: torch.Tensor
    started: bool = False


class StreamableConvTranspose1d(nn.Module):
    """Weight-normalized ConvTranspose1d(kernel=2*s, stride=s, padding=s//2) with exact streaming."""

    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride
        self.kernel_size = 2 * stride
        self.pad = stride // 2
        self.deconv = weight_norm(
            nn.ConvTranspose1d(in_ch, out_ch, kernel_size=self.kernel_size, stride=stride, padding=self.pad, output_padding=0),
            dim=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.deconv(x)

    def init_state(self, device: torch.device, dtype: torch.dtype = torch.float32) -> _TransposeState:
        return _TransposeState(pending=torch.zeros((1, self.out_ch, self.stride), dtype=dtype, device=device), started=False)

    def stream_step(self, x: torch.Tensor, st: _TransposeState) -> tuple[torch.Tensor, _TransposeState]:
        c = x.shape[-1]
        if c == 0:
            return torch.empty((1, self.out_ch, 0), dtype=x.dtype, device=x.device), st
        s = self.stride
        y = F.conv_transpose1d(x, self.deconv.weight, bias=None, stride=s, padding=0)
        y[:, :, :s] += st.pending
        next_pending = y[:, :, s * c : s * c + s].detach().clone()
        bias = self.deconv.bias[None, :, None] if self.deconv.bias is not None else 0.0
        if not st.started:
            out = y[:, :, self.pad : s * c] + bias
            return out, _TransposeState(pending=next_pending, started=True)
        out = y[:, :, : s * c] + bias
        return out, _TransposeState(pending=next_pending, started=True)

    def stream_flush(self, st: _TransposeState) -> tuple[torch.Tensor, _TransposeState]:
        if not st.started:
            return torch.empty((1, self.out_ch, 0), dtype=st.pending.dtype, device=st.pending.device), st
        bias = self.deconv.bias[None, :, None] if self.deconv.bias is not None else 0.0
        out = st.pending[:, :, : self.pad] + bias
        return out, _TransposeState(pending=torch.zeros_like(st.pending), started=False)


class SnakeResBranch(nn.Module):
    """Single MRF kernel branch with SnakeBeta periodic activations; c1 causal, c2 causal (8x) or symmetric (64x)."""

    def __init__(self, channels: int, kernel_size: int, symmetric_c2: bool):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.c2_right = (kernel_size - 1) // 2 if symmetric_c2 else 0
        self.c2_left = (kernel_size - 1) - self.c2_right
        self.convs1 = nn.ModuleList(
            [StreamableConv1d(channels, channels, kernel_size, dilation=d, left_pad=d * (kernel_size - 1), right_pad=0) for d in MRF_DILATIONS]
        )
        self.convs2 = nn.ModuleList(
            [StreamableConv1d(channels, channels, kernel_size, dilation=1, left_pad=self.c2_left, right_pad=self.c2_right) for _ in MRF_DILATIONS]
        )
        self.acts1 = nn.ModuleList([SnakeBeta1d(channels) for _ in MRF_DILATIONS])
        self.acts2 = nn.ModuleList([SnakeBeta1d(channels) for _ in MRF_DILATIONS])
        self.total_delay = len(MRF_DILATIONS) * self.c2_right

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, self.acts1, self.acts2, strict=True):
            xt = c1(a1(x))
            xt = c2(a2(xt))
            x = x + xt
        return x

    def init_state(self, device: torch.device, dtype: torch.dtype = torch.float32) -> dict:
        return dict(
            c1=[c.init_state(device, dtype) for c in self.convs1],
            c2=[c.init_state(device, dtype) for c in self.convs2],
            skips=[_DelayQueue(self.channels, device, dtype) for _ in MRF_DILATIONS],
        )

    def stream_step(self, x: torch.Tensor, st: dict) -> torch.Tensor:
        h = x
        for i, (c1, c2, a1, a2) in enumerate(zip(self.convs1, self.convs2, self.acts1, self.acts2, strict=True)):
            st["skips"][i].push(h)
            xt = a1(h) if h.shape[-1] > 0 else h
            xt, st["c1"][i] = c1.stream_step(xt, st["c1"][i])
            xt = a2(xt) if xt.shape[-1] > 0 else xt
            xt, st["c2"][i] = c2.stream_step(xt, st["c2"][i])
            if xt.shape[-1] > 0:
                h = st["skips"][i].pop(xt.shape[-1]) + xt
            else:
                h = xt
        return h

    def stream_flush(self, st: dict) -> torch.Tensor:
        dev = st["c1"][0].device
        dtype = st["c1"][0].dtype
        h = torch.empty((1, self.channels, 0), dtype=dtype, device=dev)
        for i, (c1, c2, a1, a2) in enumerate(zip(self.convs1, self.convs2, self.acts1, self.acts2, strict=True)):
            st["skips"][i].push(h)
            xt = a1(h) if h.shape[-1] > 0 else h
            xt, st["c1"][i] = c1.stream_step(xt, st["c1"][i])
            xt = a2(xt) if xt.shape[-1] > 0 else xt
            y1, st["c2"][i] = c2.stream_step(xt, st["c2"][i])
            y2, st["c2"][i] = c2.stream_flush(st["c2"][i])
            y = torch.cat((y1, y2), dim=-1)
            if y.shape[-1] > 0:
                h = st["skips"][i].pop(y.shape[-1]) + y
            else:
                h = y
        return h


class SnakeMRFStage(nn.Module):
    """Average of three parallel dense SnakeBeta MRF branches (kernels 3, 7, 11) with delay-aligned streaming."""

    def __init__(self, channels: int, symmetric_c2: bool):
        super().__init__()
        self.channels = channels
        self.branches = nn.ModuleList([SnakeResBranch(channels, k, symmetric_c2=symmetric_c2) for k in MRF_KERNELS])
        self.max_delay = max(b.total_delay for b in self.branches)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branches[0](x)
        for b in self.branches[1:]:
            out = out + b(x)
        return out * (1.0 / len(self.branches))

    def init_state(self, device: torch.device, dtype: torch.dtype = torch.float32) -> dict:
        return dict(
            branches=[b.init_state(device, dtype) for b in self.branches],
            align=[_DelayQueue(self.channels, device, dtype) for _ in self.branches],
        )

    def _combine(self, st: dict) -> torch.Tensor:
        n_ready = min(q.remaining() for q in st["align"])
        if n_ready <= 0:
            q0 = st["align"][0].buf
            return torch.empty((1, self.channels, 0), dtype=q0.dtype, device=q0.device)
        acc = st["align"][0].pop(n_ready)
        for q in st["align"][1:]:
            acc = acc + q.pop(n_ready)
        return acc * (1.0 / len(self.branches))

    def stream_step(self, x: torch.Tensor, st: dict) -> torch.Tensor:
        for i, b in enumerate(self.branches):
            st["align"][i].push(b.stream_step(x, st["branches"][i]))
        return self._combine(st)

    def stream_flush(self, st: dict) -> torch.Tensor:
        for i, b in enumerate(self.branches):
            st["align"][i].push(b.stream_flush(st["branches"][i]))
        return self._combine(st)


@dataclass
class StreamingState:
    in_buf: torch.Tensor
    mel_hists: list[torch.Tensor]
    up_states: list[_TransposeState]
    mrf_states: list[dict]
    post_buf: torch.Tensor
    ola: StreamingOLA
    frame_offset: int = 0
    flushed: bool = False


class HybridSnakeISTFT16Generator(nn.Module):
    """Causal 6x256 Mel-ConvNeXt -> ConvTranspose1d [8,8] (192->96->48) + SnakeBeta-MRF -> 16-pt/hop-4 iSTFT."""

    has_spectrum = True
    n_fft = 16
    hop_length = 4
    left_context = 68
    right_context = 1

    def __init__(self, arm: str = "snake_base"):
        super().__init__()
        self.arm = arm
        self.register_buffer("mel_mean", torch.tensor(MEL_MEAN_12483, dtype=torch.float32).view(1, N_MELS, 1), persistent=False)
        self.register_buffer("mel_std", torch.tensor(MEL_STD_12483, dtype=torch.float32).view(1, N_MELS, 1), persistent=False)
        self.register_buffer("window", periodic_hann(self.n_fft, dtype=torch.float32), persistent=False)
        self.register_buffer("bin_scales", torch.tensor(ISTFT16_BIN_SCALES, dtype=torch.float32), persistent=False)

        self.in_conv = StreamableConv1d(N_MELS, 256, kernel_size=7, left_pad=6, right_pad=0, use_weight_norm=False)
        self.in_norm = ChannelLayerNorm(256, eps=1e-6)
        self.mel_blocks = nn.ModuleList([CausalMelConvNeXtBlock(256, 768, 7, layer_scale_init=1e-2) for _ in range(6)])
        self.to_up = nn.Conv1d(256, 192, kernel_size=1)

        self.ups = nn.ModuleList([StreamableConvTranspose1d(192, 96, 8), StreamableConvTranspose1d(96, 48, 8)])
        self.mrfs = nn.ModuleList([SnakeMRFStage(96, symmetric_c2=False), SnakeMRFStage(48, symmetric_c2=True)])
        self.acts = nn.ModuleList([SnakeBeta1d(192), SnakeBeta1d(96), SnakeBeta1d(48)])
        self.conv_post = StreamableConv1d(48, 16, kernel_size=7, left_pad=3, right_pad=3, use_weight_norm=True)

    def _raw_to_complex(self, raw: torch.Tensor) -> torch.Tensor:
        with torch.autocast(raw.device.type, enabled=False):
            r = raw.float()
            sc = self.bin_scales[None, :, None]
            dc = r[:, 0:1, :] * sc[:, 0:1, :]
            re_int = r[:, 1:8, :] * sc[:, 1:8, :]
            im_int = r[:, 8:15, :] * sc[:, 1:8, :]
            nyq = r[:, 15:16, :] * sc[:, 8:9, :]
            zeros = torch.zeros_like(dc)
            return torch.complex(torch.cat((dc, re_int, nyq), dim=1), torch.cat((zeros, im_int, zeros), dim=1))

    def predict_spectrum(self, mel: torch.Tensor, use_bf16: bool = False) -> torch.Tensor:
        x_in = (mel.float() - self.mel_mean) / self.mel_std
        with torch.autocast(mel.device.type, dtype=torch.bfloat16, enabled=use_bf16 and mel.device.type == "cuda"):
            h = self.in_norm(self.in_conv(x_in))
            for blk in self.mel_blocks:
                h = blk(h)
            x = self.to_up(h)
            for i, (up, mrf) in enumerate(zip(self.ups, self.mrfs, strict=True)):
                x = mrf(up(self.acts[i](x)))
            x = self.acts[-1](x)
        with torch.autocast(mel.device.type, enabled=False):
            raw = self.conv_post(x.float())
            return self._raw_to_complex(raw)

    def forward(self, mel: torch.Tensor, use_bf16: bool = False) -> torch.Tensor:
        spec = self.predict_spectrum(mel, use_bf16=use_bf16)
        with torch.autocast(mel.device.type, enabled=False):
            wave = istft_same_ola(spec, window=self.window, n_fft=self.n_fft, hop_length=self.hop_length)
        return wave.unsqueeze(1)

    def init_stream(self, device=None) -> StreamingState:
        dev = next(self.parameters()).device if device is None else torch.device(device)
        return StreamingState(
            in_buf=self.in_conv.init_state(dev),
            mel_hists=[b.init_state(dev) for b in self.mel_blocks],
            up_states=[u.init_state(dev) for u in self.ups],
            mrf_states=[m.init_state(dev) for m in self.mrfs],
            post_buf=self.conv_post.init_state(dev),
            ola=StreamingOLA(n_fft=self.n_fft, hop_length=self.hop_length, device=dev, dtype=torch.float32),
            frame_offset=0,
            flushed=False,
        )

    @torch.inference_mode()
    def stream_chunk(self, mel_chunk: torch.Tensor, state: StreamingState) -> torch.Tensor:
        if state.flushed:
            raise RuntimeError("Stream already flushed; call init_stream() for a new utterance")
        m = mel_chunk.unsqueeze(0) if mel_chunk.ndim == 2 else mel_chunk
        if m.shape[0] != 1:
            raise ValueError("Streaming supports batch size 1")
        if m.shape[-1] == 0:
            return torch.empty(0, dtype=torch.float32, device=m.device)
        with torch.autocast(device_type=m.device.type, enabled=False):
            state.frame_offset += m.shape[-1]
            x_in = (m.float() - self.mel_mean) / self.mel_std
            h, state.in_buf = self.in_conv.stream_step(x_in, state.in_buf)
            h = self.in_norm(h)
            for i, blk in enumerate(self.mel_blocks):
                h, state.mel_hists[i] = blk(h, state.mel_hists[i])
            x = self.to_up(h)
            for i, (up, mrf) in enumerate(zip(self.ups, self.mrfs, strict=True)):
                if x.shape[-1] == 0:
                    return torch.empty(0, dtype=torch.float32, device=m.device)
                x = self.acts[i](x)
                x, state.up_states[i] = up.stream_step(x, state.up_states[i])
                x = mrf.stream_step(x, state.mrf_states[i])
            if x.shape[-1] == 0:
                return torch.empty(0, dtype=torch.float32, device=m.device)
            x = self.acts[-1](x)
            raw, state.post_buf = self.conv_post.stream_step(x, state.post_buf)
            if raw.shape[-1] == 0:
                return torch.empty(0, dtype=torch.float32, device=m.device)
            spec = self._raw_to_complex(raw)
            return state.ola.push(spec[0])

    @torch.inference_mode()
    def stream_flush(self, state: StreamingState) -> torch.Tensor:
        if state.flushed:
            raise RuntimeError("Stream already flushed; call init_stream() for a new utterance")
        state.flushed = True
        dev = state.in_buf.device
        with torch.autocast(device_type=dev.type, enabled=False):
            if state.frame_offset == 0:
                state.ola.flush()
                return torch.empty(0, dtype=torch.float32, device=dev)
            x = torch.empty((1, 192, 0), dtype=torch.float32, device=dev)
            for i, (up, mrf) in enumerate(zip(self.ups, self.mrfs, strict=True)):
                x = self.acts[i](x) if x.shape[-1] > 0 else x
                y1, state.up_states[i] = up.stream_step(x, state.up_states[i])
                y2, state.up_states[i] = up.stream_flush(state.up_states[i])
                yu = torch.cat((y1, y2), dim=-1)
                m1 = mrf.stream_step(yu, state.mrf_states[i])
                m2 = mrf.stream_flush(state.mrf_states[i])
                x = torch.cat((m1, m2), dim=-1)
            x = self.acts[-1](x) if x.shape[-1] > 0 else torch.empty((1, 48, 0), dtype=torch.float32, device=dev)
            r1, state.post_buf = self.conv_post.stream_step(x, state.post_buf)
            r2, state.post_buf = self.conv_post.stream_flush(state.post_buf)
            raw = torch.cat((r1, r2), dim=-1)
            parts = []
            if raw.shape[-1] > 0:
                parts.append(state.ola.push(self._raw_to_complex(raw)[0]))
            parts.append(state.ola.flush())
            return torch.cat(parts) if parts else torch.empty(0, dtype=torch.float32, device=dev)


def build_generator(arm: str = "snake_base") -> nn.Module:
    if arm not in ("snake_base", "snake_harm"):
        raise ValueError(f"Unknown Stage 1 v4 arm: {arm!r}")
    return HybridSnakeISTFT16Generator(arm=arm)


class GeneratorEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def copy_from(self, model: nn.Module):
        for sp, mp in zip(self.shadow.parameters(), model.parameters(), strict=True):
            sp.copy_(mp.detach())

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for sp, mp in zip(self.shadow.parameters(), model.parameters(), strict=True):
            sp.lerp_(mp.detach(), 1.0 - d)
