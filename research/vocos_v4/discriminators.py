"""Stage 1 v4 Critics: 512-ch MPD (periods 1,2,3,5,7,11) + 64-ch 3-channel MRD (re, im, log-mag).

Notice of modifications: `PeriodDiscriminator` / `MultiPeriodDiscriminator` are adapted from the
inherited `DiscriminatorP` pattern in HiFi-GAN (MIT, Copyright (c) 2020 Jungil Kong), VITS (MIT,
Copyright (c) 2021 Jaehyeon Kim), and MB-iSTFT-VITS (Apache-2.0, Masaya Kawamura); modified here
with periods `(1, 2, 3, 5, 7, 11)`, channel depths `(1, 32, 128, 256, 512, 512)`, strides
`(3, 3, 3, 3, 1)`, height-one 2D reflection padding for deterministic CUDA backward gradients, and
`torch.nn.utils.parametrizations.weight_norm`. See root `CREDITS` for complete licenses and notices.
"""
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from .features import periodic_hann

LRELU_SLOPE = 0.1
MPD_PERIODS = (1, 2, 3, 5, 7, 11)
MRD_RESOLUTIONS = ((512, 128), (1024, 256), (2048, 512))
CRITIC_WEIGHTS = tuple([5.0 / 6.0] * len(MPD_PERIODS) + [0.5] * len(MRD_RESOLUTIONS))


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        channels = (1, 32, 128, 256, 512, 512)
        strides = (3, 3, 3, 3, 1)
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(c_in, c_out, kernel_size=(5, 1), stride=(s, 1), padding=(2, 0)))
                for c_in, c_out, s in zip(channels[:-1], channels[1:], strides, strict=True)
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(512, 1, kernel_size=(3, 1), stride=(1, 1), padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        fmap = []
        bsz, ch, length = x.shape
        rem = (-length) % self.period
        if rem:
            x = F.pad(x.unsqueeze(2), (0, rem, 0, 0), mode="reflect").squeeze(2)
            length += rem
        x = x.view(bsz, ch, length // self.period, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=MPD_PERIODS):
        super().__init__()
        self.discriminators = nn.ModuleList([PeriodDiscriminator(p) for p in periods])

    def forward(self, x: torch.Tensor):
        logits, fmaps = [], []
        for disc in self.discriminators:
            y, f = disc(x)
            logits.append(y)
            fmaps.append(f)
        return logits, fmaps


class ComplexLogMagResolutionDiscriminator(nn.Module):
    """2D critic over normalized (real, imag, clipped log-magnitude) STFT, DC through Nyquist."""

    def __init__(self, n_fft: int, hop_length: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        win = periodic_hann(n_fft, dtype=torch.float32)
        self.register_buffer("window", win, persistent=False)
        self.win_l2 = float(torch.linalg.vector_norm(win).item())

        specs = (
            (3, 32, (3, 7), (1, 1)),
            (32, 64, (3, 5), (2, 1)),
            (64, 64, (3, 5), (2, 1)),
            (64, 64, (3, 3), (2, 1)),
            (64, 64, (3, 3), (1, 1)),
        )
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(ci, co, kernel_size=k, stride=s, padding=(k[0] // 2, k[1] // 2)))
                for ci, co, k, s in specs
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(64, 1, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)))

    def _spec_features(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            spec = torch.stft(
                x[:, 0].float(),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window,
                center=False,
                normalized=False,
                return_complex=True,
            )
            scale = 1.0 / self.win_l2
            re = spec.real * scale
            im = spec.imag * scale
            log_mag = torch.sqrt(re.square() + im.square() + 1e-12).log().clamp(-10.0, 3.0)
            return torch.stack((re, im, log_mag), dim=1)

    def forward(self, x: torch.Tensor):
        fmap = []
        h = self._spec_features(x)
        for conv in self.convs:
            h = F.leaky_relu(conv(h), LRELU_SLOPE)
            fmap.append(h)
        h = self.conv_post(h)
        fmap.append(h)
        return h.flatten(1), fmap


class MultiResolutionDiscriminator(nn.Module):
    def __init__(self, resolutions=MRD_RESOLUTIONS):
        super().__init__()
        self.discriminators = nn.ModuleList([ComplexLogMagResolutionDiscriminator(n, h) for n, h in resolutions])

    def forward(self, x: torch.Tensor):
        logits, fmaps = [], []
        for disc in self.discriminators:
            y, f = disc(x)
            logits.append(y)
            fmaps.append(f)
        return logits, fmaps


class VocosV4Discriminators(nn.Module):
    def __init__(self):
        super().__init__()
        self.mpd = MultiPeriodDiscriminator()
        self.mrd = MultiResolutionDiscriminator()
        self.critic_weights = CRITIC_WEIGHTS

    def forward(self, x: torch.Tensor, use_bf16: bool = False):
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=use_bf16 and x.device.type == "cuda"):
            mpd_logits, mpd_fmaps = self.mpd(x)
            mrd_logits, mrd_fmaps = self.mrd(x)
        return mpd_logits + mrd_logits, mpd_fmaps + mrd_fmaps
