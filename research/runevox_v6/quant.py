"""ARM-co-designed quantization (W8A32, W8A8, W4A8 group-32) for RuneVox v6 PTQ & QAT.

Matches ARMv8.2+ `asimddp` (`SDOT`) and ARMv8.6+ `i8mm` (`SMMLA`) integer matmul semantics:
- **W8A32**: Per-output-row symmetric INT8 weights (`[-127, 127]`), FP32 activations (current baseline).
- **W8A8**:  Per-output-row symmetric INT8 weights (`[-127, 127]`) x per-token symmetric INT8 activations
  (`[-127, 127]`) -> INT32 accumulation -> single FP32 epilogue scale (`s_w[m] * s_x[n]`, zero-point free!).
- **W4A8**:  Group-32 symmetric INT4 weights (`[-7, 7]`, Arm KleidiAI `qsi4` layout) on large matrices
  (`>= 16,384` params) + W8A8 on small high-MAC 2D-STFT `pw1/pw2` matrices, x per-group-32 / per-token
  symmetric INT8 activations -> INT32 group dot -> FP32 scale accumulation!
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .model import RuneVoxV6Unified, is_shipped_w8_param_v6


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    # Match Rust f32::round() ties-away-from-zero in forward, identity STE in backward
    with torch.no_grad():
        x64 = x.to(torch.float64)
        q = torch.trunc(x64 + torch.copysign(torch.full_like(x64, 0.5), x64)).to(x.dtype)
    return x + (q - x).detach()


def fake_quant_sym_rows(w: torch.Tensor, qmax: int = 127) -> torch.Tensor:
    """Per-output-row symmetric fake quantization (INT8 `qmax=127` or INT4 `qmax=7`) with STE."""
    flat = w.float().reshape(w.shape[0], -1)
    scale = (flat.abs().amax(dim=1, keepdim=True) / float(qmax)).clamp_min(1e-8)
    q = _ste_round(flat / scale).clamp(-float(qmax), float(qmax))
    return (q * scale).reshape_as(w).to(w.dtype)


def fake_quant_sym_group(w: torch.Tensor, group_size: int = 32, qmax: int = 7) -> torch.Tensor:
    """Per-output-row, per-K-group symmetric INT4/INT8 fake quantization (`group_size=32`) with STE."""
    out_c = w.shape[0]
    flat = w.float().reshape(out_c, -1)
    k = flat.shape[1]
    if k % group_size != 0:
        return fake_quant_sym_rows(w, qmax=qmax)
    g = flat.view(out_c, k // group_size, group_size)
    scale = (g.abs().amax(dim=-1, keepdim=True) / float(qmax)).clamp_min(1e-8)
    q = _ste_round(g / scale).clamp(-float(qmax), float(qmax))
    return (q * scale).reshape_as(w).to(w.dtype)


def fake_quant_act_token_int8(x: torch.Tensor, channel_dim: int = 1, group_size: int | None = None) -> torch.Tensor:
    """Per-token (each frame/bin) symmetric INT8 activation fake quantization matching `SDOT`/`SMMLA`."""
    xf = x.float()
    if group_size is not None and xf.shape[channel_dim] % group_size == 0:
        # Move channel_dim to last, split into [..., n_groups, group_size]
        perm = [d for d in range(xf.ndim) if d != channel_dim] + [channel_dim]
        inv_perm = [0] * xf.ndim
        for i, d in enumerate(perm):
            inv_perm[d] = i
        xt = xf.permute(*perm)
        orig = xt.shape
        xg = xt.reshape(*orig[:-1], orig[-1] // group_size, group_size)
        scale = (xg.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        q = _ste_round(xg / scale).clamp(-127.0, 127.0)
        return (q * scale).reshape(orig).permute(*inv_perm).to(x.dtype)
    scale = (xf.abs().amax(dim=channel_dim, keepdim=True) / 127.0).clamp_min(1e-8)
    q = _ste_round(xf / scale).clamp(-127.0, 127.0)
    return (q * scale).to(x.dtype)


class QuantLinear1x1Wrapper(nn.Module):
    """Drop-in QAT/PTQ wrapper around a pointwise `Conv1d`/`Conv2d`/`Linear` layer (`W8A8` or `W4A8`).

    Supports exact parity with `export.py` algebraic folding:
    - `in_slice_end`: quantize only the leading `[:in_slice_end]` input channels (matching
      `adapter.h_proj` `[:128]` and `trunk.in_proj_phone` `[:192]`, leaving residual slices FP32).
    - `in_fold_param`: optional 1-D `RMSNorm.weight` folded into the quantized input columns at
      export (`trunk.in_proj_phone`, `head.up_proj`, `head.cond_proj`), dividing out the gain on
      the activation side so fake quantization sees the exact unit-RMS input and folded weights.
    - `out_fold_param`: optional 1-D residual `gamma` folded into quantized output rows at export
      (`head.block.{0..2}.pw2`), dividing out `gamma` on return so the caller's `* gamma` yields
      the exact folded quantized output.
    """

    def __init__(
        self,
        inner: nn.Module,
        w_bits: int = 8,
        a_bits: int = 8,
        group_size: int = 32,
        in_slice_end: int | None = None,
        in_fold_param: nn.Parameter | None = None,
        out_fold_param: nn.Parameter | None = None,
    ):
        super().__init__()
        self.inner = inner
        self.w_bits = int(w_bits)
        self.a_bits = int(a_bits)
        self.group_size = int(group_size)
        self.in_slice_end = in_slice_end
        # Keep non-owning references outside `_parameters` so state_dict keys stay unchanged.
        self.__dict__["_in_fold_param"] = in_fold_param
        self.__dict__["_out_fold_param"] = out_fold_param
        assert self.w_bits in (4, 8)
        assert self.a_bits in (8, 32)

    def _quant_w(self, w: torch.Tensor) -> tuple[torch.Tensor, int | None]:
        if self.w_bits == 4:
            return fake_quant_sym_group(w, group_size=self.group_size, qmax=7), self.group_size
        return fake_quant_sym_rows(w, qmax=127), None

    def _apply_op(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
        if isinstance(self.inner, nn.Conv1d):
            return F.conv1d(x, w, b, self.inner.stride, self.inner.padding, self.inner.dilation, self.inner.groups)
        if isinstance(self.inner, nn.Conv2d):
            return F.conv2d(x, w, b, self.inner.stride, self.inner.padding, self.inner.dilation, self.inner.groups)
        if isinstance(self.inner, nn.Linear):
            return F.linear(x, w, b)
        raise TypeError(f"Unsupported inner layer {type(self.inner)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.inner.weight
        b = self.inner.bias
        is_linear = isinstance(self.inner, nn.Linear)
        ch_dim = -1 if is_linear else 1
        in_fold: nn.Parameter | None = self.__dict__.get("_in_fold_param")
        out_fold: nn.Parameter | None = self.__dict__.get("_out_fold_param")

        if self.in_slice_end is not None:
            k = self.in_slice_end
            if is_linear:
                x_q_in, x_rest = x[..., :k], x[..., k:]
                w_q_in, w_rest = w[:, :k], w[:, k:]
            else:
                x_q_in, x_rest = x[:, :k], x[:, k:]
                w_q_in, w_rest = w[:, :k], w[:, k:]
            if in_fold is not None:
                g = in_fold.to(dtype=x_q_in.dtype)
                active = g.abs() >= 1e-6
                g_div = torch.where(active, g, torch.ones_like(g))
                if is_linear:
                    x_q_in = torch.where(active, x_q_in / g_div, torch.zeros_like(x_q_in))
                    w_q_in = w_q_in * g[None, :]
                elif isinstance(self.inner, nn.Conv1d):
                    x_q_in = torch.where(active[None, :, None], x_q_in / g_div[None, :, None], torch.zeros_like(x_q_in))
                    w_q_in = w_q_in * g[None, :, None]
                else:
                    x_q_in = torch.where(active[None, :, None, None], x_q_in / g_div[None, :, None, None], torch.zeros_like(x_q_in))
                    w_q_in = w_q_in * g[None, :, None, None]
            wq, act_gs = self._quant_w(w_q_in)
            xq = fake_quant_act_token_int8(x_q_in, channel_dim=ch_dim, group_size=act_gs) if self.a_bits == 8 else x_q_in
            return self._apply_op(xq, wq, b) + self._apply_op(x_rest, w_rest, None)

        x_in = x
        w_in = w
        if in_fold is not None:
            g = in_fold.to(dtype=x_in.dtype)
            active = g.abs() >= 1e-6
            g_div = torch.where(active, g, torch.ones_like(g))
            if is_linear:
                x_in = torch.where(active, x_in / g_div, torch.zeros_like(x_in))
                w_in = w_in * g[None, :]
            elif isinstance(self.inner, nn.Conv1d):
                x_in = torch.where(active[None, :, None], x_in / g_div[None, :, None], torch.zeros_like(x_in))
                w_in = w_in * g[None, :, None]
            else:
                x_in = torch.where(active[None, :, None, None], x_in / g_div[None, :, None, None], torch.zeros_like(x_in))
                w_in = w_in * g[None, :, None, None]

        g_out_safe: torch.Tensor | None = None
        if out_fold is not None:
            g_o = out_fold.to(dtype=w_in.dtype)
            g_out_safe = torch.where(g_o.abs() >= 1e-6, g_o, torch.ones_like(g_o))
            if is_linear:
                w_in = w_in * g_out_safe[:, None]
            elif isinstance(self.inner, nn.Conv1d):
                w_in = w_in * g_out_safe[:, None, None]
            else:
                w_in = w_in * g_out_safe[:, None, None, None]

        wq, act_gs = self._quant_w(w_in)
        xq = fake_quant_act_token_int8(x_in, channel_dim=ch_dim, group_size=act_gs) if self.a_bits == 8 else x_in
        y = self._apply_op(xq, wq, b)
        if g_out_safe is not None:
            if is_linear:
                y = y / g_out_safe
            elif isinstance(self.inner, nn.Conv1d):
                y = y / g_out_safe[None, :, None]
            else:
                y = y / g_out_safe[None, :, None, None]
        return y


def _is_quant_head_2d_pw(name: str, mod: nn.Module) -> bool:
    return isinstance(mod, nn.Conv2d) and mod.kernel_size == (1, 1) and ("pw1" in name or "pw2" in name)


def wrap_v6_for_quant_inplace(
    model: RuneVoxV6Unified,
    mode: str = "w8a8",
    group_size: int = 32,
) -> dict:
    """Wrap all 28 shipped `adapter`, `trunk`, and `head` pointwise GEMMs matching `schema.rs` and `export.py`.

    - Matches the exact 28 matrices selected by `is_runevox_v6_w8_tensor` in `crates/runevox-voice/src/schema.rs`:
      `adapter.{h_proj,pw1,pw2}` (3), `trunk.{in_proj_phone, block.0..7.{pw1,pw2}}` (17),
      `head.{up_proj,cond_proj, block.0..2.{pw1,pw2}}` (8).
    - Algebraically folds `adapter.out_norm` into `trunk.in_proj_phone`, `head.in_norm` into
      `head.up_proj`, `head.sub_norm` into `head.cond_proj`, and `head.block.i.gamma` into
      `head.block.i.pw2` during fake quantization so QAT matches the deployed folded archive.
    - Keeps `planner`, `dwconv`, `gain_proj`, `phase_out`, `subgain_proj`, and norms unquantized in FP16/FP32.
    """
    assert mode in ("w8a8", "w4a8")
    large_w_bits = 4 if mode == "w4a8" else 8
    n_w4, n_w8 = 0, 0

    for mod_name, root in (("adapter", model.adapter), ("trunk", model.trunk), ("head", model.head)):
        # Collect targets first so we don't mutate during iteration
        targets: list[tuple[nn.Module, str, int, int | None, nn.Parameter | None, nn.Parameter | None]] = []
        for full_name, child in root.named_modules():
            if not full_name or isinstance(child, QuantLinear1x1Wrapper):
                continue
            if mod_name == "trunk" and full_name.startswith("aux_mel"):
                continue
            if not isinstance(child, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                continue
            in_slice_end: int | None = None
            in_fold_param: nn.Parameter | None = None
            out_fold_param: nn.Parameter | None = None

            if mod_name == "adapter" and full_name == "in_proj":
                w_bits = large_w_bits
                in_slice_end = 128
            elif mod_name == "trunk" and full_name == "in_proj":
                w_bits = large_w_bits
                in_slice_end = 192
                in_fold_param = model.adapter.out_norm.weight
            else:
                p = child.weight
                if is_shipped_w8_param_v6(mod_name, f"{full_name}.weight", p):
                    w_bits = large_w_bits
                elif mod_name == "head" and _is_quant_head_2d_pw(full_name, child):
                    w_bits = 8
                else:
                    continue
                if mod_name == "head" and full_name == "up_proj" and hasattr(root, "in_norm"):
                    in_fold_param = root.in_norm.weight
                elif mod_name == "head" and full_name == "cond_proj" and hasattr(root, "sub_norm"):
                    in_fold_param = root.sub_norm.weight
                elif mod_name == "head" and full_name.startswith("blocks.") and full_name.endswith(".pw2"):
                    blk_idx = int(full_name.split(".")[1])
                    blk = root.blocks[blk_idx]
                    if hasattr(blk, "gamma"):
                        out_fold_param = blk.gamma

            parts = full_name.split(".")
            parent = root
            for tok in parts[:-1]:
                parent = getattr(parent, tok)
            targets.append((parent, parts[-1], w_bits, in_slice_end, in_fold_param, out_fold_param))

        for parent, attr, w_bits, in_slice_end, in_fold_param, out_fold_param in targets:
            inner = getattr(parent, attr)
            setattr(
                parent,
                attr,
                QuantLinear1x1Wrapper(
                    inner,
                    w_bits=w_bits,
                    a_bits=8,
                    group_size=group_size,
                    in_slice_end=in_slice_end,
                    in_fold_param=in_fold_param,
                    out_fold_param=out_fold_param,
                ),
            )
            if w_bits == 4:
                n_w4 += 1
            else:
                n_w8 += 1

    return dict(mode=mode, group_size=group_size, n_w4_layers=n_w4, n_w8_layers=n_w8)


def estimate_quant_archive_mb(model: RuneVoxV6Unified, mode: str = "w4a8", group_size: int = 32) -> float:
    """Estimate packed single-archive `.runevox` size in MB for `w8a32`, `w8a8`, or `w4a8`."""
    assert mode in ("w8a32", "w8a8", "w4a8")
    total_b = 14_000
    for mod_name, mod in (("planner", model.planner), ("adapter", model.adapter), ("trunk", model.trunk), ("head", model.head)):
        for name, p in mod.named_parameters():
            if mod_name == "trunk" and name.startswith("aux_mel"):
                continue
            if "norm" in name and name != "final_norm.weight":
                continue
            clean = name.replace(".inner.", ".")
            n = p.numel()
            if p.ndim == 1:
                total_b += n * 4
            elif is_shipped_w8_param_v6(mod_name, clean, p):
                if mode == "w4a8":
                    # Packed 4-bit weights (0.5 B/param) + FP16 scale per 32-element group
                    total_b += (n + 1) // 2 + (n // group_size) * 2
                else:
                    total_b += n + p.shape[0] * 4
            elif mode in ("w8a8", "w4a8") and mod_name == "head" and ("pw1" in clean or "pw2" in clean):
                total_b += n + p.shape[0] * 4
            else:
                total_b += n * 2
    return round(total_b / 1e6, 3)
