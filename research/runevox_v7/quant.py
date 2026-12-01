"""RuneVox v7 W8A8 PTQ & QAT helpers matching the exact 53 folded INT8 matrices in `schema.rs` & `export.py`."""
from __future__ import annotations

import torch
from torch import nn

from research.runevox_v6.quant import QuantLinear1x1Wrapper, fake_quant_sym_rows


def _is_quant_head_2d_pw(name: str, mod: nn.Module) -> bool:
    return isinstance(mod, nn.Conv2d) and mod.kernel_size == (1, 1) and ("pw1" in name or "pw2" in name)


def is_v7_planner_w8_param(name: str, p: torch.Tensor) -> bool:
    """Exact 25 large 2D linear/conv matrices inside PhonePlannerV7 quantized by `schema.rs`."""
    clean = name.replace(".inner.", ".")
    if p.ndim < 2 or p.numel() < 16384:
        return False
    if p.shape[0] % 8 != 0 or p.shape[1] % 8 != 0:
        return False
    if any(k in clean for k in ("emb", "dwconv", "norm", "ada", "t_mlp", "y_in", "v_proj", "dur_proj")):
        return False
    if clean.endswith("prosody_head.out_proj.weight"):
        return False
    return True


def is_v7_unified_w8_param(mod_name: str, name: str, p: torch.Tensor) -> bool:
    """Exact 53-matrix W8A8 policy across planner (25), adapter (3), trunk (17), and head (8)."""
    clean = name.replace(".inner.", ".")
    if mod_name == "planner":
        return is_v7_planner_w8_param(clean, p)
    if mod_name == "adapter":
        return clean in ("in_proj.weight", "pw1.weight", "pw2.weight")
    if mod_name == "trunk":
        if clean.startswith("aux_mel"):
            return False
        return clean == "in_proj.weight" or clean.endswith(".pw1.weight") or clean.endswith(".pw2.weight")
    if mod_name == "head":
        return (
            clean in ("up_proj.weight", "cond_proj.weight")
            or clean.endswith(".pw1.weight")
            or clean.endswith(".pw2.weight")
        )
    return False


def _set_module_attr(root: nn.Module, full_name: str, new_mod: nn.Module) -> None:
    parts = full_name.split(".")
    parent = root
    for p_name in parts[:-1]:
        parent = getattr(parent, p_name)
    setattr(parent, parts[-1], new_mod)


def wrap_v7_planner_w8a8_inplace(planner: nn.Module) -> int:
    """Wrap all 25 W8A8 matrices inside `PhonePlannerV7` with exact `export.py` norm folding."""
    targets: list[tuple[str, nn.Module, nn.Parameter | None]] = []
    for full_name, sub in planner.named_modules():
        if not full_name or isinstance(sub, QuantLinear1x1Wrapper) or full_name.endswith(".inner") or ".inner." in full_name:
            continue
        if not isinstance(sub, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            continue
        w_name = f"{full_name}.weight"
        if not is_v7_planner_w8_param(w_name, sub.weight):
            continue

        # Match algebraic RMSNorm folds performed in `export.py`:
        # - `attn{0,1}.qkv` folds `attn{0,1}.norm1.weight`
        # - `attn{0,1}.ff1` folds `attn{0,1}.norm2.weight`
        # - `prosody_head.attn_block.attn.qkv` folds `prosody_head.attn_block.attn.norm1.weight`
        # - `prosody_head.attn_block.attn.ff1` folds `prosody_head.attn_block.attn.norm2.weight`
        in_fold: nn.Parameter | None = None
        if full_name.endswith(".qkv"):
            parent_name = full_name.rsplit(".", 1)[0]
            parent_mod = planner.get_submodule(parent_name)
            if hasattr(parent_mod, "norm1"):
                in_fold = parent_mod.norm1.weight
        elif full_name.endswith(".ff1"):
            parent_name = full_name.rsplit(".", 1)[0]
            parent_mod = planner.get_submodule(parent_name)
            if hasattr(parent_mod, "norm2"):
                in_fold = parent_mod.norm2.weight
        targets.append((full_name, sub, in_fold))

    for full_name, sub, in_fold in targets:
        _set_module_attr(
            planner,
            full_name,
            QuantLinear1x1Wrapper(sub, w_bits=8, a_bits=8, in_fold_param=in_fold),
        )
    return len(targets)


def wrap_v7_for_qat_inplace(model: nn.Module, quantize_planner: bool = True) -> dict:
    """Wrap all 53 (or 28 acoustic-only) W8A8 matrices matching `schema.rs` and `export.py` folding.

    Exact matrix counts:
    - `planner`: 25 (`conv0..2.{pw1,pw2}` = 6, `attn0..1.{qkv,out_proj,ff1,ff2}` = 8, `dur_fc1` = 1,
      `flow.conv0..2.{pw1,pw2}` = 6, `flow.attn.{qkv,out_proj,ff1,ff2}` = 4) with `norm1`/`norm2` folds
    - `adapter`: 3 (`in_proj[:192]` -> `adapter.h_proj`, `pw1`, `pw2`)
    - `trunk`: 17 (`in_proj[:192]` folded with `adapter.out_norm` -> `trunk.in_proj_phone`, 8x `{pw1,pw2}`)
    - `head`: 8 (`up_proj` folded with `head.in_norm`, `cond_proj` folded with `head.sub_norm`,
      3x `blocks.i.pw1`, 3x `blocks.i.pw2` folded with `blocks.i.gamma`)
    """
    n_planner = wrap_v7_planner_w8a8_inplace(model.planner) if quantize_planner else 0
    n_acoustic = 0

    for mod_name, root in (("adapter", model.adapter), ("trunk", model.trunk), ("head", model.head)):
        targets: list[tuple[str, nn.Module, int | None, nn.Parameter | None, nn.Parameter | None]] = []
        for full_name, child in root.named_modules():
            if not full_name or isinstance(child, QuantLinear1x1Wrapper) or full_name.endswith(".inner") or ".inner." in full_name:
                continue
            if mod_name == "trunk" and full_name.startswith("aux_mel"):
                continue
            if not isinstance(child, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                continue

            in_slice_end: int | None = None
            in_fold_param: nn.Parameter | None = None
            out_fold_param: nn.Parameter | None = None

            if mod_name == "adapter" and full_name == "in_proj":
                in_slice_end = 192
            elif mod_name == "trunk" and full_name == "in_proj":
                in_slice_end = 192
                in_fold_param = model.adapter.out_norm.weight
            elif mod_name == "head" and full_name == "up_proj":
                in_fold_param = root.in_norm.weight
            elif mod_name == "head" and full_name == "cond_proj":
                in_fold_param = root.sub_norm.weight
            elif mod_name == "head" and _is_quant_head_2d_pw(full_name, child):
                if full_name.startswith("blocks.") and full_name.endswith(".pw2"):
                    blk_idx = int(full_name.split(".")[1])
                    blk = root.blocks[blk_idx]
                    if hasattr(blk, "gamma"):
                        out_fold_param = blk.gamma
            elif is_v7_unified_w8_param(mod_name, f"{full_name}.weight", child.weight):
                pass
            else:
                continue

            targets.append((full_name, child, in_slice_end, in_fold_param, out_fold_param))

        for full_name, child, in_slice_end, in_fold_param, out_fold_param in targets:
            _set_module_attr(
                root,
                full_name,
                QuantLinear1x1Wrapper(
                    child,
                    w_bits=8,
                    a_bits=8,
                    in_slice_end=in_slice_end,
                    in_fold_param=in_fold_param,
                    out_fold_param=out_fold_param,
                ),
            )
            n_acoustic += 1

    return dict(
        n_wrapped=n_planner + n_acoustic,
        n_planner=n_planner,
        n_acoustic=n_acoustic,
        quantize_planner=quantize_planner,
    )


def apply_w8_ptq_planner_inplace(planner: nn.Module) -> int:
    """Simulate deployed W8A8 + FP16 quantization on `PhonePlannerV7` alone."""
    n_q = wrap_v7_planner_w8a8_inplace(planner)
    with torch.no_grad():
        for name, p in planner.named_parameters():
            if not is_v7_planner_w8_param(name, p) and p.ndim >= 2:
                p.data.copy_(p.data.half().to(p.dtype))
    return n_q


def apply_w8_ptq_folded_inplace(model: nn.Module) -> int:
    """Simulate exact deployed `runevox-pack-v7 --w8` quantization (53 folded W8A8 + FP16 residuals)."""
    info = wrap_v7_for_qat_inplace(model, quantize_planner=True)
    with torch.no_grad():
        for mod_name, root in (
            ("planner", model.planner),
            ("adapter", model.adapter),
            ("trunk", model.trunk),
            ("head", model.head),
        ):
            for name, p in root.named_parameters():
                clean = name.replace(".inner.", ".")
                if mod_name == "trunk" and clean.startswith("aux_mel"):
                    continue
                if p.ndim < 2:
                    continue
                if mod_name == "adapter" and clean == "in_proj.weight":
                    # Only [:, 192:] (emb_proj + side_proj) is stored in FP16; [:, :192] is W8A8-wrapped.
                    p.data[:, 192:].copy_(p.data[:, 192:].half().to(p.dtype))
                elif mod_name == "trunk" and clean == "in_proj.weight":
                    # Only [:, 192:] (in_proj_frame) is stored in FP16; [:, :192] is W8A8-wrapped.
                    p.data[:, 192:].copy_(p.data[:, 192:].half().to(p.dtype))
                elif not is_v7_unified_w8_param(mod_name, clean, p):
                    p.data.copy_(p.data.half().to(p.dtype))
    return int(info["n_wrapped"])
