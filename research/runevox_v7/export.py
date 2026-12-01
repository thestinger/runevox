"""Export RuneVox v7 unified EMA checkpoint (`PhonePlannerV7(flow)` + `AdapterV7` + `UnifiedTrunk(L=1)` + `H512Hop128Head`)
with verified algebraic folding and deterministic CPU-FP32 golden parity fixtures for `runevox-pack-v7` & `runevox-verify-v7`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
from pathlib import Path

if __package__ != "research.runevox_v7":
    raise RuntimeError("Invoke via: ./research/runevox_v7/run.sh export ...")

import numpy as np
import torch

from research.export_v3v4.export import save_tensors
from research.stage2_v3.features import is_stress_phone
from research.vocos_v4.data import SEAL, read_json

from .features import (
    PHONE_CLASS_LUT,
    SIDE_FEAT_DIM_V7,
    extract_phone_side_features_v7,
    phone_classes_np,
)
from .model_unified import RuneVoxV7Unified, apply_w8_ptq_inplace_v7

RUNEVOX_V7_SCHEMA_VERSION = 0x5256_0701


def _splitmix64_next(state: int) -> tuple[int, int]:
    mask = 0xFFFF_FFFF_FFFF_FFFF
    state = (state + 0x9E37_79B9_7F4A_7C15) & mask
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & mask
    return state, (z ^ (z >> 31)) & mask


def _splitmix64_normal_pair(state: int) -> tuple[int, float, float]:
    state, v1 = _splitmix64_next(state)
    state, v2 = _splitmix64_next(state)
    inv = 1.0 / float(1 << 53)
    u1 = float((v1 >> 11) + 1) * inv
    u2 = float((v2 >> 11) + 1) * inv
    r = math.sqrt(-2.0 * math.log(u1))
    theta = math.tau * u2
    return state, float(np.float32(r * math.cos(theta))), float(np.float32(r * math.sin(theta)))


def splitmix64_base_and_flow_noise(seed: int, n_ac: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Python equivalent of Rust `PlanNoise::from_seed(seed)` + `ProsodyFlow` noise fill."""
    mask = 0xFFFF_FFFF_FFFF_FFFF
    s_base = (int(seed) ^ 0x51A7_E301) & mask
    _, e0, e1 = _splitmix64_normal_pair(s_base)
    base_eps = np.array([e0, e1], dtype=np.float32)

    s_flow = (int(seed) ^ 0x51A7_E309) & mask
    l_kn = int(n_ac) + 1
    flat = np.empty(l_kn * 4, dtype=np.float32)
    for idx in range(0, l_kn * 4, 2):
        s_flow, z0, z1 = _splitmix64_normal_pair(s_flow)
        flat[idx] = z0
        flat[idx + 1] = z1
    return base_eps, flat.reshape(l_kn, 4)


def load_v7_checkpoint_verified(ckpt_path: Path) -> tuple[RuneVoxV7Unified, dict, str]:
    raw = ckpt_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    st = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    cfg = st["cfg"]
    p_cfg = cfg["planner_cfg"]
    if (
        p_cfg.get("head") != "flow"
        or int(p_cfg.get("dim", 0)) != 192
        or int(p_cfg.get("expansion", 0)) != 512
        or int(p_cfg.get("side_dim", 0)) != SIDE_FEAT_DIM_V7
        or int(p_cfg.get("flow_dim", 128)) != 128
        or bool(cfg.get("decouple_adapter", False))
    ):
        raise ValueError(f"Expected production RuneVox v7 arch (flow 192/512/s22/f128), got {p_cfg}")
    model = RuneVoxV7Unified(
        planner_head="flow",
        planner_dim=192,
        planner_exp=512,
        planner_side_dim=SIDE_FEAT_DIM_V7,
        planner_flow_dim=128,
        use_h_phone=True,
        head_name="h512_hop128",
        input_lookahead=1,
        planner_dropout=0.0,
        acoustic_dropout=0.0,
    ).eval()
    sd = {k.replace(".inner.", "."): v for k, v in st["ema"].items()}
    model.load_state_dict(sd, strict=True)
    return model, cfg, sha


@torch.inference_mode()
def export_runevox_v7(ckpt_path: Path, out_dir: Path) -> tuple[RuneVoxV7Unified, str]:
    model, cfg, ckpt_sha = load_v7_checkpoint_verified(ckpt_path)

    p = model.planner
    fl = p.prosody_head
    ad = model.adapter
    tr = model.trunk
    hd = model.head

    t: dict[str, np.ndarray] = {}

    # 1. PhonePlannerV7 (62 tensors — pclass_emb algebraically folded into planner.emb!)
    pcls_idx = torch.from_numpy(PHONE_CLASS_LUT.astype(np.int64))
    emb_folded = p.emb.weight.detach().float() + p.pclass_emb.weight.detach().float()[pcls_idx]
    t["planner.emb"] = emb_folded.numpy()
    t["planner.side_proj"] = p.side_proj.weight.detach().float().numpy()

    for i, blk in enumerate((p.conv0, p.conv1, p.conv2)):
        nw = blk.norm.weight.detach().float()
        t[f"planner.conv.{i}.dw"] = (blk.dwconv.weight.detach().float()[:, 0, :] * nw[:, None]).numpy()
        t[f"planner.conv.{i}.pw1"] = blk.pw1.weight.detach().float()[:, :, 0].numpy()
        t[f"planner.conv.{i}.pw2"] = blk.pw2.weight.detach().float()[:, :, 0].numpy()

    for i, blk in enumerate((p.attn0, p.attn1)):
        n1 = blk.norm1.weight.detach().float()
        n2 = blk.norm2.weight.detach().float()
        t[f"planner.attn.{i}.qkv"] = (blk.qkv.weight.detach().float() * n1[None, :]).numpy()
        t[f"planner.attn.{i}.out_proj"] = blk.out_proj.weight.detach().float().numpy()
        t[f"planner.attn.{i}.ff1"] = (blk.ff1.weight.detach().float() * n2[None, :]).numpy()
        t[f"planner.attn.{i}.ff2"] = blk.ff2.weight.detach().float().numpy()

    half = 16
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
    t["planner.rope_inv_freq"] = inv_freq.numpy()
    t["planner.final_norm"] = p.final_norm.weight.detach().float().numpy()

    t["planner.dur_fc1"] = p.dur_fc1.weight.detach().float().numpy()
    t["planner.dur_proj"] = p.dur_proj.weight.detach().float().numpy()
    t["planner.phrase_fc1"] = p.phrase_head.fc1.weight.detach().float().numpy()
    t["planner.phrase_fc2"] = p.phrase_head.fc2.weight.detach().float().numpy()

    t["planner.v_fc1"] = p.v_fc1.weight.detach().float().numpy()
    t["planner.v_proj_w"] = p.v_proj.weight.detach().float().numpy()
    t["planner.v_proj_b"] = p.v_proj.bias.detach().float().numpy()
    t["planner.eos_emb"] = p.eos_emb.detach().float().numpy()

    # ProsodyFlowHead (OT-CFM velocity network)
    t["planner.flow.cond_proj"] = fl.cond_proj.weight.detach().float().numpy()
    t["planner.flow.y_in_w"] = fl.y_in.weight.detach().float().numpy()
    t["planner.flow.y_in_b"] = fl.y_in.bias.detach().float().numpy()
    t["planner.flow.t_mlp_0_w"] = fl.t_mlp[0].weight.detach().float().numpy()
    t["planner.flow.t_mlp_0_b"] = fl.t_mlp[0].bias.detach().float().numpy()
    t["planner.flow.t_mlp_2_w"] = fl.t_mlp[2].weight.detach().float().numpy()
    t["planner.flow.t_mlp_2_b"] = fl.t_mlp[2].bias.detach().float().numpy()
    t["planner.flow.t_freqs"] = fl.t_freqs.detach().float().numpy()

    for i, blk in enumerate(fl.conv_blocks):
        t[f"planner.flow.conv.{i}.norm"] = blk.norm.weight.detach().float().numpy()
        t[f"planner.flow.conv.{i}.dw"] = blk.dwconv.weight.detach().float()[:, 0, :].numpy()
        t[f"planner.flow.conv.{i}.pw1"] = blk.pw1.weight.detach().float()[:, :, 0].numpy()
        t[f"planner.flow.conv.{i}.pw2"] = blk.pw2.weight.detach().float()[:, :, 0].numpy()
        t[f"planner.flow.conv.{i}.ada_w"] = blk.ada.weight.detach().float().numpy()
        t[f"planner.flow.conv.{i}.ada_b"] = blk.ada.bias.detach().float().numpy()

    ab = fl.attn_block
    t["planner.flow.attn.ada_w"] = ab.ada.weight.detach().float().numpy()
    t["planner.flow.attn.ada_b"] = ab.ada.bias.detach().float().numpy()
    fn1 = ab.attn.norm1.weight.detach().float()
    fn2 = ab.attn.norm2.weight.detach().float()
    t["planner.flow.attn.qkv"] = (ab.attn.qkv.weight.detach().float() * fn1[None, :]).numpy()
    t["planner.flow.attn.out_proj"] = ab.attn.out_proj.weight.detach().float().numpy()
    t["planner.flow.attn.ff1"] = (ab.attn.ff1.weight.detach().float() * fn2[None, :]).numpy()
    t["planner.flow.attn.ff2"] = ab.attn.ff2.weight.detach().float().numpy()

    fl_out_nw = fl.out_norm.weight.detach().float()
    t["planner.flow.out_proj_w"] = (fl.out_proj.weight.detach().float() * fl_out_nw[None, :]).numpy()
    t["planner.flow.out_proj_b"] = fl.out_proj.bias.detach().float().numpy()

    # 2. AcousticPhoneAdapterV7 (11 tensors)
    ad_w = ad.in_proj.weight.detach().float()
    t["adapter.h_proj"] = ad_w[:, 0:192].numpy()
    t["adapter.emb_proj"] = (ad.ac_emb.weight.detach().float() @ ad_w[:, 192:256].T).numpy()
    t["adapter.side_proj"] = ad_w[:, 256 : 256 + SIDE_FEAT_DIM_V7].numpy()
    t["adapter.pw1"] = ad.pw1.weight.detach().float()[:, :, 0].numpy()
    t["adapter.pw2"] = ad.pw2.weight.detach().float()[:, :, 0].numpy()
    for i, ps in enumerate(ad.passes):
        nw = ps.norm.weight.detach().float()
        t[f"adapter.pass.{i}.dw"] = (ps.dwconv.weight.detach().float()[:, 0, :] * nw[:, None]).numpy()
        t[f"adapter.pass.{i}.gate"] = ps.res_gate.detach().float().numpy()

    # 3. UnifiedCausalTrunkV6 (26 tensors — identical to v6!)
    tr_in = tr.in_proj.weight.detach().float()[:, :, 0]
    ad_out_nw = ad.out_norm.weight.detach().float()
    t["trunk.in_proj_phone"] = (tr_in[:, 0:192] * ad_out_nw[None, :]).numpy()
    t["trunk.in_proj_frame"] = tr_in[:, 192:200].numpy()
    for i, (step, mlp) in enumerate(zip(tr.steps, tr.mlps, strict=True)):
        nw = step.norm.weight.detach().float()
        t[f"trunk.block.{i}.dw"] = (step.dwconv.conv.weight.detach().float()[:, 0, :] * nw[:, None]).numpy()
        t[f"trunk.block.{i}.pw1"] = mlp.pw1.weight.detach().float()[:, :, 0].numpy()
        t[f"trunk.block.{i}.pw2"] = mlp.pw2.weight.detach().float()[:, :, 0].numpy()

    # 4. H512Hop128Head(c_mid=24, c_exp=48) (22 tensors — identical to v6!)
    hd_in_nw = hd.in_norm.weight.detach().float()
    up_w = hd.up_proj.weight.detach().float()[:, :, 0] * hd_in_nw[None, :]
    up_w_deint = up_w.view(hd.in_dim, 2, hd.in_dim).transpose(0, 1).contiguous().view(2 * hd.in_dim, hd.in_dim)
    t["head.up_proj"] = up_w_deint.numpy()
    t["head.up_dw"] = hd.up_dw.conv.weight.detach().float()[:, 0, :].numpy()

    hd_sub_nw = hd.sub_norm.weight.detach().float()
    t["head.gain_proj_w"] = (hd.gain_proj.weight.detach().float()[:, :, 0] * hd_sub_nw[None, :]).numpy()
    t["head.gain_proj_b"] = hd.gain_proj.bias.detach().float().numpy()
    t["head.cond_proj"] = (hd.cond_proj.weight.detach().float()[:, :, 0] * hd_sub_nw[None, :]).numpy()

    t["head.spec_in_w"] = hd.spec_in.weight.detach().float()[:, :, 0, 0].numpy()
    t["head.spec_in_b"] = hd.spec_in.bias.detach().float().numpy()
    t["head.freq_pos"] = hd.freq_pos.detach().float().numpy()
    sr = hd.static_rot_h.detach().float()
    sr_norm = torch.sqrt(sr[0].square() + sr[1].square() + 1e-8)
    t["head.static_rot_h"] = torch.stack([sr[0] / sr_norm, sr[1] / sr_norm], dim=0).numpy()

    for i, blk in enumerate(hd.blocks):
        nw = blk.norm.weight.detach().float()
        t[f"head.block.{i}.dw_w"] = (blk.dw.weight.detach().float()[:, 0, :, :] * nw[:, None, None]).numpy()
        t[f"head.block.{i}.dw_b"] = blk.dw.bias.detach().float().numpy()
        t[f"head.block.{i}.pw1"] = blk.pw1.weight.detach().float()[:, :, 0, 0].numpy()
        gamma = blk.gamma.detach().float()
        t[f"head.block.{i}.pw2"] = (blk.pw2.weight.detach().float()[:, :, 0, 0] * gamma[:, None]).numpy()

    hd_out_nw = hd.out_norm.weight.detach().float()
    t["head.phase_out_w"] = (hd.phase_out.weight.detach().float()[:, :, 0, 0] * hd_out_nw[None, :]).numpy()
    t["head.phase_out_b"] = hd.phase_out.bias.detach().float().numpy()

    # 5. Prosody stats (5 tensors, FP32)
    t["stats.base_mean"] = np.array([float(p.mu_mean.item()), float(p.rmed_mean.item())], dtype=np.float32)
    t["stats.base_std"] = np.array([float(p.mu_std.item()), float(p.rmed_std.item())], dtype=np.float32)
    t["stats.local_f0"] = np.array([float(model.local_f0_mean.item()), float(model.local_f0_std.item())], dtype=np.float32)
    t["stats.local_rms"] = np.array([float(model.local_rms_mean.item()), float(model.local_rms_std.item())], dtype=np.float32)
    t["stats.f0_rail"] = np.array([float(p.f0_rail_center.item()), float(p.f0_rail_half.item())], dtype=np.float32)

    assert len(t) == 128, f"Expected 128 folded tensors, got {len(t)}"
    p_cfg = cfg["planner_cfg"]
    portable_arch = dict(
        planner_head=str(p_cfg.get("head", "flow")),
        planner_dim=int(p_cfg.get("dim", 192)),
        planner_exp=int(p_cfg.get("expansion", 512)),
        planner_side_dim=int(p_cfg.get("side_dim", SIDE_FEAT_DIM_V7)),
        planner_flow_dim=int(p_cfg.get("flow_dim", 128)),
        adapter_dim=192,
        adapter_exp=384,
        trunk_dim=256,
        trunk_exp=320,
        input_lookahead=1,
        head_name="h512_hop128",
        quant_mode=str(cfg.get("quant_mode", "w8a8")),
    )
    meta = dict(
        schema="runevox_v7",
        schema_version=RUNEVOX_V7_SCHEMA_VERSION,
        checkpoint_sha256=ckpt_sha,
        arch=portable_arch,
    )
    save_tensors(out_dir, t, meta)
    print(f"[export-v7] exported {len(t)} folded tensors -> {out_dir}", flush=True)
    return model, ckpt_sha


@torch.inference_mode()
def generate_v7_fixtures(model: RuneVoxV7Unified, out_dir: Path) -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    model_w8 = copy.deepcopy(model).eval()
    n_w8 = apply_w8_ptq_inplace_v7(model_w8)
    assert n_w8 == 53, f"Expected 53 folded W8A8 matrices in Python reference, got {n_w8}"

    cf = read_json(SEAL / "candidate-frontend.json")
    by_id = {c["id"]: c for c in cf["cases"]}
    selected = [
        by_id["pronunciation-01"],
        by_id["detail-01"],
        by_id["detail-03"],
        by_id["pronunciation-02"],
        dict(id="edge-short-hi", text="Hi.", phone_ids=[50, 156, 25, 4]),
        dict(id="edge-unvoiced-punct", text="Ssh.", phone_ids=[131, 131, 4]),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for idx, case in enumerate(selected):
        cid = case["id"]
        phones = np.asarray(case["phone_ids"], dtype=np.int64)
        pclass = phone_classes_np(phones)
        side = extract_phone_side_features_v7(phones)
        stress = is_stress_phone(phones)
        P = len(phones)
        N_ac = max(1, int(np.sum(~stress)))

        seed = 42 + idx * 17
        # Use Rust-identical SplitMix64 sampling on even fixtures (verified via `session.begin` without override)
        # and explicit PyTorch Gaussian override on odd fixtures (verified via `session.begin_with_flow_noise`).
        use_seeded = (idx % 2 == 0)
        if use_seeded:
            base_eps, flow_y0 = splitmix64_base_and_flow_noise(seed, N_ac)
        else:
            gen_b = torch.Generator(device="cpu").manual_seed((seed ^ 0x51A7E301) & 0x7FFFFFFF)
            gen_p = torch.Generator(device="cpu").manual_seed((seed ^ 0x51A7E309) & 0x7FFFFFFF)
            base_eps = torch.randn((2,), dtype=torch.float32, generator=gen_b).numpy()
            flow_y0 = torch.randn((N_ac + 1, 4), dtype=torch.float32, generator=gen_p).numpy()

        base_temp = 0.25 if idx % 2 == 0 else 0.0
        prosody_temp = 0.85
        flow_steps = 4
        pitch_scale = 1.25 if idx == 1 else 1.0
        speed = 1.2 if idx == 2 else 1.0

        syn_full = model.synthesize_utterance(
            phones, pclass, side, stress,
            plan_seed=seed, base_temp=base_temp, prosody_temp=prosody_temp, flow_steps=flow_steps,
            speed=speed, pitch_scale=pitch_scale, base_eps=base_eps, flow_y0=flow_y0, device="cpu",
        )
        syn_stream = model.synthesize_utterance(
            phones, pclass, side, stress,
            plan_seed=seed, base_temp=base_temp, prosody_temp=prosody_temp, flow_steps=flow_steps,
            speed=speed, pitch_scale=pitch_scale, base_eps=base_eps, flow_y0=flow_y0,
            chunk_sizes=[4, 8, 16], device="cpu",
        )
        wav_full = syn_full["pcm"][0, 0].numpy().astype(np.float32)
        wav_stream = syn_stream["pcm"][0, 0].numpy().astype(np.float32)
        s_err = float(np.abs(wav_full - wav_stream).max())
        assert s_err < 1e-5, f"PyTorch v7 stream mismatch on {cid}: {s_err}"

        syn_w8 = model_w8.synthesize_utterance(
            phones, pclass, side, stress,
            plan_seed=seed, base_temp=base_temp, prosody_temp=prosody_temp, flow_steps=flow_steps,
            speed=speed, pitch_scale=pitch_scale, base_eps=base_eps, flow_y0=flow_y0, device="cpu",
        )
        wav_w8 = syn_w8["pcm"][0, 0].numpy().astype(np.float32)

        cdir = out_dir / f"{idx:02d}_{cid}"
        cdir.mkdir(parents=True, exist_ok=True)
        phones.astype(np.int32).tofile(cdir / "phones.i32")
        syn_full["durations"].astype(np.int32).tofile(cdir / "durations.i32")
        base_eps.astype(np.float32).tofile(cdir / "base_eps.f32")
        flow_y0.astype(np.float32).tofile(cdir / "flow_y0.f32")
        syn_full["v_hard_frame"].astype(np.float32).tofile(cdir / "v_hard.f32")
        syn_full["f0_st_frame"].astype(np.float32).tofile(cdir / "f0_st.f32")
        wav_full.tofile(cdir / "wav_full.f32")

        syn_w8["durations"].astype(np.int32).tofile(cdir / "w8_durations.i32")
        syn_w8["v_hard_frame"].astype(np.float32).tofile(cdir / "w8_v_hard.f32")
        syn_w8["f0_st_frame"].astype(np.float32).tofile(cdir / "w8_f0_st.f32")
        wav_w8.tofile(cdir / "w8_wav_full.f32")

        manifest.append(dict(
            id=cid,
            dir=cdir.name,
            num_phones=int(P),
            num_ac_knots=int(N_ac + 1),
            num_frames=int(syn_full["durations"].sum()),
            num_samples=int(len(wav_full)),
            seed=int(seed),
            use_seeded=int(use_seeded),
            base_temp=base_temp,
            prosody_temp=prosody_temp,
            flow_steps=flow_steps,
            speed=speed,
            pitch_scale=pitch_scale,
            stream_max_err=s_err,
        ))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[export-v7] generated {len(manifest)} FP32 + W8A8 golden parity fixtures -> {out_dir}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--skip-fixtures", action="store_true")
    args = p.parse_args()
    model, _ = export_runevox_v7(args.ckpt, args.out_dir / "staging")
    if not args.skip_fixtures:
        generate_v7_fixtures(model, args.out_dir / "fixtures")


if __name__ == "__main__":
    main()
