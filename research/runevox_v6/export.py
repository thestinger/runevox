"""Export RuneVox v6 unified EMA checkpoint (`H512Hop128Head(24/48)`, `L=1`) with verified algebraic folding
and deterministic CPU-FP32 golden parity fixtures for `runevox-pack-v6` & `runevox-verify-v6`.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

if __package__ != "research.runevox_v6":
    raise RuntimeError("Invoke via: ./research/runevox_v6/run.sh export ...")

import numpy as np
import torch

from research.export_v3v4.export import save_tensors
from research.stage2_v3.features import (
    extract_phone_side_features,
    is_separator_phone,
    is_stress_phone,
)
from research.stage2_v3.model import PITCH_RANK
from research.vocos_v4.data import SEAL, read_json

from .model import RuneVoxV6Unified

RUNEVOX_V6_SCHEMA_VERSION = 0x5256_0601


def load_v6_checkpoint_verified(ckpt_path: Path) -> tuple[RuneVoxV6Unified, dict, str]:
    raw = ckpt_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    st = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    cfg = st["cfg"]
    if cfg.get("head") != "h512_hop128" or int(cfg.get("input_lookahead", 0)) != 1:
        raise ValueError(f"Expected production RuneVox v6 arch (h512_hop128, L=1), got {cfg}")
    model = RuneVoxV6Unified(
        head_name="h512_hop128",
        planner_dropout=0.0,
        acoustic_dropout=0.0,
        input_lookahead=1,
    ).eval()
    sd = {k.replace(".inner.", "."): v for k, v in st["ema"].items()}
    model.load_state_dict(sd, strict=True)
    return model, cfg, sha


@torch.inference_mode()
def export_runevox_v6(ckpt_path: Path, out_dir: Path) -> tuple[RuneVoxV6Unified, str]:
    model, cfg, ckpt_sha = load_v6_checkpoint_verified(ckpt_path)

    p = model.planner
    ad = model.adapter
    tr = model.trunk
    hd = model.head

    t: dict[str, np.ndarray] = {}

    # 1. PhonePlannerV5 (26 tensors — identical to Stage 2 v5)
    t["planner.emb"] = p.emb.weight.detach().float().numpy()
    t["planner.side_proj"] = p.side_proj.weight.detach().float().numpy()
    for i, blk in enumerate(p.conv_blocks):
        nw = blk.norm.weight.detach().float()
        t[f"planner.conv.{i}.dw"] = (blk.dwconv.weight.detach().float()[:, 0, :] * nw[:, None]).numpy()
        t[f"planner.conv.{i}.pw1"] = blk.pw1.weight.detach().float()[:, :, 0].numpy()
        t[f"planner.conv.{i}.pw2"] = blk.pw2.weight.detach().float()[:, :, 0].numpy()
    for i, blk in enumerate(p.attn_blocks):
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
    t["planner.phrase_fc1"] = p.phrase_budget_head.fc1.weight.detach().float().numpy()
    t["planner.phrase_fc2"] = p.phrase_budget_head.fc2.weight.detach().float().numpy()
    t["planner.pros_fc1"] = p.pros_fc1.weight.detach().float().numpy()
    t["planner.style_proj"] = p.style_proj.weight.detach().float().numpy()
    t["planner.local_proj"] = p.local_proj.weight.detach().float()[:15, :].numpy()

    # 2. AcousticPhoneAdapterV5 (11 tensors — identical to Stage 2 v5)
    ad_w = ad.in_proj.weight.detach().float()
    t["adapter.h_proj"] = ad_w[:, 0:128].numpy()
    t["adapter.emb_proj"] = (ad.ac_emb.weight.detach().float() @ ad_w[:, 128:192].T).numpy()
    t["adapter.side_proj"] = ad_w[:, 192:202].numpy()
    t["adapter.pw1"] = ad.pw1.weight.detach().float()[:, :, 0].numpy()
    t["adapter.pw2"] = ad.pw2.weight.detach().float()[:, :, 0].numpy()
    for i, ps in enumerate(ad.passes):
        nw = ps.norm.weight.detach().float()
        t[f"adapter.pass.{i}.dw"] = (ps.dwconv.weight.detach().float()[:, 0, :] * nw[:, None]).numpy()
        t[f"adapter.pass.{i}.gate"] = ps.res_gate.detach().float().numpy()

    # 3. UnifiedCausalTrunkV6 (26 tensors — zero comb table, zero aux_mel, zero freq_post!)
    tr_in = tr.in_proj.weight.detach().float()[:, :, 0]
    ad_out_nw = ad.out_norm.weight.detach().float()
    t["trunk.in_proj_phone"] = (tr_in[:, 0:192] * ad_out_nw[None, :]).numpy()
    t["trunk.in_proj_frame"] = tr_in[:, 192:200].numpy()
    for i, (step, mlp) in enumerate(zip(tr.steps, tr.mlps, strict=True)):
        nw = step.norm.weight.detach().float()
        t[f"trunk.block.{i}.dw"] = (step.dwconv.conv.weight.detach().float()[:, 0, :] * nw[:, None]).numpy()
        t[f"trunk.block.{i}.pw1"] = mlp.pw1.weight.detach().float()[:, :, 0].numpy()
        t[f"trunk.block.{i}.pw2"] = mlp.pw2.weight.detach().float()[:, :, 0].numpy()

    # 4. H512Hop128Head(c_mid=24, c_exp=48) (22 tensors — all RMSNorms & residual gammas algebraically folded!)
    # Fold `in_norm.weight` into `up_proj` and de-interleave rows `[256, 2, 256] -> [2, 256, 256] -> [512, 256]`
    # so `up_proj(zn[t])` directly produces contiguous subframe-major `[2*T, 256]` in Rust with zero shuffle!
    hd_in_nw = hd.in_norm.weight.detach().float()
    up_w = hd.up_proj.weight.detach().float()[:, :, 0] * hd_in_nw[None, :]  # [512, 256]
    up_w_deint = up_w.view(hd.in_dim, 2, hd.in_dim).transpose(0, 1).contiguous().view(2 * hd.in_dim, hd.in_dim)
    t["head.up_proj"] = up_w_deint.numpy()
    t["head.up_dw"] = hd.up_dw.conv.weight.detach().float()[:, 0, :].numpy()  # [256, 3]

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
        # Fold `norm.weight` into `dw.weight`, and fold `gamma` into `pw2.weight`!
        t[f"head.block.{i}.dw_w"] = (blk.dw.weight.detach().float()[:, 0, :, :] * nw[:, None, None]).numpy()
        t[f"head.block.{i}.dw_b"] = blk.dw.bias.detach().float().numpy()
        t[f"head.block.{i}.pw1"] = blk.pw1.weight.detach().float()[:, :, 0, 0].numpy()
        gamma = blk.gamma.detach().float()
        t[f"head.block.{i}.pw2"] = (blk.pw2.weight.detach().float()[:, :, 0, 0] * gamma[:, None]).numpy()

    hd_out_nw = hd.out_norm.weight.detach().float()
    t["head.phase_out_w"] = (hd.phase_out.weight.detach().float()[:, :, 0, 0] * hd_out_nw[None, :]).numpy()
    t["head.phase_out_b"] = hd.phase_out.bias.detach().float().numpy()

    # 5. Prosody stats (4 tensors)
    t["stats.phrase_mean"] = model.phrase_mean.detach().float().numpy()
    t["stats.phrase_std"] = model.phrase_std.detach().float().numpy()
    t["stats.local_f0_mean"] = model.local_f0_mean.detach().float().reshape(1).numpy()
    t["stats.local_f0_std"] = model.local_f0_std.detach().float().reshape(1).numpy()

    assert len(t) == 89, f"Expected 89 folded tensors, got {len(t)}"
    meta = dict(schema="runevox_v6", schema_version=RUNEVOX_V6_SCHEMA_VERSION, checkpoint_sha256=ckpt_sha, cfg=cfg)
    save_tensors(out_dir, t, meta)
    print(f"[export-v6] exported {len(t)} folded tensors -> {out_dir}", flush=True)
    return model, ckpt_sha


@torch.inference_mode()
def generate_v6_fixtures(model: RuneVoxV6Unified, out_dir: Path) -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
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
        side = extract_phone_side_features(phones)
        stress = is_stress_phone(phones)
        P = len(phones)

        seed = 42 + idx * 17
        gen_sty = torch.Generator(device="cpu").manual_seed((seed ^ 0x51A7E301) & 0x7FFFFFFF)
        gen_z = torch.Generator(device="cpu").manual_seed((seed ^ 0x51A7E309) & 0x7FFFFFFF)
        style_eps = torch.randn((1, 3), dtype=torch.float32, generator=gen_sty)
        pitch_z = torch.randn((1, PITCH_RANK), dtype=torch.float32, generator=gen_z)
        phrase_temp, plan_temp = 0.35, 0.35

        # Test unity pitch, 1.25x formant-preserving pitch shift, and 1.2x native speed!
        pitch_scale = 1.25 if idx == 1 else 1.0
        speed = 1.2 if idx == 2 else 1.0

        syn_full = model.synthesize_utterance(
            phones, side, stress, plan_seed=seed, phrase_temp=phrase_temp, plan_temp=plan_temp,
            speed=speed, pitch_scale=pitch_scale, device="cpu",
        )
        syn_stream = model.synthesize_utterance(
            phones, side, stress, plan_seed=seed, phrase_temp=phrase_temp, plan_temp=plan_temp,
            speed=speed, pitch_scale=pitch_scale, chunk_sizes=[4, 8, 16], device="cpu",
        )
        wav_full = syn_full["pcm"][0, 0].numpy().astype(np.float32)
        wav_stream = syn_stream["pcm"][0, 0].numpy().astype(np.float32)
        s_err = float(np.abs(wav_full - wav_stream).max())
        assert s_err < 1e-5, f"PyTorch v6 stream mismatch on {cid}: {s_err}"

        cdir = out_dir / f"{idx:02d}_{cid}"
        cdir.mkdir(parents=True, exist_ok=True)
        phones.astype(np.int32).tofile(cdir / "phones.i32")
        syn_full["durations"].astype(np.int32).tofile(cdir / "durations.i32")
        style_eps.numpy().astype(np.float32).tofile(cdir / "style_eps.f32")
        pitch_z.numpy().astype(np.float32).tofile(cdir / "pitch_z.f32")
        syn_full["v_hard_frame"].astype(np.float32).tofile(cdir / "v_hard.f32")
        syn_full["f0_st_frame"].astype(np.float32).tofile(cdir / "f0_st.f32")
        wav_full.tofile(cdir / "wav_full.f32")

        manifest.append(dict(
            id=cid,
            dir=cdir.name,
            num_phones=int(P),
            num_frames=int(syn_full["durations"].sum()),
            num_samples=int(len(wav_full)),
            seed=int(seed),
            phrase_temp=phrase_temp,
            plan_temp=plan_temp,
            speed=speed,
            pitch_scale=pitch_scale,
            stream_max_err=s_err,
        ))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[export-v6] generated {len(manifest)} golden parity fixtures -> {out_dir}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--skip-fixtures", action="store_true")
    args = p.parse_args()
    model, _ = export_runevox_v6(args.ckpt, args.out_dir / "staging")
    if not args.skip_fixtures:
        generate_v6_fixtures(model, args.out_dir / "fixtures")


if __name__ == "__main__":
    main()
