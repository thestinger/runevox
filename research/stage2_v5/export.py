"""Export Stage 2 v5 EMA checkpoint with verified algebraic folding and CPU-FP32 golden parity fixtures.

Outputs raw FP32 staging tensors + manifest TSV for `runevox-pack-v3v4 --s2-v5-w8`, plus deterministic
CPU-FP32 golden parity fixtures compatible with `runevox-verify-v3v4 --w8-weights`.
"""
import argparse
import json
import math
from pathlib import Path

if __package__ != "research.stage2_v5":
    raise RuntimeError("Invoke via: research/stage2_v5/run.sh export ...")

import numpy as np
import torch

from research.export_v3v4.export import V4_RUN_DEFAULT, export_vocoder_v4, save_tensors
from research.stage2_v3.features import (
    LOG_MEL_FLOOR,
    extract_phone_side_features,
    is_separator_phone,
    is_stress_phone,
)
from research.stage2_v3.model import PITCH_RANK
from research.stage2_v3.train import load_frozen_v4
from research.vocos_v4.data import SEAL, read_json
from research.vocos_v4.features import MEL_MEAN_12483, MEL_STD_12483

from .eval_v5 import load_v5_model
from .model import Stage2V5Model


@torch.inference_mode()
def export_stage2_v5(ckpt_path: Path, out_dir: Path) -> tuple[Stage2V5Model, str]:
    model, cfg, ckpt_sha = load_v5_model(ckpt_path, torch.device("cpu"), w8_ptq=False)
    if cfg["planner_arch"] != "untied" or int(cfg["adapter_k"]) != 3 or cfg["acoustic_arch"] != "untied_slim":
        raise ValueError(f"Expected Stage 2 v5 production arch (untied / adK=3 / untied_slim), got {cfg}")
    max_exp = float(cfg.get("max_expansion", 4.0))
    if not (math.isfinite(max_exp) and abs(max_exp - 4.0) <= 1e-6):
        raise ValueError(
            f"Stage 2 v5 Rust runtime fixes max_expansion=4.0; refusing non-canonical checkpoint max_expansion={max_exp}"
        )

    p = model.planner
    ad = model.adapter
    ac = model.acoustic

    t: dict[str, np.ndarray] = {}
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

    # Looped adK=3 Adapter (dilations 1,2,4)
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

    # Acoustic (untied_slim exp=320, compact comb_std + comb_proj)
    ac_in = ac.in_proj.weight.detach().float()[:, :, 0]
    ad_out_nw = ad.out_norm.weight.detach().float()
    t["acoustic.in_proj_phone"] = (ac_in[:, 0:192] * ad_out_nw[None, :]).numpy()
    t["acoustic.in_proj_frame"] = ac_in[:, 192:200].numpy()
    t["acoustic.comb_std"] = ac.comb_emb.comb_std.detach().float().numpy()
    t["acoustic.comb_proj"] = ac.comb_emb.proj.weight.detach().float().numpy()

    for i, (step, mlp) in enumerate(zip(ac.steps, ac.mlps, strict=True)):
        nw = step.norm.weight.detach().float()
        t[f"acoustic.block.{i}.dw"] = (step.dwconv.conv.weight.detach().float()[:, 0, :] * nw[:, None]).numpy()
        t[f"acoustic.block.{i}.pw1"] = mlp.pw1.weight.detach().float()[:, :, 0].numpy()
        t[f"acoustic.block.{i}.pw2"] = mlp.pw2.weight.detach().float()[:, :, 0].numpy()

    ac_out_nw = ac.out_norm.weight.detach().float()
    t["acoustic.env_proj"] = (ac.env_proj.weight.detach().float()[:, :, 0] * ac_out_nw[None, :]).numpy()
    t["acoustic.gain_proj_w"] = (ac.gain_proj.weight.detach().float()[:, :, 0] * ac_out_nw[None, :]).numpy()
    t["acoustic.gain_proj_b"] = ac.gain_proj.bias.detach().float().numpy()

    fp = ac.freq_post
    t["acoustic.fp.in_proj"] = fp.in_proj.weight.detach().float()[:, :, 0, 0].numpy()
    for i, blk in enumerate(fp.blocks):
        nw = blk.norm.weight.detach().float()
        t[f"acoustic.fp.block.{i}.dw"] = (blk.dwconv.weight.detach().float()[:, 0, :, :] * nw[:, None, None]).numpy()
        t[f"acoustic.fp.block.{i}.pw1"] = blk.pw1.weight.detach().float()[:, :, 0, 0].numpy()
        t[f"acoustic.fp.block.{i}.pw2"] = blk.pw2.weight.detach().float()[:, :, 0, 0].numpy()
    fp_out_nw = fp.out_norm.weight.detach().float()
    t["acoustic.fp.out_proj"] = (fp.out_proj.weight.detach().float()[0, :, 0, 0] * fp_out_nw).numpy()

    mel_mean = np.asarray(MEL_MEAN_12483, dtype=np.float32)
    mel_std = np.asarray(MEL_STD_12483, dtype=np.float32)
    mel_floor_std = ((float(LOG_MEL_FLOOR) - mel_mean) / mel_std).astype(np.float32)
    t["stats.phrase_mean"] = model.phrase_mean.detach().float().numpy()
    t["stats.phrase_std"] = model.phrase_std.detach().float().numpy()
    t["stats.local_f0_mean"] = model.local_f0_mean.detach().float().reshape(1).numpy()
    t["stats.local_f0_std"] = model.local_f0_std.detach().float().reshape(1).numpy()
    t["stats.mel_mean"] = mel_mean
    t["stats.mel_std"] = mel_std
    t["stats.mel_floor_std"] = mel_floor_std

    meta = dict(schema="stage2_v5", schema_version=0x52560501, checkpoint_sha256=ckpt_sha, cfg=cfg)
    save_tensors(out_dir, t, meta)
    return model, ckpt_sha


@torch.inference_mode()
def generate_v5_fixtures(s2_model: Stage2V5Model, vocoder: torch.nn.Module, out_dir: Path) -> None:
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
        sep = is_separator_phone(phones)
        P = len(phones)

        seed = 42 + idx * 17
        gen_sty = torch.Generator(device="cpu").manual_seed((seed ^ 0x51A7E301) & 0x7FFFFFFF)
        gen_z = torch.Generator(device="cpu").manual_seed((seed ^ 0x51A7E309) & 0x7FFFFFFF)
        style_eps = torch.randn((1, 3), dtype=torch.float32, generator=gen_sty)
        pitch_z = torch.randn((1, PITCH_RANK), dtype=torch.float32, generator=gen_z)
        phrase_temp, plan_temp = 0.35, 0.35

        p_t = torch.from_numpy(phones)[None]
        p_mask = torch.ones((1, P), dtype=torch.bool)
        p_len = torch.tensor([P], dtype=torch.long)
        s_t = torch.from_numpy(side)[None]
        st_t = torch.from_numpy(stress)[None]
        sp_t = torch.from_numpy(sep)[None]

        ctx = s2_model.planner.encode_context(p_t, s_t, p_mask, p_len, st_t, sp_t)
        h_ac = s2_model.adapter(ctx["h_phone"], p_t, s_t, p_mask)
        phone_proj = h_ac @ s2_model.acoustic.in_proj.weight[:, 0:192, 0].T

        syn = s2_model.synthesize_utterance(
            phones, side, stress, plan_seed=seed, phrase_temp=phrase_temp, plan_temp=plan_temp, device="cpu"
        )
        wav_full = vocoder(syn["mel_raw_v4"], use_bf16=False)[0, 0].numpy().astype(np.float32)

        st_v4 = vocoder.init_stream(device="cpu")
        mel_full = syn["mel_raw_v4"]
        T = mel_full.shape[-1]
        chunk_emit_lens, stream_parts = [], []
        cursor, c_idx = 0, 0
        while cursor < T:
            cs = 4 if c_idx == 0 else 16
            c_idx += 1
            end = min(T, cursor + cs)
            out_c = vocoder.stream_chunk(mel_full[:, :, cursor:end], st_v4).numpy().astype(np.float32)
            chunk_emit_lens.append(int(len(out_c)))
            stream_parts.append(out_c)
            cursor = end
        tail = vocoder.stream_flush(st_v4).numpy().astype(np.float32)
        chunk_emit_lens.append(int(len(tail)))
        stream_parts.append(tail)
        s_err = float(np.abs(wav_full - np.concatenate(stream_parts)).max())
        assert s_err < 1e-5, f"PyTorch v4 stream mismatch on {cid}: {s_err}"

        cdir = out_dir / f"{idx:02d}_{cid}"
        cdir.mkdir(parents=True, exist_ok=True)
        np.asarray(phones, dtype="<i4").tofile(cdir / "phones.i32")
        np.asarray(side, dtype="<f4").tofile(cdir / "side_feats.f32")
        style_eps[0].numpy().astype("<f4").tofile(cdir / "style_eps.f32")
        pitch_z[0].numpy().astype("<f4").tofile(cdir / "pitch_z.f32")
        ctx["h_phone"][0].numpy().astype("<f4").tofile(cdir / "h_phone.f32")
        ctx["exp_dur"][0].numpy().astype("<f4").tofile(cdir / "exp_dur.f32")
        phone_proj[0].numpy().astype("<f4").tofile(cdir / "phone_proj.f32")
        np.asarray(syn["durations"], dtype="<i4").tofile(cdir / "durations.i32")
        np.asarray(syn["v_hard_frame"], dtype="<f4").tofile(cdir / "v_hard.f32")
        np.asarray(syn["f0_st_frame"], dtype="<f4").tofile(cdir / "f0_st.f32")
        np.asarray(syn["f0_std_frame"], dtype="<f4").tofile(cdir / "f0_std.f32")
        syn["y_base"][0].numpy().astype("<f4").tofile(cdir / "y_base.f32")
        syn["y_std"][0].numpy().astype("<f4").tofile(cdir / "y_std.f32")
        syn["mel_raw_v4"][0].numpy().astype("<f4").tofile(cdir / "mel_raw.f32")
        wav_full.astype("<f4").tofile(cdir / "wav_full.f32")

        manifest.append(
            dict(
                index=idx, id=cid, dir=cdir.name, text=case["text"],
                num_phones=int(P), num_frames=int(T), num_samples=int(len(wav_full)),
                phrase_temp=phrase_temp, plan_temp=plan_temp,
                chunk_4_16_emit_lens=chunk_emit_lens, torch_stream_max_err=s_err,
            )
        )
        print(f"Fixture {idx:02d} {cid:20s}: P={P:3d} T={T:3d} smp={len(wav_full):5d} stream_err={s_err:.2e}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    tsv_lines = [
        f"{m['index']}\t{m['id']}\t{m['dir']}\t{m['num_phones']}\t{m['num_frames']}\t{m['num_samples']}\t{m['phrase_temp']}\t{m['plan_temp']}\t{','.join(str(x) for x in m['chunk_4_16_emit_lens'])}"
        for m in manifest
    ]
    (out_dir / "manifest.tsv").write_text("\n".join(tsv_lines) + "\n")


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--export-vocoder", action="store_true", help="Also stage frozen Vocos v4 weights into out-dir/staging_vocoder_v4")
    args = ap.parse_args()

    s2_model, s2_sha = export_stage2_v5(args.ckpt, args.out_dir / "staging_stage2_v5")
    if args.export_vocoder:
        vocoder, _, v4_sha = export_vocoder_v4(V4_RUN_DEFAULT, args.out_dir / "staging_vocoder_v4")
        print(f"Vocos v4 staged: sha={v4_sha[:12]} -> {args.out_dir / 'staging_vocoder_v4'}")
    else:
        vocoder, _ = load_frozen_v4(torch.device("cpu"))
    generate_v5_fixtures(s2_model, vocoder, args.out_dir / "fixtures")
    print(f"Stage 2 v5 export complete: sha={s2_sha[:12]} -> {args.out_dir}")


if __name__ == "__main__":
    main()
