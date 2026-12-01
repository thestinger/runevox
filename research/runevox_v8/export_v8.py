"""Export RuneVox v8 native 44.1 kHz multi-speaker `base.runevox` (`0x5256_0801`) + plug-in `.rvvoice`
(`0x5256_5601`) staging blobs + deterministic CPU-FP32 & W8A8 golden parity fixtures.

Design guarantees:
- Frozen `base.runevox` (`124` folded tensors, `~4.87 MB` W8A8+FP16):
  - `PhonePlannerV8` (`62` folded tensors, identical layout to v7)
  - `AcousticPhoneAdapterV8` (`12` folded tensors: same 11 as v7 + `adapter.out_norm [192]`)
  - `UnifiedCausalTrunkV8` (`26` folded tensors: `in_proj_phone [256, 192]`, `in_proj_frame [256, 8]`,
    and `8x` `{dw [256, 5], pw1 [448, 256], pw2 [256, 448]}`)
  - `H1024Full513SlimConditioned` (`24` folded tensors: `up_proj [512, 256]`, `up_dw [256, 3]`,
    `gain_proj_w [1026, 256]`, `gain_proj_b [1026]`, `cond_proj [264, 256]`, `spec_in_w [16, 16]`,
    `spec_in_b [16]`, `freq_pos [16, 513]`, `static_rot_h [2, 257]`,
    `3x` `{dw_w [16, 3, 7], dw_b [16], pw1 [24, 16], pw2 [16, 24]}`, `phase_out_w [4, 16]`, `phase_out_b [4]`)
- Plug-in `.rvvoice` (`16` tensors, `~27 KB` FP16/FP32, `0` extra hot-path MACs!):
  - `voice.calib [8]` FP32: `[mu_mean, mu_std, rmed_mean, rmed_std, f0_p005, f0_p995, post_gain, 0.0]`
  - `voice.dur_bias [192]`, `voice.phrase_bias [96]`, `voice.v_bias [192]`, `voice.flow_g_bias [128]`
  - `voice.ad_in_bias [192]`, `voice.ad_out_scale [192]`, `voice.ad_out_bias [192]`
  - `voice.tr_in_bias [256]`, `voice.tr_pw1_scale [8, 448]`, `voice.tr_pw1_bias [8, 448]`,
    `voice.tr_pw2_scale [8, 256]`, `voice.tr_pw2_bias [8, 256]`
  - `voice.hd_sub_bias [256]`, `voice.hd_eq_h [513]`, `voice.hd_eq_n [513]`
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np
import torch

from research.export_v3v4.export import save_tensors
from research.runevox_v7.export import splitmix64_base_and_flow_noise
from research.runevox_v7.features import (
    PHONE_CLASS_LUT,
    SIDE_FEAT_DIM_V7,
    extract_phone_side_features_v7,
    phone_classes_np,
)
from research.stage2_v3.features import is_stress_phone

from .eval_tts_v8 import load_vc_from_rvvoice, phonemize_text_rust, synthesize_e2e_v8
from .model_v8 import RuneVoxV8Base, VoiceControls
from .qat_v8 import apply_w8_ptq_folded_v8_inplace, strip_qat_wrappers_sd

RUNEVOX_V8_SCHEMA_VERSION = 0x5256_0801
RVVOICE_V1_SCHEMA_VERSION = 0x5256_5601
_SAFE_VOICE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _voice_name_from_rv_path(rv_path: Path) -> str:
    return rv_path.stem.removesuffix(".rvvoice")


def _validate_safe_voice_name(name: str) -> None:
    if not name or len(name) > 128 or name in (".", "..") or not _SAFE_VOICE_RE.fullmatch(name):
        raise ValueError(f"Unsafe or verifier-incompatible voice name: {name!r}")


def _selected_core_speakers(ck: dict, model: RuneVoxV8Base | None = None) -> list[str]:
    trained_ac = set(ck["trained_ac_speakers"]) if ck.get("trained_ac_speakers") is not None else None
    out: list[str] = []
    for spk in sorted(k for k in ck["spk_to_id"] if k.startswith("hifi_")):
        sid_i = int(ck["spk_to_id"][spk])
        if trained_ac is not None:
            if spk not in trained_ac:
                continue
        elif model is not None and float(model.spk_ac_emb.weight[sid_i].norm().item()) < 0.5:
            continue
        elif model is None:
            ema_w = ck["ema"]["spk_ac_emb.weight"]
            if float(ema_w[sid_i].float().norm().item()) < 0.5:
                continue
        out.append(spk)
    return out


@torch.no_grad()
def export_base_v8(ckpt_path: Path, out_dir: Path) -> tuple[RuneVoxV8Base, dict, str]:
    raw = ckpt_path.read_bytes()
    ckpt_sha = hashlib.sha256(raw).hexdigest()
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    model = RuneVoxV8Base(num_train_speakers=len(ck["spk_to_id"]), planner_dropout=0.0, acoustic_dropout=0.0).eval()
    model.load_state_dict(strip_qat_wrappers_sd(ck["ema"]), strict=True)

    p = model.planner
    fl = p.prosody_head
    ad = model.adapter
    tr = model.trunk
    hd = model.head

    t: dict[str, np.ndarray] = {}

    # 1. PhonePlannerV8 (62 tensors — identical layout to v7!)
    pcls_idx = torch.from_numpy(PHONE_CLASS_LUT.astype(np.int64))
    t["planner.emb"] = (p.emb.weight.detach().float() + p.pclass_emb.weight.detach().float()[pcls_idx]).numpy()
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

    # 2. AcousticPhoneAdapterV8 (12 tensors — adapter.out_norm explicit for per-voice ad_out_scale!)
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
    t["adapter.out_norm"] = ad.out_norm.weight.detach().float().numpy()

    # 3. UnifiedCausalTrunkV8 (26 tensors — exp=448, adapter.out_norm NOT folded into trunk.in_proj_phone!)
    tr_in = tr.in_proj.weight.detach().float()[:, :, 0]
    t["trunk.in_proj_phone"] = tr_in[:, 0:192].numpy()
    t["trunk.in_proj_frame"] = tr_in[:, 192:200].numpy()
    for i, blk in enumerate(tr.blocks):
        nw = blk.norm.weight.detach().float()
        t[f"trunk.block.{i}.dw"] = (blk.dwconv.conv.weight.detach().float()[:, 0, :] * nw[:, None]).numpy()
        t[f"trunk.block.{i}.pw1"] = blk.pw1.weight.detach().float()[:, :, 0].numpy()
        t[f"trunk.block.{i}.pw2"] = blk.pw2.weight.detach().float()[:, :, 0].numpy()

    # 4. H1024Full513SlimConditioned (24 tensors)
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

    assert len(t) == 124, f"Expected 124 folded base tensors, got {len(t)}"
    meta = dict(
        schema="runevox_v8",
        schema_version=RUNEVOX_V8_SCHEMA_VERSION,
        sample_rate=44_100,
        checkpoint_sha256=ckpt_sha,
    )
    save_tensors(out_dir, t, meta)
    print(f"[export-v8] exported {len(t)} folded base tensors -> {out_dir}", flush=True)
    return model, ck, ckpt_sha


@torch.inference_mode()
def export_voice_staging(vc: VoiceControls, calib: dict, voice_name: str, out_dir: Path, base_sha: str) -> None:
    mu_mean = float(calib["mu_mean"])
    t: dict[str, np.ndarray] = {
        "voice.calib": np.array(
            [
                mu_mean,
                float(calib["mu_std"]),
                float(calib["rmed_mean"]),
                float(calib["rmed_std"]),
                float(calib.get("f0_p005_st", mu_mean - 10.0)),
                float(calib.get("f0_p995_st", mu_mean + 10.0)),
                1.0,
                0.0,
            ],
            dtype=np.float32,
        ),
        "voice.dur_bias": vc.dur_bias[0].detach().float().cpu().numpy(),
        "voice.phrase_bias": vc.phrase_bias[0].detach().float().cpu().numpy(),
        "voice.v_bias": vc.v_bias[0].detach().float().cpu().numpy(),
        "voice.flow_g_bias": vc.flow_g_bias[0].detach().float().cpu().numpy(),
        "voice.ad_in_bias": vc.ad_in_bias[0].detach().float().cpu().numpy(),
        "voice.ad_out_scale": vc.ad_out_scale[0].detach().float().cpu().numpy(),
        "voice.ad_out_bias": vc.ad_out_bias[0].detach().float().cpu().numpy(),
        "voice.tr_in_bias": vc.tr_in_bias[0].detach().float().cpu().numpy(),
        "voice.tr_pw1_scale": vc.tr_pw1_scale[0].detach().float().cpu().numpy(),
        "voice.tr_pw1_bias": vc.tr_pw1_bias[0].detach().float().cpu().numpy(),
        "voice.tr_pw2_scale": vc.tr_pw2_scale[0].detach().float().cpu().numpy(),
        "voice.tr_pw2_bias": vc.tr_pw2_bias[0].detach().float().cpu().numpy(),
        "voice.hd_sub_bias": vc.hd_sub_bias[0].detach().float().cpu().numpy(),
        "voice.hd_eq_h": vc.hd_eq_h_513[0].detach().float().cpu().numpy(),
        "voice.hd_eq_n": vc.hd_eq_n_513[0].detach().float().cpu().numpy(),
    }
    assert len(t) == 16
    save_tensors(
        out_dir,
        t,
        dict(schema="rvvoice_v1", schema_version=RVVOICE_V1_SCHEMA_VERSION, voice_name=voice_name, base_sha256=base_sha),
    )


@torch.inference_mode()
def generate_v8_fixtures(
    model: RuneVoxV8Base,
    ck: dict,
    base_sha: str,
    unseen_fixture: tuple[str, VoiceControls, dict] | None,
    out_dir: Path,
    exported_core_speakers: list[str] | None = None,
) -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    model = model.to(dev).eval()
    model_w8 = copy.deepcopy(model).eval()
    n_w8 = apply_w8_ptq_folded_v8_inplace(model_w8)
    assert n_w8 == 53, f"Expected 53 folded W8A8 matrices, got {n_w8}"

    avail_core = exported_core_speakers if exported_core_speakers is not None else sorted(k for k in ck["spk_to_id"] if k.startswith("hifi_"))
    assert avail_core, "No core speakers exported for golden fixture generation"
    avail_set = set(avail_core)

    def _pick_core(preferred: str, fallback_idx: int) -> str:
        return preferred if preferred in avail_set else avail_core[fallback_idx % len(avail_core)]

    bass_src = _pick_core("hifi_6097", 0)
    short_spk = _pick_core("hifi_8051", 2)
    short_id = f"seen_{short_spk.removeprefix('hifi_')}_short"
    cases = [
        ("seen_6097_greeting", _pick_core("hifi_6097", 0), None, None, "Good morning! This is RuneVox at forty four point one kilohertz.", 42),
        ("seen_92_question", _pick_core("hifi_92", 1), None, None, "Wait, did you hear how crisp those consonants sound?", 59),
        (short_id, short_spk, None, None, "Hello.", 76),
        (
            "low_bass_55hz",
            bass_src,
            None,
            dict(mu_mean=0.5, mu_std=1.2, rmed_mean=-2.8, rmed_std=0.6, f0_p005_st=-1.6, f0_p995_st=4.0),
            "Deep bass resonance below sixty-five hertz.",
            85,
        ),
    ]
    if unseen_fixture is not None:
        unseen_tag, _, _ = unseen_fixture
        _validate_safe_voice_name(unseen_tag)
        cases.append((f"unseen_{unseen_tag}_plug", None, unseen_fixture, None, "Plug-in voice packs add twenty-six kilobytes with zero extra compute.", 93))

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for idx, (cid, spk_name, unseen_item, calib_override, text, seed) in enumerate(cases):
        if spk_name is not None:
            sid = torch.tensor([ck["spk_to_id"][spk_name]], dtype=torch.long)
            vc, _, _ = model.speaker_controls(sid, noise_std=0.0)
            calib = dict(ck["speaker_stats"][spk_name]) if calib_override is None else dict(calib_override)
            voice_tag = "bass_55hz" if calib_override is not None else spk_name
        else:
            voice_tag, vc, calib = unseen_item

        phones = phonemize_text_rust(text)
        stress = is_stress_phone(phones)
        n_ac = max(1, int(np.sum(~stress)))
        base_eps, flow_y0 = splitmix64_base_and_flow_noise(seed, n_ac)

        # Run deterministic CPU-FP32 & W8A8 synthesis with exact SplitMix64 flow_y0!
        # Temporarily patch sample_flow y0 by passing flow_y0 directly via helper
        wav_fp32, durs_fp32, s_err = _synth_with_exact_y0(model, vc, calib, phones, seed, flow_y0, verify_stream=True)
        assert s_err < 1e-5, f"CPU-FP32 stream error {s_err} on {cid}"
        wav_w8, durs_w8, _ = _synth_with_exact_y0(model_w8, vc, calib, phones, seed, flow_y0, verify_stream=False)

        cdir = out_dir / f"{idx:02d}_{cid}"
        cdir.mkdir(parents=True, exist_ok=True)
        phones.astype(np.int32).tofile(cdir / "phones.i32")
        durs_fp32.astype(np.int32).tofile(cdir / "durations.i32")
        flow_y0.astype(np.float32).tofile(cdir / "flow_y0.f32")
        wav_fp32.astype(np.float32).tofile(cdir / "wav_full.f32")
        durs_w8.astype(np.int32).tofile(cdir / "w8_durations.i32")
        wav_w8.astype(np.float32).tofile(cdir / "w8_wav_full.f32")

        manifest.append(dict(
            id=cid,
            dir=cdir.name,
            voice=voice_tag,
            num_phones=int(len(phones)),
            num_ac_knots=int(n_ac + 1),
            num_frames=int(durs_fp32.sum()),
            num_samples=int(len(wav_fp32)),
            seed=int(seed),
            stream_max_err=s_err,
        ))
        print(f"  [fixture] {cid} ({voice_tag}): frames={int(durs_fp32.sum())} samples={len(wav_fp32)} stream_err={s_err:.2e}", flush=True)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[export-v8] generated {len(manifest)} FP32 + W8A8 golden fixtures -> {out_dir}", flush=True)


@torch.inference_mode()
def _synth_with_exact_y0(model: RuneVoxV8Base, vc: VoiceControls, calib: dict, phones: np.ndarray, seed: int, flow_y0: np.ndarray, verify_stream: bool):
    from research.runevox_v7.data import F0_KNOT_SCALE_ST, RMS_KNOT_SCALE
    from research.runevox_v7.features import (
        apply_voicing_morphology_np,
        build_acoustic_knot_spans,
        render_shared_knots_np,
    )
    from research.stage2_v3.features import (
        allocate_group_bounded_durations,
        build_frame_expansion_indices,
        interpolate_voicing_logits_to_frames,
        is_separator_phone,
    )

    dev = torch.device("cpu")
    pclass = phone_classes_np(phones)
    side22 = extract_phone_side_features_v7(phones)
    stress = is_stress_phone(phones)
    sep = is_separator_phone(phones)
    P = len(phones)

    ph_t = torch.from_numpy(phones)[None]
    pc_t = torch.from_numpy(pclass)[None]
    s22_t = torch.from_numpy(side22)[None]
    pm_t = torch.ones((1, P), dtype=torch.bool)
    pl_t = torch.tensor([P], dtype=torch.long)
    st_t = torch.from_numpy(stress)[None]
    sp_t = torch.from_numpy(sep)[None]

    p = model.planner
    h_phone = p.encode_linguistic(ph_t, pc_t, s22_t, pm_t)
    db = p.forward_duration_and_baseline(h_phone, pm_t, pl_t, st_t, sp_t, s22_t, vc)
    durations = allocate_group_bounded_durations(
        db["exp_dur"][0].numpy(), stress, sep, float(db["e_lex_pred"][0].item()), float(db["e_sep_pred"][0].item())
    )
    T = int(durations.sum())

    ac_idx, starts, ends = build_acoustic_knot_spans(phones, durations)
    ac_span_dur = np.maximum(np.round(ends - starts).astype(np.int64), 1)
    N = len(ac_idx)
    ac_idx_t = torch.from_numpy(ac_idx)[None]
    ac_mask_t = torch.ones((1, N), dtype=torch.bool)
    ac_lens_t = torch.tensor([N], dtype=torch.long)
    kn_mask_t = torch.ones((1, N + 1), dtype=torch.bool)

    inv_log64 = 1.0 / float(np.log(64.0))
    ac_ld = np.zeros((1, N + 1), dtype=np.float32)
    ac_ld[0, :N] = np.log(np.maximum(ac_span_dur.astype(np.float32), 1.0)) * inv_log64
    ac_ld_t = torch.from_numpy(ac_ld)

    h_ac_seq = p.gather_acoustic_context(h_phone, ac_idx_t, ac_mask_t, ac_lens_t)
    v_logits = p.forward_voicing(h_ac_seq, ac_ld_t, ac_mask_t, vc)
    a_fidx, a_tim = build_frame_expansion_indices(ac_span_dur)
    v_fl = interpolate_voicing_logits_to_frames(
        v_logits, torch.from_numpy(a_fidx[:T])[None], torch.from_numpy(a_tim[:T, 0])[None], ac_mask_t
    )[0].numpy()
    v_hard = apply_voicing_morphology_np((1.0 / (1.0 + np.exp(-np.clip(v_fl, -20.0, 20.0)))) > 0.5)

    base_std = db["base_mean"]
    y_kn = p.sample_flow(h_ac_seq, ac_ld_t, base_std, kn_mask_t, vc, steps=4, temperature=0.70, y0=torch.from_numpy(flow_y0)[None])[0].numpy()

    mu_u = float(calib["mu_mean"]) + float(base_std[0, 0].item()) * float(calib["mu_std"])
    rmed_u = float(calib["rmed_mean"]) + float(base_std[0, 1].item()) * float(calib["rmed_std"])
    kf0 = np.empty((2 * N + 1,), dtype=np.float32)
    krms = np.empty((2 * N + 1,), dtype=np.float32)
    kf0[0 : 2 * N : 2] = y_kn[:N, 0] * F0_KNOT_SCALE_ST + mu_u
    kf0[1 : 2 * N : 2] = y_kn[:N, 1] * F0_KNOT_SCALE_ST + mu_u
    kf0[2 * N] = y_kn[N, 0] * F0_KNOT_SCALE_ST + mu_u
    krms[0 : 2 * N : 2] = y_kn[:N, 2] * RMS_KNOT_SCALE + rmed_u
    krms[1 : 2 * N : 2] = y_kn[:N, 3] * RMS_KNOT_SCALE + rmed_u
    krms[2 * N] = y_kn[N, 2] * RMS_KNOT_SCALE + rmed_u

    mu_mean = float(calib["mu_mean"])
    f0_lo = float(calib.get("f0_p005_st", mu_mean - 10.0))
    f0_hi = float(calib.get("f0_p995_st", mu_mean + 10.0))
    f0_frame = np.clip(render_shared_knots_np(kf0, phones, durations, smooth=True), f0_lo - 2.0, f0_hi + 2.0)
    rms_frame = np.clip(render_shared_knots_np(krms, phones, durations, smooth=True), -10.0, 0.0)

    h_ac = model.adapter(h_phone, ph_t, s22_t, pm_t, vc)
    p_idx, tim = build_frame_expansion_indices(durations)
    h_exp = torch.gather(h_ac, 1, torch.from_numpy(p_idx[:T])[None, :, None].expand(1, T, model.adapter.out_dim))
    f0_t = torch.from_numpy(f0_frame)[None]
    v_t = torch.from_numpy(v_hard.astype(np.float32))[None]
    r_t = torch.from_numpy(rms_frame)[None]
    pros, f0_hz = model.shared_physical_prosody_features(v_t, f0_t, r_t)
    frame_in = model.shift_frame_input_lookahead(
        torch.cat([h_exp, pros, torch.from_numpy(tim[:T])[None]], dim=-1).transpose(1, 2).contiguous()
    )
    z, _ = model.trunk(frame_in, vc, states=None)
    wav = model.head.forward_conditioned(z, f0_hz, v_t, [seed], vc)[0, 0].numpy()

    s_err = 0.0
    if verify_stream:
        tr_st = model.trunk.init_state(1, dev, frame_in.dtype)
        hd_st = model.head.init_state(1, dev)
        chunks, cur = [], 0
        for cs in [4, 7, 13, 16]:
            if cur >= T:
                break
            end = min(T, cur + cs)
            zc, tr_st = model.trunk(frame_in[:, :, cur:end], vc, states=tr_st)
            yc, hd_st = model.head.stream_step_conditioned(zc, f0_hz[:, cur:end], v_t[:, cur:end], [seed], vc, hd_st)
            if yc.shape[-1] > 0:
                chunks.append(yc)
            cur = end
        while cur < T:
            end = min(T, cur + 16)
            zc, tr_st = model.trunk(frame_in[:, :, cur:end], vc, states=tr_st)
            yc, hd_st = model.head.stream_step_conditioned(zc, f0_hz[:, cur:end], v_t[:, cur:end], [seed], vc, hd_st)
            if yc.shape[-1] > 0:
                chunks.append(yc)
            cur = end
        chunks.append(model.head.stream_flush(hd_st))
        wav_s = torch.cat(chunks, dim=-1)[0, 0].numpy()
        s_err = float(np.max(np.abs(wav - wav_s)))
    return wav, durations, s_err


@torch.no_grad()
def main() -> None:
    scratch = Path(os.environ.get("RUNEVOX_SCRATCH", "/scratch/runevox"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=scratch / "runevox_v8/base_v8_v3_qat/base_v8_qat_best.pt")
    ap.add_argument("--out-dir", type=Path, default=scratch / "runevox_v8/export_v8_v3")
    ap.add_argument("--unseen-dir", type=Path, default=scratch / "runevox_v8/unseen_enroll_v3")
    args = ap.parse_args()

    # Pre-validate checkpoint core voice names and all discovered unseen `.rvvoice.pt` packs BEFORE writing any staging files!
    raw_ckpt = args.ckpt.read_bytes()
    expected_base_sha = hashlib.sha256(raw_ckpt).hexdigest()
    ck_meta = torch.load(io.BytesIO(raw_ckpt), map_location="cpu", weights_only=False)
    core_names = _selected_core_speakers(ck_meta, model=None)
    for spk in core_names:
        _validate_safe_voice_name(spk)
    reserved_names = set(core_names) | ({"bass_55hz"} if core_names else set())
    del ck_meta, raw_ckpt

    unseen_by_spk: dict[str, list[Path]] = {}
    if args.unseen_dir.exists():
        for rv_p in sorted(args.unseen_dir.glob("*/*.rvvoice.pt")):
            spk = _voice_name_from_rv_path(rv_p)
            _validate_safe_voice_name(spk)
            if spk in reserved_names:
                raise ValueError(f"Unseen voice pack {rv_p} collides with reserved core voice name {spk!r}")
            unseen_by_spk.setdefault(spk, []).append(rv_p)

    unseen_loaded: list[tuple[str, Path, VoiceControls, dict]] = []
    for spk in sorted(unseen_by_spk):
        cands = unseen_by_spk[spk]
        if len(cands) == 1:
            chosen = cands[0]
        else:
            # Allow only the explicit legacy `<spk>_60m` vs `<spk>` pair, preferring `_60m` and validating all candidates.
            parent_map = {p.parent.name: p for p in cands}
            if len(cands) != 2 or set(parent_map.keys()) != {f"{spk}_60m", spk}:
                raise ValueError(f"Ambiguous duplicate unseen packs for {spk!r}: {[str(p) for p in cands]}")
            chosen = parent_map[f"{spk}_60m"]
        chosen_loaded = None
        for cand in cands:
            vc, calib = load_vc_from_rvvoice(cand, torch.device("cpu"), expected_base_sha=expected_base_sha)
            if cand == chosen:
                chosen_loaded = (spk, cand, vc, calib)
        assert chosen_loaded is not None
        unseen_loaded.append(chosen_loaded)

    model, ck, base_sha = export_base_v8(args.ckpt, args.out_dir / "base_staging")
    assert base_sha == expected_base_sha

    # Export clean trained core HiFi-TTS voice packs + bass_55hz (<65 Hz parity voice) + enrolled unseen packs!
    voices_root = args.out_dir / "voices_staging"
    if voices_root.exists():
        shutil.rmtree(voices_root)
    voices_root.mkdir(parents=True, exist_ok=True)
    exported_core = _selected_core_speakers(ck, model=model)
    bass_exported = False
    for spk in exported_core:
        sid = torch.tensor([int(ck["spk_to_id"][spk])], dtype=torch.long)
        vc, _, _ = model.speaker_controls(sid, noise_std=0.0)
        export_voice_staging(vc, ck["speaker_stats"][spk], spk, voices_root / spk, base_sha)
        if spk == "hifi_6097":
            bass_calib = dict(mu_mean=0.5, mu_std=1.2, rmed_mean=-2.8, rmed_std=0.6, f0_p005_st=-1.6, f0_p995_st=4.0)
            export_voice_staging(vc, bass_calib, "bass_55hz", voices_root / "bass_55hz", base_sha)
            bass_exported = True
    if not bass_exported and exported_core:
        sid = torch.tensor([int(ck["spk_to_id"][exported_core[0]])], dtype=torch.long)
        vc, _, _ = model.speaker_controls(sid, noise_std=0.0)
        bass_calib = dict(mu_mean=0.5, mu_std=1.2, rmed_mean=-2.8, rmed_std=0.6, f0_p005_st=-1.6, f0_p995_st=4.0)
        export_voice_staging(vc, bass_calib, "bass_55hz", voices_root / "bass_55hz", base_sha)

    unseen_first: tuple[str, VoiceControls, dict] | None = None
    for spk, rv_p, vc, calib in unseen_loaded:
        if spk == "h2_3493" or unseen_first is None:
            unseen_first = (spk, vc, calib)
        export_voice_staging(vc, calib, spk, voices_root / spk, base_sha)
    unseen_exported = len(unseen_loaded)

    print(
        f"[export-v8] exported {len(exported_core) + int(bool(exported_core)) + unseen_exported} .rvvoice staging directories "
        f"({len(exported_core)} core + bass_55hz + {unseen_exported} unseen) -> {voices_root}",
        flush=True,
    )
    generate_v8_fixtures(model, ck, base_sha, unseen_first, args.out_dir / "fixtures", exported_core_speakers=exported_core)


if __name__ == "__main__":
    main()
