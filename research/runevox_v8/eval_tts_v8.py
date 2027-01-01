"""Full end-to-end Text-to-Speech synthesis & multi-voice 44.1 kHz audition generator for RuneVox v8.

Runs the COMPLETE pipeline (zero oracle durations, zero oracle F0/RMS!):
  Text -> Rust `runevox-phonemize-batch` -> `PhonePlannerV8` (durations + 2D Cholesky baseline +
  3-knot voicing + 4-step OT-CFM `ProsodyFlow`) -> speaker calibration -> shared physical F0/RMS ->
  `AcousticPhoneAdapterV8` -> `UnifiedCausalTrunkV8` -> `H1024Full513SlimConditioned` -> 44.1 kHz WAV!

Supports both:
  - Seen training voices (`--speaker hifi_6097`, `hifi_92`, `hifi_9017`, `hifi_9136`, etc.)
  - Enrolled unseen `.rvvoice.pt` packs (`--rvvoice /path/to/spk.rvvoice.pt`)
  - Optional exact deployed W8A8+FP16 simulation (`--w8`) and chunk-invariance verification.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import soundfile as sf
import torch

from research.runevox_v7.data import F0_KNOT_SCALE_ST, RMS_KNOT_SCALE
from research.runevox_v7.features import (
    apply_voicing_morphology_np,
    build_acoustic_knot_spans,
    extract_phone_side_features_v7,
    phone_classes_np,
    render_shared_knots_np,
)
from research.stage2_v3.features import (
    MAX_DURATION,
    allocate_group_bounded_durations,
    build_frame_expansion_indices,
    interpolate_voicing_logits_to_frames,
    is_separator_phone,
    is_stress_phone,
)

from .model_v8 import RuneVoxV8Base, VoiceControls
from .qat_v8 import apply_w8_ptq_folded_v8_inplace, strip_qat_wrappers_sd
from .source44k import SAMPLE_RATE_44K

ROOT = Path(__file__).resolve().parents[2]
PHONEMIZE_BIN = ROOT / "target/release/runevox-phonemize-batch"
MODELS_DIR = Path(os.environ.get("RUNEVOX_MODELS_DIR") or ROOT.parent / "runevox-models")
LEXICON_BIN = MODELS_DIR / "lexicon.bin"
G2P_TENSORS = MODELS_DIR / "g2p.tensors"


def phonemize_text_rust(text: str) -> np.ndarray:
    line = f"q0\t{text.replace(chr(9), ' ').replace(chr(10), ' ')}\n"
    proc = subprocess.run(
        [str(PHONEMIZE_BIN), str(LEXICON_BIN), str(G2P_TENSORS)],
        input=line.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    out = proc.stdout.decode("utf-8").strip()
    _, pids = out.split("\t", 1)
    return np.asarray([int(x) for x in pids.split()], dtype=np.int64)


@torch.inference_mode()
def synthesize_e2e_v8(
    model: RuneVoxV8Base,
    vc: VoiceControls,
    calib: dict,
    text: str,
    device: torch.device,
    seed: int = 42,
    flow_steps: int = 4,
    prosody_temp: float = 0.70,
    speed: float = 1.0,
    verify_streaming: bool = False,
) -> tuple[np.ndarray, dict]:
    phones = phonemize_text_rust(text)
    pclass = phone_classes_np(phones)
    side22 = extract_phone_side_features_v7(phones)
    stress = is_stress_phone(phones)
    sep = is_separator_phone(phones)
    P = len(phones)

    ph_t = torch.from_numpy(phones)[None].to(device)
    pc_t = torch.from_numpy(pclass)[None].to(device)
    s22_t = torch.from_numpy(side22)[None].to(device)
    pm_t = torch.ones((1, P), dtype=torch.bool, device=device)
    pl_t = torch.tensor([P], dtype=torch.long, device=device)
    st_t = torch.from_numpy(stress)[None].to(device)
    sp_t = torch.from_numpy(sep)[None].to(device)

    p = model.planner
    h_phone = p.encode_linguistic(ph_t, pc_t, s22_t, pm_t)
    db = p.forward_duration_and_baseline(h_phone, pm_t, pl_t, st_t, sp_t, s22_t, vc)

    # Allocate exact integer durations (stress keeps d=1, group-bounded lexical/separator budgets!)
    exp_dur_np = db["exp_dur"][0].cpu().numpy()
    e_lex = float(db["e_lex_pred"][0].item()) / max(float(speed), 0.5)
    e_sep = float(db["e_sep_pred"][0].item()) / max(float(speed), 0.5)
    durations = allocate_group_bounded_durations(exp_dur_np, stress, sep, e_lex, e_sep)
    T = int(durations.sum())

    # Acoustic spans & voicing
    ac_idx, starts, ends = build_acoustic_knot_spans(phones, durations)
    ac_span_dur = np.maximum(np.round(ends - starts).astype(np.int64), 1)
    N = len(ac_idx)
    ac_idx_t = torch.from_numpy(ac_idx)[None].to(device)
    ac_mask_t = torch.ones((1, N), dtype=torch.bool, device=device)
    ac_lens_t = torch.tensor([N], dtype=torch.long, device=device)
    kn_mask_t = torch.ones((1, N + 1), dtype=torch.bool, device=device)

    inv_log64 = 1.0 / float(np.log(64.0))
    ac_ld = np.zeros((1, N + 1), dtype=np.float32)
    ac_ld[0, :N] = np.log(np.maximum(ac_span_dur.astype(np.float32), 1.0)) * inv_log64
    ac_ld_t = torch.from_numpy(ac_ld).to(device)

    h_ac_seq = p.gather_acoustic_context(h_phone, ac_idx_t, ac_mask_t, ac_lens_t)
    v_logits = p.forward_voicing(h_ac_seq, ac_ld_t, ac_mask_t, vc)
    a_fidx, a_tim = build_frame_expansion_indices(ac_span_dur)
    v_frame_logits = interpolate_voicing_logits_to_frames(
        v_logits,
        torch.from_numpy(a_fidx[:T])[None].to(device),
        torch.from_numpy(a_tim[:T, 0])[None].to(device),
        ac_mask_t,
    )[0].cpu().numpy()
    v_prob = 1.0 / (1.0 + np.exp(-np.clip(v_frame_logits, -20.0, 20.0)))
    v_hard = apply_voicing_morphology_np(v_prob > 0.5)

    # Sample ProsodyFlow OT-CFM knots & convert speaker-relative baseline -> physical semitones/log-RMS!
    base_std = db["base_mean"]  # deterministic baseline mean (clean, stable across calls)
    gen = torch.Generator(device=device).manual_seed(seed)
    y0 = torch.randn((1, N + 1, 4), device=device, dtype=torch.float32, generator=gen)
    y_kn = p.sample_flow(h_ac_seq, ac_ld_t, base_std, kn_mask_t, vc, steps=flow_steps, temperature=prosody_temp, y0=y0)[0].cpu().numpy()

    mu_u = float(calib["mu_mean"]) + float(base_std[0, 0].item()) * float(calib["mu_std"])
    rmed_u = float(calib["rmed_mean"]) + float(base_std[0, 1].item()) * float(calib["rmed_std"])

    kf0_flat = np.empty((2 * N + 1,), dtype=np.float32)
    krms_flat = np.empty((2 * N + 1,), dtype=np.float32)
    kf0_flat[0 : 2 * N : 2] = y_kn[:N, 0] * F0_KNOT_SCALE_ST + mu_u
    kf0_flat[1 : 2 * N : 2] = y_kn[:N, 1] * F0_KNOT_SCALE_ST + mu_u
    kf0_flat[2 * N] = y_kn[N, 0] * F0_KNOT_SCALE_ST + mu_u
    krms_flat[0 : 2 * N : 2] = y_kn[:N, 2] * RMS_KNOT_SCALE + rmed_u
    krms_flat[1 : 2 * N : 2] = y_kn[:N, 3] * RMS_KNOT_SCALE + rmed_u
    krms_flat[2 * N] = y_kn[N, 2] * RMS_KNOT_SCALE + rmed_u

    # Soft physical safety rail using speaker p005..p995 (matching export_v8 & Rust fallback on calib["mu_mean"])
    mu_mean = float(calib["mu_mean"])
    f0_lo = float(calib.get("f0_p005_st", mu_mean - 10.0))
    f0_hi = float(calib.get("f0_p995_st", mu_mean + 10.0))
    f0_frame = np.clip(render_shared_knots_np(kf0_flat, phones, durations, smooth=True), f0_lo - 2.0, f0_hi + 2.0)
    rms_frame = np.clip(render_shared_knots_np(krms_flat, phones, durations, smooth=True), -10.0, 0.0)

    # Acoustic adapter -> Trunk -> 44.1 kHz Head
    h_ac = model.adapter(h_phone, ph_t, s22_t, pm_t, vc)
    p_idx, tim = build_frame_expansion_indices(durations)
    h_exp = torch.gather(h_ac, 1, torch.from_numpy(p_idx[:T])[None, :, None].to(device).expand(1, T, model.adapter.out_dim))

    f0_t = torch.from_numpy(f0_frame)[None].to(device)
    v_t = torch.from_numpy(v_hard.astype(np.float32))[None].to(device)
    r_t = torch.from_numpy(rms_frame)[None].to(device)
    pros, f0_hz = model.shared_physical_prosody_features(v_t, f0_t, r_t)
    tim_t = torch.from_numpy(tim[:T])[None].to(device)
    frame_in = torch.cat([h_exp, pros.to(h_exp.dtype), tim_t.to(h_exp.dtype)], dim=-1).transpose(1, 2).contiguous()
    frame_in = model.shift_frame_input_lookahead(frame_in)

    z, _ = model.trunk(frame_in, vc, states=None)
    wav = model.head.forward_conditioned(z, f0_hz, v_t, [seed], vc)[0, 0].float().cpu().numpy()

    stream_err = 0.0
    if verify_streaming:
        tr_st = model.trunk.init_state(1, device, frame_in.dtype)
        hd_st = model.head.init_state(1, device)
        chunks = []
        cur = 0
        for cs in [3, 5, 8, 13, 21]:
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
        wav_s = torch.cat(chunks, dim=-1)[0, 0].float().cpu().numpy()
        stream_err = float(np.max(np.abs(wav - wav_s)))

    info = dict(
        frames=T,
        duration_s=round(len(wav) / SAMPLE_RATE_44K, 2),
        voiced_frac=round(float(v_hard.mean()), 3),
        f0_med_hz=round(float(55.0 * (2.0 ** (np.median(f0_frame[v_hard]) / 12.0))), 1) if v_hard.any() else 0.0,
        stream_err=stream_err,
    )
    return wav, info


_EXPECTED_VC_SHAPES: dict[str, tuple[int, ...]] = {
    "dur_bias": (1, 192),
    "phrase_bias": (1, 96),
    "v_bias": (1, 192),
    "flow_g_bias": (1, 128),
    "ad_in_bias": (1, 192),
    "ad_out_scale": (1, 192),
    "ad_out_bias": (1, 192),
    "tr_in_bias": (1, 256),
    "tr_pw1_scale": (1, 8, 448),
    "tr_pw1_bias": (1, 8, 448),
    "tr_pw2_scale": (1, 8, 256),
    "tr_pw2_bias": (1, 8, 256),
    "hd_sub_bias": (1, 256),
    "hd_eq_h_513": (1, 513),
    "hd_eq_n_513": (1, 513),
}


def load_vc_from_rvvoice(
    rv_path: Path,
    device: torch.device,
    expected_base_sha: str | None = None,
) -> tuple[VoiceControls, dict]:
    """Safely load a `.rvvoice.pt` pack with `weights_only=True` and strict shape/dtype/finiteness/provenance checks."""
    d = torch.load(rv_path, map_location="cpu", weights_only=True)
    if not isinstance(d, dict) or "vc_t1b" not in d or "calib" not in d:
        raise ValueError(f"Malformed .rvvoice.pt pack: {rv_path}")
    if expected_base_sha is not None:
        got_sha = d.get("base_sha256")
        if got_sha != expected_base_sha:
            raise ValueError(
                f"Voice pack {rv_path} base_sha256={got_sha!r} does not match expected base {expected_base_sha!r}"
            )
    raw_vc = d["vc_t1b"]
    expected_fields = set(_EXPECTED_VC_SHAPES.keys())
    if not isinstance(raw_vc, dict) or set(raw_vc.keys()) != expected_fields:
        raise ValueError(f"Invalid vc_t1b keys in {rv_path}")
    vc_d = {}
    for k, exp_shape in _EXPECTED_VC_SHAPES.items():
        v = raw_vc[k]
        if not isinstance(v, torch.Tensor) or not v.is_floating_point() or tuple(v.shape) != exp_shape:
            raise ValueError(
                f"Invalid tensor {k} in {rv_path}: type={type(v).__name__} "
                f"dtype={getattr(v, 'dtype', None)} shape={tuple(v.shape) if isinstance(v, torch.Tensor) else None} "
                f"(expected floating {exp_shape})"
            )
        vf = v.float()
        if not torch.isfinite(vf).all():
            raise ValueError(f"Non-finite float32 values in {k} of {rv_path}")
        vc_d[k] = vf.to(device)
    calib = d["calib"]
    if not isinstance(calib, dict):
        raise ValueError(f"Invalid calib dict in {rv_path}")
    for req in ("mu_mean", "mu_std", "rmed_mean", "rmed_std"):
        if req not in calib or not math.isfinite(float(calib[req])):
            raise ValueError(f"Missing or non-finite calib[{req}] in {rv_path}")
    for opt in ("f0_p005_st", "f0_p995_st"):
        if opt in calib and not math.isfinite(float(calib[opt])):
            raise ValueError(f"Non-finite calib[{opt}] in {rv_path}")
    return VoiceControls(**vc_d), calib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--speakers", nargs="*", default=["hifi_6097", "hifi_92", "hifi_9017", "hifi_6670", "hifi_8051"])
    ap.add_argument("--rvvoices", nargs="*", type=Path, default=[])
    ap.add_argument("--w8", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_ckpt = args.base_ckpt.read_bytes()
    base_sha = hashlib.sha256(raw_ckpt).hexdigest()
    ck = torch.load(io.BytesIO(raw_ckpt), map_location="cpu", weights_only=False)
    model = RuneVoxV8Base(num_train_speakers=len(ck["spk_to_id"]), planner_dropout=0.0, acoustic_dropout=0.0).to(dev)
    model.load_state_dict(strip_qat_wrappers_sd(ck["ema"]), strict=True)
    if args.w8:
        n_w8 = apply_w8_ptq_folded_v8_inplace(model)
        print(f"[eval-tts-v8] applied folded W8A8+FP16 ({n_w8} matrices)", flush=True)
    model.eval()

    prompts = [
        ("greeting", "Good morning! This is RuneVox running natively at forty four point one kilohertz, completely offline on your phone."),
        ("expressive", "Wait, did you really hear the difference in those crisp consonants, or was it just my imagination?"),
        ("technical", "The frozen base model weighs under five megabytes, while each plug-in voice pack adds only twenty-six kilobytes with zero extra compute."),
    ]
    tag = "w8" if args.w8 else "fp32"
    summary = {}

    for spk in args.speakers:
        if spk not in ck["spk_to_id"]:
            continue
        sid = torch.tensor([ck["spk_to_id"][spk]], device=dev, dtype=torch.long)
        vc, _, _ = model.speaker_controls(sid, noise_std=0.0)
        calib = ck["speaker_stats"][spk]
        summary[spk] = {}
        for pname, txt in prompts:
            wav, info = synthesize_e2e_v8(model, vc, calib, txt, dev, verify_streaming=(pname == "greeting"))
            out_p = args.out_dir / f"{spk}_{pname}_{tag}.wav"
            sf.write(str(out_p), np.clip(wav, -0.99, 0.99), SAMPLE_RATE_44K, subtype="PCM_16")
            summary[spk][pname] = info
            print(f"  [TTS {tag}] {spk} / {pname}: {info}", flush=True)

    for rv_p in args.rvvoices:
        vc, calib = load_vc_from_rvvoice(rv_p, dev, expected_base_sha=base_sha)
        spk = rv_p.stem.removesuffix(".rvvoice")
        summary[f"unseen_{spk}"] = {}
        for pname, txt in prompts:
            wav, info = synthesize_e2e_v8(model, vc, calib, txt, dev, verify_streaming=(pname == "greeting"))
            out_p = args.out_dir / f"unseen_{spk}_{pname}_{tag}.wav"
            sf.write(str(out_p), np.clip(wav, -0.99, 0.99), SAMPLE_RATE_44K, subtype="PCM_16")
            summary[f"unseen_{spk}"][pname] = info
            print(f"  [TTS {tag}] unseen_{spk} / {pname}: {info}", flush=True)

    (args.out_dir / f"tts_summary_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[eval-tts-v8] DONE -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
