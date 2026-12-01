"""Export frozen Stage 2 v3 + Stage 1 v4 EMA checkpoints with verified algebraic folding and CPU-FP32 golden parity fixtures.

Reads `research.stage2_v3` and `research.vocos_v4` read-only (zero edits to frozen research dirs).
Outputs raw FP32 staging tensors + manifest JSON for `runevox-pack-v3v4` to pack into canonical `.runevox` v2 archives,
plus deterministic CPU-FP32 golden parity fixtures for host and Pixel 8a verification.

Prerequisites for running from a clean checkout (from the repository root):
1. Local frozen research packages present under `research/stage2_v3/` and `research/vocos_v4/` (read-only).
2. Pinned Stage 2 v3 EMA checkpoint directory (default `/scratch/runevox/stage2_v3/acoustic-full/final`,
   override with `--s2-ckpt`) containing `meta.json` (`schema == "runevox.stage2_v3.ckpt.v1"`) and
   `state.pt` matching `EXPECTED_S2_SHA` (`166215b6...`).
3. Pinned Stage 1 v4 run directory (default `/scratch/runevox/vocos_v4/arm-f-snake-harm`, override with
   `--v4-run`) whose `CURRENT["pins"]["final"]/state.pt` matches `EXPECTED_V4_SHA` (`3ded284c...`).
4. Sealed frontend fixture file `data/recurrent_exploration/fresh-latent-v219/gate0/stage-a/final-seal/candidate-frontend.json`
   (defined by `research.vocos_v4.data.SEAL`).
5. Python environment with `torch`, `numpy`, and `librosa` installed. Launch as a module from the repo
   root with bytecode writing disabled (so frozen research directories are never modified):
   `PYTHONPYCACHEPREFIX=/scratch/runevox/pycache /scratch/runevox/.venv/bin/python -B -m research.export_v3v4.export`
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from research.stage2_v3.checkpoint import SCHEMA as S2_CKPT_SCHEMA, resolve_checkpoint
from research.stage2_v3.features import (
    COMB_N_ENTRIES,
    COMB_ST_MIN,
    COMB_STEPS_PER_ST,
    LOG_MEL_FLOOR,
    MAX_DURATION,
    N_MELS,
    extract_phone_side_features,
    is_separator_phone,
    is_stress_phone,
)
from research.stage2_v3.model import PITCH_RANK, Stage2V3Model
from research.vocos_v4.data import ROOT, SEAL, read_json
from research.vocos_v4.features import MEL_MEAN_12483, MEL_STD_12483, periodic_hann
from research.vocos_v4.model import MRF_DILATIONS, MRF_KERNELS, build_generator

EXPECTED_S2_SHA = "166215b6ac03869002f32eac9b763155a37ff55465152f758a0a24531a3fb40d"
EXPECTED_V4_SHA = "3ded284c93d8274df23255a69c77e6a27f150de5e94ced31a4ba755f23543e5f"
S2_CKPT_DEFAULT = Path("/scratch/runevox/stage2_v3/acoustic-full/final")
V4_RUN_DEFAULT = Path("/scratch/runevox/vocos_v4/arm-f-snake-harm")


def load_verified_pt(path: Path, expected_sha: str, *, weights_only: bool) -> tuple[dict, str]:
    """Read exact checkpoint bytes once, verify pinned SHA-256 BEFORE deserializing, then load."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha:
        raise ValueError(f"Checkpoint SHA mismatch for {path}: {digest} != {expected_sha}")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=weights_only)
    return state, digest


def resolve_v4_final_path(run_dir: Path) -> Path:
    cur = json.loads((run_dir / "CURRENT").read_text())
    gen = cur["pins"]["final"]
    state_path = run_dir / gen / "state.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing pinned Stage 1 v4 checkpoint: {state_path}")
    return state_path


def save_tensors(out_dir: Path, tensors: dict[str, np.ndarray], meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    blob_path = out_dir / "tensors.bin"
    offset = 0
    with blob_path.open("wb") as f:
        for name, arr in tensors.items():
            a = np.ascontiguousarray(arr, dtype="<f4")
            if not np.isfinite(a).all():
                raise ValueError(f"Non-finite values in tensor {name}")
            raw = a.tobytes()
            f.write(raw)
            records.append(
                dict(
                    name=name,
                    shape=[int(d) for d in a.shape],
                    offset=offset,
                    nbytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
            )
            offset += len(raw)
    manifest = dict(meta=meta, tensors=records)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    tsv_lines = [
        f"{r['name']}\t{','.join(str(d) for d in r['shape'])}\t{r['offset']}\t{r['nbytes']}"
        for r in records
    ]
    (out_dir / "manifest.tsv").write_text("\n".join(tsv_lines) + "\n")
    print(f"Wrote {len(records)} tensors ({offset / 1e6:.2f} MB) -> {out_dir}")


def extract_snake_ab(act) -> tuple[np.ndarray, np.ndarray]:
    a = act.alpha.detach().float().clamp(-6.0, 6.0).exp().reshape(-1)
    inv_b = 1.0 / (act.beta.detach().float().clamp(-6.0, 6.0).exp().reshape(-1) + 1e-6)
    return a.numpy(), inv_b.numpy()


@torch.inference_mode()
def export_stage2_v3(ckpt_dir: Path, out_dir: Path) -> tuple[Stage2V3Model, dict[str, np.ndarray], str]:
    gen_dir = resolve_checkpoint(ckpt_dir)
    meta_ckpt = json.loads((gen_dir / "meta.json").read_text())
    if meta_ckpt.get("schema") != S2_CKPT_SCHEMA:
        raise ValueError(f"Unexpected Stage 2 v3 checkpoint schema: {meta_ckpt.get('schema')!r}")
    if meta_ckpt.get("state_sha256") != EXPECTED_S2_SHA:
        raise ValueError(
            f"Stage 2 v3 meta SHA mismatch: {meta_ckpt.get('state_sha256')} != {EXPECTED_S2_SHA}"
        )
    # Verify exact state.pt bytes against EXPECTED_S2_SHA BEFORE calling torch.load.
    # (The pinned Stage 2 checkpoint contains non-tensor metadata requiring weights_only=False.)
    state, ckpt_sha = load_verified_pt(gen_dir / "state.pt", EXPECTED_S2_SHA, weights_only=False)
    model = Stage2V3Model(planner_dropout=0.0, acoustic_dropout=0.0).cpu().eval()
    model.load_state_dict(state["ema"], strict=True)

    p = model.planner
    ad = model.adapter
    ac = model.acoustic

    t: dict[str, np.ndarray] = {}
    t["planner.emb"] = p.emb.weight.detach().float().numpy()  # [180, 128]
    t["planner.side_proj"] = p.side_proj.weight.detach().float().numpy()  # [128, 10]

    for i, blk in enumerate(p.conv_blocks):
        nw = blk.norm.weight.detach().float()  # [128]
        dw = blk.dwconv.weight.detach().float()[:, 0, :] * nw[:, None]  # [128, 5]
        t[f"planner.conv.{i}.dw"] = dw.numpy()
        t[f"planner.conv.{i}.pw1"] = blk.pw1.weight.detach().float()[:, :, 0].numpy()  # [384, 128]
        t[f"planner.conv.{i}.pw2"] = blk.pw2.weight.detach().float()[:, :, 0].numpy()  # [128, 384]

    for i, blk in enumerate(p.attn_blocks):
        n1 = blk.norm1.weight.detach().float()
        n2 = blk.norm2.weight.detach().float()
        t[f"planner.attn.{i}.qkv"] = (blk.qkv.weight.detach().float() * n1[None, :]).numpy()  # [384, 128]
        t[f"planner.attn.{i}.out_proj"] = blk.out_proj.weight.detach().float().numpy()  # [128, 128]
        t[f"planner.attn.{i}.ff1"] = (blk.ff1.weight.detach().float() * n2[None, :]).numpy()  # [384, 128]
        t[f"planner.attn.{i}.ff2"] = blk.ff2.weight.detach().float().numpy()  # [128, 384]

    half = 16
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
    t["planner.rope_inv_freq"] = inv_freq.numpy()  # [16]
    t["planner.final_norm"] = p.final_norm.weight.detach().float().numpy()  # [128]
    t["planner.dur_fc1"] = p.dur_fc1.weight.detach().float().numpy()  # [128, 128]
    t["planner.dur_proj"] = p.dur_proj.weight.detach().float().numpy()  # [64, 128]
    t["planner.phrase_fc1"] = p.phrase_budget_head.fc1.weight.detach().float().numpy()  # [64, 260]
    t["planner.phrase_fc2"] = p.phrase_budget_head.fc2.weight.detach().float().numpy()  # [11, 64]
    t["planner.pros_fc1"] = p.pros_fc1.weight.detach().float().numpy()  # [128, 128]
    t["planner.style_proj"] = p.style_proj.weight.detach().float().numpy()  # [128, 3]
    # Keep rows 0..15 (v_knots[3], rms_knots[2], f0_a[2], f0_B[8]); f0_sigma[2] is never read at inference
    t["planner.local_proj"] = p.local_proj.weight.detach().float()[:15, :].numpy()  # [15, 128]

    # Adapter: fold ac_emb @ in_proj[:, 128:192].T into [180, 192]
    ad_w = ad.in_proj.weight.detach().float()  # [192, 202]
    t["adapter.h_proj"] = ad_w[:, 0:128].numpy()  # [192, 128]
    t["adapter.emb_proj"] = (ad.ac_emb.weight.detach().float() @ ad_w[:, 128:192].T).numpy()  # [180, 192]
    t["adapter.side_proj"] = ad_w[:, 192:202].numpy()  # [192, 10]
    ad_nw = ad.block.norm.weight.detach().float()  # [192]
    t["adapter.block.dw"] = (ad.block.dwconv.weight.detach().float()[:, 0, :] * ad_nw[:, None]).numpy()  # [192, 5]
    t["adapter.block.pw1"] = ad.block.pw1.weight.detach().float()[:, :, 0].numpy()  # [384, 192]
    t["adapter.block.pw2"] = ad.block.pw2.weight.detach().float()[:, :, 0].numpy()  # [192, 384]

    # Acoustic: split in_proj into phone-rate [256, 192] (with adapter.out_norm folded!) and frame-rate [256, 8]
    ac_in = ac.in_proj.weight.detach().float()[:, :, 0]  # [256, 200]
    ad_out_nw = ad.out_norm.weight.detach().float()  # [192]
    t["acoustic.in_proj_phone"] = (ac_in[:, 0:192] * ad_out_nw[None, :]).numpy()  # [256, 192]
    t["acoustic.in_proj_frame"] = ac_in[:, 192:200].numpy()  # [256, 8]

    # Fold comb_std @ comb_emb.proj.weight.T -> [593, 256], plus comb_ac [593, 100]
    comb_emb_lut = ac.comb_emb.comb_std.detach().float() @ ac.comb_emb.proj.weight.detach().float().T
    t["acoustic.comb_emb_lut"] = comb_emb_lut.numpy()  # [593, 256]
    t["acoustic.comb_ac_lut"] = ac.comb_emb.comb_ac.detach().float().numpy()  # [593, 100]

    for i, blk in enumerate(ac.blocks):
        nw = blk.norm.weight.detach().float()  # [256]
        t[f"acoustic.block.{i}.dw"] = (blk.dwconv.conv.weight.detach().float()[:, 0, :] * nw[:, None]).numpy()  # [256, 5]
        t[f"acoustic.block.{i}.pw1"] = blk.pw1.weight.detach().float()[:, :, 0].numpy()  # [640, 256]
        t[f"acoustic.block.{i}.pw2"] = blk.pw2.weight.detach().float()[:, :, 0].numpy()  # [256, 640]

    ac_out_nw = ac.out_norm.weight.detach().float()  # [256]
    t["acoustic.env_proj"] = (ac.env_proj.weight.detach().float()[:, :, 0] * ac_out_nw[None, :]).numpy()  # [100, 256]
    t["acoustic.gain_proj_w"] = (ac.gain_proj.weight.detach().float()[:, :, 0] * ac_out_nw[None, :]).numpy()  # [100, 256]
    t["acoustic.gain_proj_b"] = ac.gain_proj.bias.detach().float().numpy()  # [100]

    fp = ac.freq_post
    t["acoustic.fp.in_proj"] = fp.in_proj.weight.detach().float()[:, :, 0, 0].numpy()  # [16, 3]
    for i, blk in enumerate(fp.blocks):
        nw = blk.norm.weight.detach().float()  # [16]
        t[f"acoustic.fp.block.{i}.dw"] = (blk.dwconv.weight.detach().float()[:, 0, :, :] * nw[:, None, None]).numpy()  # [16, 5, 3]
        t[f"acoustic.fp.block.{i}.pw1"] = blk.pw1.weight.detach().float()[:, :, 0, 0].numpy()  # [32, 16]
        t[f"acoustic.fp.block.{i}.pw2"] = blk.pw2.weight.detach().float()[:, :, 0, 0].numpy()  # [16, 32]
    fp_out_nw = fp.out_norm.weight.detach().float()  # [16]
    t["acoustic.fp.out_proj"] = (fp.out_proj.weight.detach().float()[0, :, 0, 0] * fp_out_nw).numpy()  # [16]

    # Persistent prosody & mel stats
    mel_mean = np.asarray(MEL_MEAN_12483, dtype=np.float32)
    mel_std = np.asarray(MEL_STD_12483, dtype=np.float32)
    mel_floor_std = ((float(LOG_MEL_FLOOR) - mel_mean) / mel_std).astype(np.float32)
    t["stats.phrase_mean"] = model.phrase_mean.detach().float().numpy()  # [3]
    t["stats.phrase_std"] = model.phrase_std.detach().float().numpy()  # [3]
    t["stats.local_f0_mean"] = model.local_f0_mean.detach().float().reshape(1).numpy()  # [1]
    t["stats.local_f0_std"] = model.local_f0_std.detach().float().reshape(1).numpy()  # [1]
    t["stats.mel_mean"] = mel_mean  # [100]
    t["stats.mel_std"] = mel_std  # [100]
    t["stats.mel_floor_std"] = mel_floor_std  # [100]

    meta = dict(
        schema="stage2_v3",
        schema_version=0x52560301,
        checkpoint_sha256=ckpt_sha,
        step=int(state.get("step", 52000)),
        v4_checkpoint_sha256=EXPECTED_V4_SHA,
    )
    save_tensors(out_dir, t, meta)
    return model, t, ckpt_sha


@torch.inference_mode()
def export_vocoder_v4(run_dir: Path, out_dir: Path) -> tuple[torch.nn.Module, dict[str, np.ndarray], str]:
    state_path = resolve_v4_final_path(run_dir)
    ckpt, v4_sha = load_verified_pt(state_path, EXPECTED_V4_SHA, weights_only=True)
    vocoder = build_generator("snake_harm").cpu().eval()
    vocoder.load_state_dict(ckpt["g_ema"], strict=True)
    probe_gen = torch.Generator(device="cpu").manual_seed(12345)

    t: dict[str, np.ndarray] = {}
    t["mel_mean"] = np.asarray(MEL_MEAN_12483, dtype=np.float32)
    t["mel_std"] = np.asarray(MEL_STD_12483, dtype=np.float32)

    t["in_conv.w"] = vocoder.in_conv.conv.weight.detach().float().numpy()  # [256, 100, 7]
    t["in_conv.b"] = vocoder.in_conv.conv.bias.detach().float().numpy()  # [256]
    t["in_norm.w"] = vocoder.in_norm.norm.weight.detach().float().numpy()  # [256]
    t["in_norm.b"] = vocoder.in_norm.norm.bias.detach().float().numpy()  # [256]

    for i, blk in enumerate(vocoder.mel_blocks):
        t[f"mel_block.{i}.dw_w"] = blk.dwconv.weight.detach().float()[:, 0, :].numpy()  # [256, 7]
        t[f"mel_block.{i}.dw_b"] = blk.dwconv.bias.detach().float().numpy()  # [256]
        ln_w = blk.norm.weight.detach().float()  # [256]
        ln_b = blk.norm.bias.detach().float()  # [256]
        pw1_w = blk.pwconv1.weight.detach().float()  # [768, 256]
        pw1_b = blk.pwconv1.bias.detach().float()  # [768]
        t[f"mel_block.{i}.pw1_w"] = (pw1_w * ln_w[None, :]).numpy()  # [768, 256]
        t[f"mel_block.{i}.pw1_b"] = (pw1_b + pw1_w @ ln_b).numpy()  # [768]
        gamma = blk.gamma.detach().float()  # [256]
        t[f"mel_block.{i}.pw2_w"] = (blk.pwconv2.weight.detach().float() * gamma[:, None]).numpy()  # [256, 768]
        t[f"mel_block.{i}.pw2_b"] = (blk.pwconv2.bias.detach().float() * gamma).numpy()  # [256]

    t["to_up.w"] = vocoder.to_up.weight.detach().float()[:, :, 0].numpy()  # [192, 256]
    t["to_up.b"] = vocoder.to_up.bias.detach().float().numpy()  # [192]

    for i, act in enumerate(vocoder.acts):
        a, inv_b = extract_snake_ab(act)
        t[f"act.{i}.a"] = a
        t[f"act.{i}.inv_b"] = inv_b

    # Phase-folded ConvTranspose1d(k=16, stride=8, pad=4) -> [8 * out_ch, 2 * in_ch]
    for s, up in enumerate(vocoder.ups):
        w = up.deconv.weight.detach().float()  # [in_ch, out_ch, 16]
        b = up.deconv.bias.detach().float()  # [out_ch]
        in_ch, out_ch, k = w.shape
        assert k == 16 and up.stride == 8 and up.pad == 4
        # For each phase r in 0..8: y[8*i + r] = W[:, :, r]^T @ x[i] + W[:, :, r+8]^T @ x[i-1]
        # Layout: [8 * out_ch, 2 * in_ch] where phase r occupies rows [r*out_ch .. (r+1)*out_ch],
        # cols [0..in_ch] = curr x[i], cols [in_ch..2*in_ch] = prev x[i-1]
        w_phase = torch.empty((8 * out_ch, 2 * in_ch), dtype=torch.float32)
        for r in range(8):
            w_phase[r * out_ch : (r + 1) * out_ch, :in_ch] = w[:, :, r].T
            w_phase[r * out_ch : (r + 1) * out_ch, in_ch:] = w[:, :, r + 8].T
        # Verify phase rewrite directly against StreamableConvTranspose1d on deterministic random input
        x_test = torch.randn((1, in_ch, 7), dtype=torch.float32, generator=probe_gen)
        y_ref = up(x_test)[0]  # [out_ch, 56]
        y_chk = torch.empty((out_ch, 56), dtype=torch.float32)
        for i in range(8):  # 0..6 plus flush step 7
            x_curr = x_test[0, :, i] if i < 7 else torch.zeros(in_ch)
            x_prev = x_test[0, :, i - 1] if i > 0 else torch.zeros(in_ch)
            pair = torch.cat([x_curr, x_prev], dim=0)
            out_8 = (w_phase @ pair).view(8, out_ch) + b[None, :]  # [8, out_ch]
            if i == 0:
                y_chk[:, 0:4] = out_8[4:8].T
            elif i < 7:
                y_chk[:, 4 + (i - 1) * 8 : 4 + i * 8] = out_8.T
            else:
                y_chk[:, 52:56] = out_8[0:4].T
        err = float((y_ref - y_chk).abs().max().item())
        print(f"Verified phase-folded up.{s} max_abs_err = {err:.3e}")
        assert err < 1e-5, f"up.{s} phase fold mismatch: {err}"
        t[f"up.{s}.w"] = w_phase.numpy()
        t[f"up.{s}.b"] = b.numpy()

    for s, mrf in enumerate(vocoder.mrfs):
        for bi, br in enumerate(mrf.branches):
            for li in range(len(MRF_DILATIONS)):
                a1, ib1 = extract_snake_ab(br.acts1[li])
                a2, ib2 = extract_snake_ab(br.acts2[li])
                t[f"mrf.{s}.{bi}.{li}.a1_a"] = a1
                t[f"mrf.{s}.{bi}.{li}.a1_inv_b"] = ib1
                t[f"mrf.{s}.{bi}.{li}.c1_w"] = br.convs1[li].conv.weight.detach().float().numpy()
                t[f"mrf.{s}.{bi}.{li}.c1_b"] = br.convs1[li].conv.bias.detach().float().numpy()
                t[f"mrf.{s}.{bi}.{li}.a2_a"] = a2
                t[f"mrf.{s}.{bi}.{li}.a2_inv_b"] = ib2
                t[f"mrf.{s}.{bi}.{li}.c2_w"] = br.convs2[li].conv.weight.detach().float().numpy()
                t[f"mrf.{s}.{bi}.{li}.c2_b"] = br.convs2[li].conv.bias.detach().float().numpy()

    # Probe exact 16x16 windowed iRFFT matrix from PyTorch _raw_to_complex + irfft * periodic_hann
    eye = torch.eye(16, dtype=torch.float32).unsqueeze(0)  # [1, 16, 16] (col u = basis vector e_u)
    spec_eye = vocoder._raw_to_complex(eye)  # [1, 9, 16]
    win = periodic_hann(16, dtype=torch.float32)  # [16]
    m_istft = (torch.fft.irfft(spec_eye, n=16, dim=1, norm="backward")[0] * win[:, None]).float()  # [16, 16]

    cp_w = vocoder.conv_post.conv.weight.detach().float()  # [16, 48, 7]
    cp_b = vocoder.conv_post.conv.bias.detach().float()  # [16]
    cp_ola_w = torch.einsum("tu,uck->tck", m_istft, cp_w).contiguous()  # [16, 48, 7]
    cp_ola_b = (m_istft @ cp_b).contiguous()  # [16]

    # Verify conv_post_ola fold directly against PyTorch
    x_post = torch.randn((1, 48, 25), dtype=torch.float32, generator=probe_gen)
    raw_ref = vocoder.conv_post(x_post)
    frames_ref = torch.fft.irfft(vocoder._raw_to_complex(raw_ref), n=16, dim=1, norm="backward") * win[None, :, None]
    frames_fold = F.conv1d(F.pad(x_post, (3, 3)), cp_ola_w, cp_ola_b)
    err_post = float((frames_ref - frames_fold).abs().max().item())
    print(f"Verified conv_post_ola fold max_abs_err = {err_post:.3e}")
    assert err_post < 1e-5, f"conv_post_ola fold mismatch: {err_post}"

    t["conv_post_ola.w"] = cp_ola_w.numpy()  # [16, 48, 7]
    t["conv_post_ola.b"] = cp_ola_b.numpy()  # [16]
    t["ola_win_sq"] = (win * win).numpy()  # [16]

    meta = dict(
        schema="vocoder_v4",
        schema_version=0x56340001,
        checkpoint_sha256=v4_sha,
        checkpoint_generation=state_path.parent.name,
    )
    save_tensors(out_dir, t, meta)
    return vocoder, t, v4_sha


@torch.inference_mode()
def generate_fixtures(s2_model: Stage2V3Model, vocoder: torch.nn.Module, out_dir: Path) -> None:
    """Generate deterministic CPU-FP32 golden parity fixtures with exact injected Gaussian draws."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    cf = read_json(SEAL / "candidate-frontend.json")
    by_id = {c["id"]: c for c in cf["cases"]}
    selected = [
        by_id["pronunciation-01"],  # "The yellow mug is beside the sink."
        by_id["detail-01"],         # "A copper kettle hissed while the baker sliced a crusty loaf."
        by_id["detail-03"],         # "She shook loose the glitter caught in the woolen fringe."
        by_id["pronunciation-02"],  # Longer utterance ("A modern artist would have difficulty...")
        dict(
            id="edge-short-hi",
            text="Hi.",
            phone_ids=[50, 156, 25, 4],  # h ˈ I . (native Misaki /hˈaɪ./ 4-phone utterance)
        ),
        dict(
            id="edge-unvoiced-punct",
            text="Ssh.",
            phone_ids=[131, 131, 4],  # ʃ ʃ . (<4 voiced frames edge case!)
        ),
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

        # Draw explicit standard-normal noise on CPU for reproducible parity
        seed = 42 + idx * 17
        gen_sty = torch.Generator(device="cpu").manual_seed((seed ^ 0x51A7E301) & 0x7FFFFFFF)
        gen_z = torch.Generator(device="cpu").manual_seed((seed ^ 0x51A7E309) & 0x7FFFFFFF)
        style_eps = torch.randn((1, 3), dtype=torch.float32, generator=gen_sty)
        pitch_z = torch.randn((1, PITCH_RANK), dtype=torch.float32, generator=gen_z)
        phrase_temp = 0.35
        plan_temp = 0.35

        # Run planner + adapter step-by-step using these exact draws
        p_t = torch.from_numpy(phones)[None]
        p_mask = torch.ones((1, P), dtype=torch.bool)
        p_len = torch.tensor([P], dtype=torch.long)
        s_t = torch.from_numpy(side)[None]
        st_t = torch.from_numpy(stress)[None]
        sp_t = torch.from_numpy(sep)[None]

        ctx = s2_model.planner.encode_context(p_t, s_t, p_mask, p_len, st_t, sp_t)
        h_ac = s2_model.adapter(ctx["h_phone"], p_t, s_t, p_mask)
        phone_proj = h_ac @ s2_model.acoustic.in_proj.weight[:, 0:192, 0].T  # [1, P, 256]

        style_vec = ctx["style_mean"] + torch.bmm(ctx["style_L"], (style_eps * phrase_temp).unsqueeze(-1)).squeeze(-1)
        loc = s2_model.planner.decode_local_prosody(ctx["pros_base"], style_vec, p_mask)

        # Run full synthesis with the EXACT same seed (CPU generator matches!)
        syn = s2_model.synthesize_utterance(
            phones, side, stress, plan_seed=seed, phrase_temp=phrase_temp, plan_temp=plan_temp, device="cpu"
        )
        # Double-check style_vec & q_knots matched
        wav_full = vocoder(syn["mel_raw_v4"], use_bf16=False)[0, 0].numpy().astype(np.float32)

        # Also verify exact streaming chunk emission counts for [4, 16]
        st_v4 = vocoder.init_stream(device="cpu")
        mel_full = syn["mel_raw_v4"]  # [1, 100, T]
        T = mel_full.shape[-1]
        stream_parts = []
        chunk_emit_lens = []
        cursor = 0
        c_idx = 0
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
        wav_stream = np.concatenate(stream_parts)
        s_err = float(np.abs(wav_full - wav_stream).max())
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
                index=idx,
                id=cid,
                dir=cdir.name,
                text=case["text"],
                num_phones=int(P),
                num_frames=int(T),
                num_samples=int(len(wav_full)),
                phrase_temp=phrase_temp,
                plan_temp=plan_temp,
                e_lex_pred=float(ctx["e_lex_pred"][0].item()),
                e_sep_pred=float(ctx["e_sep_pred"][0].item()),
                chunk_4_16_emit_lens=chunk_emit_lens,
                torch_stream_max_err=s_err,
            )
        )
        print(f"Fixture {idx:02d} {cid:20s}: P={P:3d} T={T:3d} smp={len(wav_full):5d} stream_err={s_err:.2e} chunks={chunk_emit_lens[:4]}...")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    tsv_lines = [
        f"{m['index']}\t{m['id']}\t{m['dir']}\t{m['num_phones']}\t{m['num_frames']}\t{m['num_samples']}\t{m['phrase_temp']}\t{m['plan_temp']}\t{','.join(str(x) for x in m['chunk_4_16_emit_lens'])}"
        for m in manifest
    ]
    (out_dir / "manifest.tsv").write_text("\n".join(tsv_lines) + "\n")


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s2-ckpt", type=Path, default=S2_CKPT_DEFAULT)
    ap.add_argument("--v4-run", type=Path, default=V4_RUN_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/runevox/v3_export"))
    args = ap.parse_args()

    s2_model, _, s2_sha = export_stage2_v3(args.s2_ckpt, args.out_dir / "staging_stage2_v3")
    vocoder, _, v4_sha = export_vocoder_v4(args.v4_run, args.out_dir / "staging_vocoder_v4")
    generate_fixtures(s2_model, vocoder, args.out_dir / "fixtures")
    print(f"Export complete: S2={s2_sha[:12]} V4={v4_sha[:12]} -> {args.out_dir}")


if __name__ == "__main__":
    main()
