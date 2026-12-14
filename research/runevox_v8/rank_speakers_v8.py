"""Ranks all trained speakers in a RuneVox v8 QAT checkpoint by W8A8 validation acoustics."""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from research.runevox_v7.features import extract_phone_side_features_v7, phone_classes_np
from research.runevox_v8.losses44k import (
    HighBandEnvelopeLoss44k,
    MEL_FLOOR,
    MultiResSpectralLoss44k,
    QuietRegionLoss44k,
    YINAlignedHarmonicCurvatureLoss44k,
    periodic_hann,
    slaney_mel_basis_44k,
)
from research.runevox_v8.model_v8 import RuneVoxV8Base
from research.runevox_v8.qat_v8 import apply_w8_ptq_folded_v8_inplace, strip_qat_wrappers_sd
from research.runevox_v8.source44k import HOP_LENGTH_44K
from research.runevox_v8.train_unified_v8 import MultiSpeakerCorpusV8
from research.stage2_v3.features import build_frame_expansion_indices


def parse_vctk_speaker_info(path: Path) -> dict[str, dict]:
    info: dict[str, dict] = {}
    if not path.exists():
        return info
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        spk_id, age, gender, accent = parts[0], parts[1], parts[2], parts[3]
        region = " ".join(parts[4:]) if len(parts) > 4 else ""
        info[f"vctk_{spk_id}"] = dict(age=age, gender=gender, accent=accent, region=region)
    return info


@torch.inference_mode()
def main() -> None:
    scratch = Path(os.environ.get("RUNEVOX_SCRATCH", "/scratch/runevox"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=scratch / "runevox_v8/base_v8_v5_qat/base_v8_qat_best.pt")
    ap.add_argument("--corpus", type=Path, default=scratch / "datasets/studio_44k_v85/corpus_v8_v3.pt")
    ap.add_argument("--speaker-info", type=Path, default=scratch / "datasets/vctk_092/speaker-info.txt")
    ap.add_argument("--out-json", type=Path, default=scratch / "runevox_v8/voice_roster_v85/vctk_101_ranked.json")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    spk_info = parse_vctk_speaker_info(args.speaker_info)
    corpus = MultiSpeakerCorpusV8(args.corpus)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if ck.get("spk_to_id") != corpus.spk_to_id:
        raise ValueError("Checkpoint spk_to_id does not match corpus spk_to_id")
    model = RuneVoxV8Base(
        num_train_speakers=len(ck["spk_to_id"]),
        planner_dropout=0.0,
        acoustic_dropout=0.0,
    ).to(dev).eval()
    model.load_state_dict(strip_qat_wrappers_sd(ck["ema"]), strict=True)
    n_w8 = apply_w8_ptq_folded_v8_inplace(model)
    print(f"Loaded v8 QAT checkpoint on {dev} with {n_w8} W8A8 tensors", flush=True)

    mr_loss = MultiResSpectralLoss44k().to(dev)
    hf_env = HighBandEnvelopeLoss44k().to(dev)
    quiet_l = QuietRegionLoss44k().to(dev)
    curv_l = YINAlignedHarmonicCurvatureLoss44k().to(dev)
    win2048 = periodic_hann(2048, dtype=torch.float32).to(dev)
    basis128 = slaney_mel_basis_44k(2048, 128).to(dev)
    pad2048 = (2048 - HOP_LENGTH_44K) // 2

    b_blob = corpus.blob
    by_spk: dict[str, list[int]] = collections.defaultdict(list)
    for idx in corpus.val_seen_indices:
        by_spk[b_blob["speakers"][idx]].append(idx)

    train_frames_by_spk: dict[str, int] = collections.defaultdict(int)
    train_utts_by_spk: dict[str, int] = collections.defaultdict(int)
    all_bw_by_spk: dict[str, list[float]] = collections.defaultdict(list)
    for idx in range(len(b_blob["speakers"])):
        s = b_blob["speakers"][idx]
        if b_blob["splits"][idx] == "train":
            train_frames_by_spk[s] += int(b_blob["frames"][idx])
            train_utts_by_spk[s] += 1
            all_bw_by_spk[s].append(float(b_blob["bw_khz"][idx]))

    p_off, f_off = b_blob["phone_offsets"], b_blob["frame_offsets"]
    start_frames = b_blob.get("start_frames")

    results: list[dict] = []
    trained_spks = sorted(ck["trained_ac_speakers"])
    for s_name in trained_spks:
        items = by_spk.get(s_name, [])
        if not items:
            continue
        items_sorted = sorted(items, key=lambda i: int(b_blob["frames"][i]))
        if len(items_sorted) <= 6:
            pick = items_sorted
        else:
            pick = [items_sorted[int(round(j * (len(items_sorted) - 1) / 5))] for j in range(6)]

        sid = torch.tensor([corpus.spk_to_id[s_name]], device=dev, dtype=torch.long)
        vc, _, _ = model.speaker_controls(sid, noise_std=0.0)

        mels, mrs, henvs, quiets, curvs = [], [], [], [], []
        for k, idx in enumerate(pick):
            T = int(b_blob["frames"][idx])
            sf0 = int(start_frames[idx]) if start_frames is not None else 0
            gt, _ = sf.read(
                b_blob["wav_paths"][idx],
                start=sf0 * HOP_LENGTH_44K,
                frames=T * HOP_LENGTH_44K,
                dtype="float32",
            )
            if gt.ndim > 1:
                gt = gt.mean(axis=1)
            p0, p1 = int(p_off[idx]), int(p_off[idx + 1])
            f0, f1 = int(f_off[idx]), int(f_off[idx + 1])
            ph = b_blob["phones_flat"][p0:p1].astype(np.int64)
            du = b_blob["durations_flat"][p0:p1].astype(np.int64)
            p_idx, tim = build_frame_expansion_indices(du)

            ph_t = torch.from_numpy(ph)[None].to(dev)
            pc_t = torch.from_numpy(phone_classes_np(ph))[None].to(dev)
            s22_t = torch.from_numpy(extract_phone_side_features_v7(ph))[None].to(dev)
            pm_t = torch.ones((1, len(ph)), dtype=torch.bool, device=dev)
            h_phone = model.planner.encode_linguistic(ph_t, pc_t, s22_t, pm_t)
            h_ac = model.adapter(h_phone, ph_t, s22_t, pm_t, vc)
            h_exp = torch.gather(
                h_ac, 1, torch.from_numpy(p_idx[:T])[None, :, None].to(dev).expand(1, T, model.adapter.out_dim)
            )
            f0_t = torch.from_numpy(b_blob["f0_st_flat"][f0:f1].astype(np.float32))[None].to(dev)
            v_t = torch.from_numpy(b_blob["voiced_flat"][f0:f1].astype(np.float32))[None].to(dev)
            r_t = torch.from_numpy(b_blob["log_rms_flat"][f0:f1].astype(np.float32))[None].to(dev)
            pros, f0_hz = model.shared_physical_prosody_features(v_t, f0_t, r_t)
            tim_t = torch.from_numpy(tim[:T])[None].to(dev)
            frame_in = torch.cat([h_exp, pros.to(h_exp.dtype), tim_t.to(h_exp.dtype)], dim=-1).transpose(1, 2).contiguous()
            frame_in = model.shift_frame_input_lookahead(frame_in)
            z, _ = model.trunk(frame_in, vc, states=None)
            pred_b = model.head.forward_conditioned(z, f0_hz, v_t, [200 + k], vc, return_gains=False)
            pred = pred_b[0, 0].float()
            gt_t = torch.from_numpy(gt[: pred.numel()]).to(dev)
            pred = pred[: gt_t.numel()]

            lm, _ = mr_loss(pred[None, None], gt_t[None, None])
            mrs.append(float(lm.item()))
            henvs.append(float(hf_env(pred[None, None], gt_t[None, None]).item()))
            quiets.append(float(quiet_l(pred[None, None], gt_t[None, None]).item()))
            curvs.append(float(curv_l(pred[None, None], gt_t[None, None], f0_hz, v_t).item()))

            sp_g = torch.stft(
                F.pad(gt_t[None, None], (pad2048, pad2048), mode="reflect")[0, 0],
                2048, HOP_LENGTH_44K, 2048, win2048, center=False, return_complex=True,
            )
            sp_p = torch.stft(
                F.pad(pred[None, None], (pad2048, pad2048), mode="reflect")[0, 0],
                2048, HOP_LENGTH_44K, 2048, win2048, center=False, return_complex=True,
            )
            mg = torch.matmul(basis128, sp_g.abs()).clamp_min(MEL_FLOOR).log()
            mp = torch.matmul(basis128, sp_p.abs()).clamp_min(MEL_FLOOR).log()
            mels.append(float((mp - mg).abs().mean().item()))

        st = ck["speaker_stats"][s_name]
        meta = spk_info.get(s_name, {})
        tr_min = (train_frames_by_spk[s_name] * HOP_LENGTH_44K / 44100.0) / 60.0
        results.append(
            dict(
                speaker=s_name,
                is_vctk=s_name.startswith("vctk_"),
                n_val_eval=len(pick),
                n_val_total=len(items),
                n_train=train_utts_by_spk[s_name],
                train_min=round(tr_min, 2),
                f0_med_hz=round(float(st["f0_med_hz"]), 1),
                mu_std=round(float(st["mu_std"]), 2),
                bw_khz_med=round(float(np.median(all_bw_by_spk[s_name])), 2) if all_bw_by_spk[s_name] else 0.0,
                mel128_l1=round(float(np.mean(mels)), 4),
                mr_mel=round(float(np.mean(mrs)), 4),
                hf_env=round(float(np.mean(henvs)), 4),
                quiet=round(float(np.mean(quiets)), 4),
                curv=round(float(np.mean(curvs)), 4),
                gender=meta.get("gender", ""),
                age=meta.get("age", ""),
                accent=meta.get("accent", ""),
                region=meta.get("region", ""),
            )
        )

    results.sort(key=lambda r: r["mel128_l1"])
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    elapsed = time.time() - t0
    print(f"Evaluated {len(results)} speakers in {elapsed:.1f}s -> {args.out_json}\n")

    print("=== REFERENCE: Hi-Fi TTS Core Speakers (W8A8 val) ===")
    for r in [x for x in results if not x["is_vctk"]]:
        print(
            f"  {r['speaker']:10s} mel={r['mel128_l1']:.4f} mr={r['mr_mel']:.4f} "
            f"hf={r['hf_env']:.4f} qt={r['quiet']:.4f} curv={r['curv']:.4f} "
            f"f0={r['f0_med_hz']:5.1f}Hz min={r['train_min']:6.1f} n_val={r['n_val_eval']}"
        )

    vctk = [x for x in results if x["is_vctk"]]
    print(f"\n=== TOP 30 VCTK (out of {len(vctk)}) by W8A8 val mel128_l1 ===")
    for i, r in enumerate(vctk[:30], 1):
        print(
            f"  {i:2d}. {r['speaker']:10s} {r['gender']:1s} age={r['age']:2s} {r['accent']:14s} "
            f"({r['region'][:20]:20s}) mel={r['mel128_l1']:.4f} mr={r['mr_mel']:.4f} "
            f"hf={r['hf_env']:.4f} qt={r['quiet']:.4f} f0={r['f0_med_hz']:5.1f}Hz min={r['train_min']:5.1f} bw={r['bw_khz_med']:.1f}k"
        )


if __name__ == "__main__":
    main()
