"""Rung 0 held-out diagnostic decomposition: GT PCM vs v4(GT mel) vs v4(S2_pilot OF) vs v4(S2_pilot E2E).

Quantifies the exact error share of (1) Vocos v4 mel-only reconstruction, (2) Stage 2 v5 GTA acoustic gap,
and (3) Planner prosody gap on the held-out `s2_cal` and `continuity` splits — strictly using the held-out
pilot checkpoint (`rungC_slim_pilot_52k/final.pt`) that NEVER saw `s2_cal`, `continuity`, or `s2_confirm`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__ != "research.runevox_v6":
    raise RuntimeError("Invoke via: ./research/runevox_v6/run.sh rung0_diag ...")

import numpy as np
import torch

from research.stage2_v3.data import Stage2V3Corpus
from research.stage2_v3.eval_pilot import (
    _load_gt_full_and_prefix,
    count_predicted_clock_sustained_quiet_tones,
    measure_popping_metrics,
)
from research.stage2_v3.features import HOP_LENGTH, SAMPLE_RATE, unstandardize_for_v4
from research.stage2_v3.train import configure_runtime, load_frozen_v4
from research.stage2_v5.eval_v5 import load_v5_model
from research.vocos_v4.audit import audit_corpus
from research.vocos_v4.data import SEAL
from research.vocos_v4.features import MEL_FLOOR, periodic_hann, slaney_mel_basis
from research.vocos_v4.losses import MultiResSpectralLoss


def _reextract_mel(wave: torch.Tensor, win: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Extract 100-bin log-mel on exact Vocos v4 lattice from 1D waveform."""
    w = wave.float()
    pad = (1024 - 256) // 2
    wp = torch.nn.functional.pad(w[None, None, :], (pad, pad), mode="reflect")[0, 0]
    sp = torch.stft(wp, 1024, hop_length=256, win_length=1024, window=win, center=False, return_complex=True)
    mag = torch.sqrt(sp.real.square() + sp.imag.square() + 1e-12)
    return torch.matmul(basis, mag).clamp_min(MEL_FLOOR).log()


@torch.inference_mode()
def run_rung0(pilot_ckpt: Path, split: str, out_json: Path | None, device_str: str = "cuda:0"):
    configure_runtime()
    dev = torch.device(device_str)
    corpus = Stage2V3Corpus(full_train=False, device=device_str, verify_wav_hashes=False)
    items = corpus.cal_items if split == "s2_cal" else corpus.continuity_items
    vocoder, _ = load_frozen_v4(dev)
    s2, cfg, _ = load_v5_model(pilot_ckpt, dev, w8_ptq=False)
    assert not bool(cfg.get("full_train", False)), "Rung 0 must use a held-out pilot checkpoint (full_train=False)"

    rows = [json.loads(l) for l in (SEAL / "training-records.jsonl").read_bytes().splitlines()]
    rows_by_id = {r["id"]: r for r in rows}
    mr_stft = MultiResSpectralLoss().to(dev)
    win1024 = periodic_hann(1024, dtype=torch.float32).to(dev)
    basis100 = slaney_mel_basis(n_fft=1024, n_mels=100).to(dev)

    p_mean = s2.phrase_mean.detach().cpu().numpy()
    p_std = np.maximum(s2.phrase_std.detach().cpu().numpy(), 1e-4)
    rms_mean = float(s2.local_rms_mean.item())
    rms_std = max(float(s2.local_rms_std.item()), 1e-4)

    gt_waves, v4_gt_waves, v4_of_waves, v4_op_waves, v4_e2e_waves = [], [], [], [], []
    ref_v_masks = []
    stats = {k: dict(mr=[], lin=[], mel_l1=[], vc_mid=[], pre_onset_db=[]) for k in ("gt_pcm", "v4_gt_mel", "v4_s2_of", "v4_s2_op")}

    for u in items:
        _, gt_pref = _load_gt_full_and_prefix(u.id, rows_by_id)
        gt_waves.append(gt_pref)
        vf = u.voiced_frame.astype(np.bool_)
        ref_v_masks.append(vf)
        gt_t = torch.from_numpy(gt_pref).to(dev)
        mel_gt_re = _reextract_mel(gt_t, win1024, basis100)  # [100, T']

        # 1. v4(GT mel)
        m_gt_raw = unstandardize_for_v4(torch.from_numpy(u.mel_std.astype(np.float32))[None].to(dev))
        w_v4_gt = vocoder(m_gt_raw, use_bf16=False)[0, 0].cpu().numpy()[: len(gt_pref)]
        v4_gt_waves.append(w_v4_gt)

        # 2. v4(S2_pilot OF)
        out_of = s2.synthesize_utterance(
            u.phones, u.side_feats, u.is_stress,
            oracle_durations=u.durations,
            oracle_style_std=((u.phrase_raw.astype(np.float32) - p_mean) / p_std),
            oracle_voiced_frame=vf.astype(np.float32),
            oracle_f0_st_frame=u.f0_st_frame.astype(np.float32),
            oracle_rms_knots_std=((u.rms_knots_raw.astype(np.float32) - rms_mean) / rms_std),
            device=dev,
        )
        w_v4_of = vocoder(out_of["mel_raw_v4"], use_bf16=False)[0, 0].cpu().numpy()[: len(gt_pref)]
        v4_of_waves.append(w_v4_of)

        # 3. v4(S2_pilot OP: oracle durations, predicted prosody)
        out_op = s2.synthesize_utterance(
            u.phones, u.side_feats, u.is_stress, plan_seed=42, oracle_durations=u.durations, device=dev
        )
        w_v4_op = vocoder(out_op["mel_raw_v4"], use_bf16=False)[0, 0].cpu().numpy()[: len(gt_pref)]
        v4_op_waves.append(w_v4_op)

        # 4. v4(S2_pilot E2E)
        out_e2e = s2.synthesize_utterance(u.phones, u.side_feats, u.is_stress, plan_seed=42, device=dev)
        w_v4_e2e = vocoder(out_e2e["mel_raw_v4"], use_bf16=False)[0, 0].cpu().numpy()
        v4_e2e_waves.append(w_v4_e2e)

        for tag, wav_np in (("gt_pcm", gt_pref), ("v4_gt_mel", w_v4_gt), ("v4_s2_of", w_v4_of), ("v4_s2_op", w_v4_op)):
            wt = torch.from_numpy(wav_np).to(dev)
            l_mr, l_lin, _, _ = mr_stft(wt[None, None], gt_t[None, None])
            m_re = _reextract_mel(wt, win1024, basis100)
            t_min = min(m_re.shape[-1], mel_gt_re.shape[-1], len(vf))
            stats[tag]["mr"].append(float(l_mr.item()))
            stats[tag]["lin"].append(float(l_lin.item()))
            stats[tag]["mel_l1"].append(float((m_re[:, :t_min] - mel_gt_re[:, :t_min]).abs().mean().item()))
            vm = torch.from_numpy(vf[:t_min]).to(dev)
            if vm.any():
                vc = float((m_re[37:70, :t_min] - m_re[36:69, :t_min]).abs().mean(dim=0)[vm].mean().item())
                stats[tag]["vc_mid"].append(vc)

    results = {}
    for tag, waves in (("gt_pcm", gt_waves), ("v4_gt_mel", v4_gt_waves), ("v4_s2_of", v4_of_waves), ("v4_s2_op", v4_op_waves)):
        aud = audit_corpus(
            [(u.id, cw, gw) for u, cw, gw in zip(items, waves, gt_waves, strict=True)],
            gt_unit_waves=gt_waves,
        )["summary"]
        pop = measure_popping_metrics(waves, sample_rate=SAMPLE_RATE, device="cpu", ref_voiced_masks=ref_v_masks)
        results[tag] = dict(
            mr_mel=round(float(np.mean(stats[tag]["mr"])), 4),
            lin_stft=round(float(np.mean(stats[tag]["lin"])), 4),
            re_mel_l1=round(float(np.mean(stats[tag]["mel_l1"])), 4),
            vc_mid=round(float(np.mean(stats[tag]["vc_mid"])), 4),
            curv=round(float(aud["harmonic_curvature"]["mean_weighted_err"]), 4),
            q6_db=round(float(aud["fft_2048"]["quiet"]["mean_band_6_11k_delta_db"]), 2),
            qt=int(aud["local_100ms"]["confirmed_sustained_quiet_tones"]),
            pop_mod=round(float(pop["pop_mod_ratio"]), 4),
        )
    e2e_qt = count_predicted_clock_sustained_quiet_tones(v4_e2e_waves, sample_rate=SAMPLE_RATE)
    pop_e2e = measure_popping_metrics(v4_e2e_waves, sample_rate=SAMPLE_RATE, device="cpu", ref_voiced_masks=None)
    results["v4_s2_e2e"] = dict(qt_pred=int(e2e_qt), pop_mod=round(float(pop_e2e["pop_mod_ratio"]), 4))

    print(f"=== RUNG 0 HELD-OUT DIAGNOSTIC CEILINGS ({split}, n={len(items)}) ===")
    for k in ("gt_pcm", "v4_gt_mel", "v4_s2_of", "v4_s2_op"):
        r = results[k]
        print(
            f"  {k:10s} | mr_mel={r['mr_mel']:.4f} lin={r['lin_stft']:.4f} re_mel_l1={r['re_mel_l1']:.4f} "
            f"vcM={r['vc_mid']:.4f} curv={r['curv']:.4f} q6={r['q6_db']:+.2f}dB qt={r['qt']} pop={r['pop_mod']:.4f}"
        )
    print(f"  {'v4_s2_e2e':10s} | qt_pred={results['v4_s2_e2e']['qt_pred']} pop={results['v4_s2_e2e']['pop_mod']:.4f}")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-ckpt", type=Path, default=Path("/scratch/runevox/stage2_v5/rungC_slim_pilot_52k/final.pt"))
    p.add_argument("--split", choices=("s2_cal", "continuity"), default="continuity")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()
    run_rung0(args.pilot_ckpt, args.split, args.out_json, args.device)


if __name__ == "__main__":
    main()
