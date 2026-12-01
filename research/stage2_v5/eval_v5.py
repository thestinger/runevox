"""Stage 2 v5 full evaluator: OF/OK/OP/E2E qualification, W8A32 PTQ parity check, streaming parity, and A/B WAV rendering."""
import argparse
import copy
import json
from pathlib import Path

if __package__ != "research.stage2_v5":
    raise RuntimeError("Invoke via: research/stage2_v5/run.sh eval_v5 ...")

import numpy as np
import torch

from research.stage2_v3.data import Stage2V3Corpus
from research.stage2_v3.eval_pilot import (
    _gt_fricative_frame_mask,
    _load_gt_full_and_prefix,
    _match_rms,
    count_predicted_clock_sustained_quiet_tones,
    measure_popping_metrics,
)
from research.stage2_v3.features import (
    HOP_LENGTH,
    SAMPLE_RATE,
    extract_yin_f0_and_rms,
    unstandardize_for_v4,
)
from research.stage2_v3.train import configure_runtime, load_frozen_v4
from research.vocos_v4.audit import audit_corpus
from research.vocos_v4.data import SEAL, read_json
from research.vocos_v4.losses import MultiResSpectralLoss

from .model import DEFAULT_MAX_EXPANSION, Stage2V5Model, apply_w8_ptq_inplace, load_v5_checkpoint_verified


def load_v5_model(
    ckpt_path: Path, device: torch.device, w8_ptq: bool = False
) -> tuple[Stage2V5Model, dict, str]:
    st, ckpt_sha = load_v5_checkpoint_verified(ckpt_path)
    cfg = st["cfg"]
    m = Stage2V5Model(
        planner_arch=cfg["planner_arch"],
        planner_k_max=int(cfg["planner_k_max"]),
        adapter_k=int(cfg["adapter_k"]),
        acoustic_arch=cfg["acoustic_arch"],
        planner_dropout=0.0,
        acoustic_dropout=0.0,
        max_expansion=float(cfg.get("max_expansion", DEFAULT_MAX_EXPANSION)),
    ).to(device).eval()
    m.load_state_dict(st["ema"], strict=True)
    if w8_ptq:
        apply_w8_ptq_inplace(m)
    return m, cfg, ckpt_sha


@torch.inference_mode()
def evaluate_split(
    model: Stage2V5Model,
    vocoder: torch.nn.Module,
    corpus: Stage2V3Corpus,
    items: list,
    device: torch.device,
    save_wav_dir: Path | None = None,
) -> dict:
    rows = [json.loads(l) for l in (SEAL / "training-records.jsonl").read_bytes().splitlines()]
    rows_by_id = {r["id"]: r for r in rows}
    mr_stft = MultiResSpectralLoss().to(device)

    of_l1s, of_mrs, of_vcl, of_vcm, of_dts, of_dtv = [], [], [], [], [], []
    op_l1s = []
    gt_waves, of_waves, e2e_waves = [], [], []
    gt_f0_spans, e2e_f0_spans = [], []
    ref_v_masks = []
    exit_ks = []

    if save_wav_dir is not None:
        import wave
        save_wav_dir.mkdir(parents=True, exist_ok=True)

    for idx, u in enumerate(items):
        gt_full, gt_pref = _load_gt_full_and_prefix(u.id, rows_by_id)
        gt_waves.append(gt_pref)
        vf = u.voiced_frame.astype(np.bool_)
        ref_v_masks.append(vf)
        if vf.sum() >= 4:
            fv = u.f0_st_frame.astype(np.float32)[vf]
            gt_f0_spans.append(float(np.percentile(fv, 90) - np.percentile(fv, 10)))

        # OF (use the checkpoint's own prosody normalization stats for oracle conditioning)
        p_mean = model.phrase_mean.detach().cpu().numpy()
        p_std = np.maximum(model.phrase_std.detach().cpu().numpy(), 1e-4)
        rms_mean = float(model.local_rms_mean.item())
        rms_std = max(float(model.local_rms_std.item()), 1e-4)
        out_of = model.synthesize_utterance(
            u.phones, u.side_feats, u.is_stress,
            oracle_durations=u.durations,
            oracle_style_std=((u.phrase_raw.astype(np.float32) - p_mean) / p_std),
            oracle_voiced_frame=vf.astype(np.float32),
            oracle_f0_st_frame=u.f0_st_frame.astype(np.float32),
            oracle_rms_knots_std=((u.rms_knots_raw.astype(np.float32) - rms_mean) / rms_std),
            device=device,
        )
        m_gt_std = torch.from_numpy(u.mel_std.astype(np.float32))[None].to(device)
        of_l1s.append(float((out_of["y_std"] - m_gt_std).abs().mean().item()))
        m_raw = out_of["mel_raw_v4"]
        if vf.any():
            vm_t = torch.from_numpy(vf).to(device)
            of_vcl.append(float((m_raw[0, 1:36, :] - m_raw[0, :35, :]).abs().mean(dim=0)[vm_t].mean().item()))
            of_vcm.append(float((m_raw[0, 37:70, :] - m_raw[0, 36:69, :]).abs().mean(dim=0)[vm_t].mean().item()))
        of_dts.append(float((m_raw[0, :, 1:] - m_raw[0, :, :-1]).abs().mean().item()))
        vv = vf[1:] & vf[:-1]
        if vv.any():
            of_dtv.append(float((m_raw[0, :, 1:] - m_raw[0, :, :-1]).abs()[:, vv].mean().item()))

        w_of = vocoder(m_raw, use_bf16=False)[0, 0].cpu().numpy()[: len(gt_pref)]
        of_waves.append(w_of)
        l_mr, _, _, _ = mr_stft(
            torch.from_numpy(w_of)[None, None].to(device),
            torch.from_numpy(gt_pref)[None, None].to(device),
        )
        of_mrs.append(float(l_mr.item()))

        # OP
        out_op = model.synthesize_utterance(
            u.phones, u.side_feats, u.is_stress, plan_seed=42, oracle_durations=u.durations, device=device
        )
        op_l1s.append(float((out_op["y_std"] - m_gt_std).abs().mean().item()))

        # E2E
        out_e2e = model.synthesize_utterance(u.phones, u.side_feats, u.is_stress, plan_seed=42, device=device)
        exit_ks.append(float(out_e2e["exit_k"]))
        w_e2e = vocoder(out_e2e["mel_raw_v4"], use_bf16=False)[0, 0].cpu().numpy()
        e2e_waves.append(w_e2e)
        v_y, f0_y, _ = extract_yin_f0_and_rms(
            torch.from_numpy(w_e2e).to(device), n_frames=len(w_e2e) // HOP_LENGTH, device=device, repair=True
        )
        if v_y.sum() >= 4:
            e2e_f0_spans.append(float(np.percentile(f0_y[v_y], 90) - np.percentile(f0_y[v_y], 10)))

        if save_wav_dir is not None:
            pcm16 = np.clip(w_e2e * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(str(save_wav_dir / f"{idx:02d}_{u.id}_e2e.wav"), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(pcm16.tobytes())

    audit_of = audit_corpus(
        [(u.id, cw, gw) for u, cw, gw in zip(items, of_waves, gt_waves, strict=True)],
        gt_unit_waves=gt_waves,
    )["summary"]
    pop_of = measure_popping_metrics(of_waves, sample_rate=SAMPLE_RATE, device="cpu", ref_voiced_masks=ref_v_masks)
    pop_e2e = measure_popping_metrics(e2e_waves, sample_rate=SAMPLE_RATE, device="cpu", ref_voiced_masks=None)
    e2e_qt = count_predicted_clock_sustained_quiet_tones(e2e_waves, sample_rate=SAMPLE_RATE)

    return dict(
        n_items=len(items),
        size_report=model.size_report(),
        of_mel_l1=float(np.mean(of_l1s)),
        of_mr_stft_mel=float(np.mean(of_mrs)),
        of_vc_low=float(np.mean(of_vcl)),
        of_vc_mid=float(np.mean(of_vcm)),
        of_dt_all=float(np.mean(of_dts)),
        of_dt_voiced=float(np.mean(of_dtv)),
        op_mel_l1=float(np.mean(op_l1s)),
        harmonic_curvature=float(audit_of["harmonic_curvature"]["mean_weighted_err"]),
        quiet_6_11k_delta_db=float(audit_of["fft_2048"]["quiet"]["mean_band_6_11k_delta_db"]),
        confirmed_sustained_quiet_tones=int(audit_of["local_100ms"]["confirmed_sustained_quiet_tones"]),
        pred_clock_sustained_quiet_tones=int(e2e_qt),
        text_f0_span_ratio=float(np.median(e2e_f0_spans) / max(np.median(gt_f0_spans), 1e-4)),
        mean_exit_k=float(np.mean(exit_ks)),
        pop_of_mod=float(pop_of["pop_mod_ratio"]),
        pop_of_dip99=float(pop_of["pop_dip_p99_db"]),
        pop_e2e_mod=float(pop_e2e["pop_mod_ratio"]),
        pop_e2e_dip99=float(pop_e2e["pop_dip_p99_db"]),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, nargs="+", required=True)
    p.add_argument("--split", choices=("s2_cal", "s2_confirm", "continuity"), default="s2_cal")
    p.add_argument("--w8-ptq", action="store_true")
    p.add_argument("--both-fp32-w8", action="store_true")
    p.add_argument("--save-wavs", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--allow-in-sample", action="store_true", help="Explicitly allow scoring s2_cal/s2_confirm on full_train checkpoints")
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    configure_runtime()
    dev = torch.device(args.device)
    corpus = Stage2V3Corpus(full_train=False, device=args.device, verify_wav_hashes=False)
    items = dict(s2_cal=corpus.cal_items, s2_confirm=corpus.confirm_items, continuity=corpus.continuity_items)[args.split]
    vocoder, _ = load_frozen_v4(dev)
    modes = [False, True] if args.both_fp32_w8 else [bool(args.w8_ptq)]
    results = []
    for ckpt in args.ckpt:
        for w8 in modes:
            model, cfg, _ = load_v5_model(ckpt, dev, w8_ptq=w8)
            if cfg.get("full_train", False) and args.split in ("s2_cal", "s2_confirm") and not args.allow_in_sample:
                raise RuntimeError(
                    f"Refusing held-out scoring on split '{args.split}' for full_train checkpoint {ckpt} "
                    f"(use --split continuity or pass --allow-in-sample for diagnostics)"
                )
            wav_dir = None
            if args.save_wavs is not None and len(args.ckpt) == 1:
                wav_dir = (args.save_wavs / ("w8" if w8 else "fp32")) if args.both_fp32_w8 else args.save_wavs
            res = evaluate_split(
                model, vocoder, corpus, items, dev,
                save_wav_dir=wav_dir,
            )
            res["ckpt"] = str(ckpt)
            res["split"] = args.split
            res["w8_ptq"] = bool(w8)
            results.append(res)
            tag = "W8  " if w8 else "FP32"
            print(
                f"[{tag}] {ckpt.parent.name:18s} ({res['size_report']['w8a32_mb']:.2f}MB) | "
                f"OF={res['of_mel_l1']:.4f} mr={res['of_mr_stft_mel']:.4f} vcM={res['of_vc_mid']:.3f} "
                f"dt={res['of_dt_all']:.3f} dtV={res['of_dt_voiced']:.3f} OP={res['op_mel_l1']:.4f} "
                f"curv={res['harmonic_curvature']:.4f} q6={res['quiet_6_11k_delta_db']:+.2f}dB "
                f"span={res['text_f0_span_ratio']:.3f} qt={res['confirmed_sustained_quiet_tones']}/{res['pred_clock_sustained_quiet_tones']} "
                f"popMod={res['pop_of_mod']:.4f}/{res['pop_e2e_mod']:.4f}",
                flush=True,
            )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results if len(results) > 1 else results[0], indent=2))


if __name__ == "__main__":
    main()
