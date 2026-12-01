"""Stage 1 Multi-Speaker Planner Training for RuneVox v8 (`PhonePlannerV8` + `s_plan` + `cond.plan_proj`).

Trains 100% in-RAM from `/scratch/runevox/datasets/multispeaker_44k/corpus_v8.pt` with:
- 70% core HiFi-TTS (10 speakers) / 30% curated HiFiTTS-2 donors (48 speakers), `hours^0.5` within each pool.
- Strictly held-out `8` HiFiTTS-2 `unseen_eval` speakers NEVER seen during training.
- Speaker-standardized phrase baseline `(mu_u, rmed_u)` using per-speaker calibration stats, so the
  planner predicts clean speaker-relative deviations while converting to shared physical coordinates
  for the acoustic trunk.
- Unit-Gaussian prior + `sigma=0.05` training jitter on `s_plan [16]` + meta-enrollment simulation
  during the final 25% of training (every 5th batch: start at s_plan=0, take 3 code-only inner steps
  on 4 support clips, update base on held-out clips from the same speaker!).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from research.runevox_v7.data import F0_KNOT_SCALE_ST, RMS_KNOT_SCALE
from research.runevox_v7.features import (
    SIDE_FEAT_DIM_V7,
    build_acoustic_knot_spans,
    extract_phone_side_features_v7,
    phone_classes_np,
)
from research.stage2_v3.features import (
    MAX_DURATION,
    build_frame_expansion_indices,
    interpolate_voicing_logits_to_frames,
    is_separator_phone,
    is_stress_phone,
)

from .model_v8 import RuneVoxV8Base, S_AC_DIM, S_PLAN_DIM


class MultiSpeakerCorpusV8:
    """Fast in-RAM view of `corpus_v8.pt` with 70/30 pool-balanced `hours^0.5` speaker sampling."""

    def __init__(self, cache_path: Path):
        self.blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        self.spk_stats: dict = self.blob["speaker_stats"]

        # Map all training speakers (core_train + donor_train) to contiguous IDs 0..M-1
        train_spks = sorted(
            {s for s, role in zip(self.blob["speakers"], self.blob["roles"], strict=True) if role != "unseen_eval"}
        )
        self.spk_to_id = {s: i for i, s in enumerate(train_spks)}
        self.id_to_spk = train_spks
        self.num_train_speakers = len(train_spks)

        self.core_spk_indices: dict[int, list[int]] = collections.defaultdict(list)
        self.donor_spk_indices: dict[int, list[int]] = collections.defaultdict(list)
        self.val_seen_indices: list[int] = []
        self.unseen_by_spk: dict[str, list[int]] = collections.defaultdict(list)

        for idx, (s, role, sp) in enumerate(
            zip(self.blob["speakers"], self.blob["roles"], self.blob["splits"], strict=True)
        ):
            if role == "unseen_eval":
                self.unseen_by_spk[s].append(idx)
                continue
            sid = self.spk_to_id[s]
            if sp == "train":
                if role == "core_train":
                    self.core_spk_indices[sid].append(idx)
                else:
                    self.donor_spk_indices[sid].append(idx)
            else:
                self.val_seen_indices.append(idx)

        # Build `hours^0.5` sampling weights within each pool (70% core / 30% donor)
        self.core_sids = sorted(self.core_spk_indices.keys())
        self.core_probs = np.array([math.sqrt(max(self.spk_stats[train_spks[s]]["hours"], 0.1)) for s in self.core_sids], dtype=np.float64)
        self.core_probs /= self.core_probs.sum()

        self.donor_sids = sorted(self.donor_spk_indices.keys())
        self.donor_probs = np.array([math.sqrt(max(self.spk_stats[train_spks[s]]["hours"], 0.1)) for s in self.donor_sids], dtype=np.float64)
        self.donor_probs /= self.donor_probs.sum()

    def sample_train_indices(self, batch_size: int, rng: np.random.Generator, core_ratio: float = 0.70) -> list[int]:
        out = []
        for _ in range(batch_size):
            if self.core_sids and (not self.donor_sids or rng.random() < core_ratio):
                sid = int(rng.choice(self.core_sids, p=self.core_probs))
                pool = self.core_spk_indices[sid]
            else:
                sid = int(rng.choice(self.donor_sids, p=self.donor_probs))
                pool = self.donor_spk_indices[sid]
            out.append(int(pool[int(rng.integers(0, len(pool)))]))
        return out

    def sample_same_speaker_pair(self, rng: np.random.Generator, n_sup: int = 4, n_qry: int = 4) -> tuple[list[int], list[int]]:
        """Sample disjoint support & query clips from the same training speaker for meta-enrollment simulation."""
        if self.core_sids and (not self.donor_sids or rng.random() < 0.5):
            sid = int(rng.choice(self.core_sids, p=self.core_probs))
            pool = self.core_spk_indices[sid]
        else:
            sid = int(rng.choice(self.donor_sids, p=self.donor_probs))
            pool = self.donor_spk_indices[sid]
        n = len(pool)
        if n >= n_sup + n_qry:
            picks = rng.choice(pool, size=n_sup + n_qry, replace=False).tolist()
            return picks[:n_sup], picks[n_sup : n_sup + n_qry]
        if n >= 2:
            perm = rng.permutation(pool).tolist()
            split = max(1, min(n - 1, int(round(n * n_sup / max(n_sup + n_qry, 1)))))
            return perm[:split], perm[split:]
        return list(pool), list(pool)

    def collate_planner_batch(
        self,
        indices: list[int],
        device: torch.device,
        rng: np.random.Generator | None = None,
        dur_noise_std: float = 0.04,
    ) -> dict:
        b_blob = self.blob
        B = len(indices)
        p_off = b_blob["phone_offsets"]
        f_off = b_blob["frame_offsets"]
        k_off = b_blob["knot_offsets"]

        ph_list, du_list, ac_idx_list, ac_dur_list = [], [], [], []
        for idx in indices:
            p0, p1 = int(p_off[idx]), int(p_off[idx + 1])
            ph = b_blob["phones_flat"][p0:p1].astype(np.int64)
            du = b_blob["durations_flat"][p0:p1].astype(np.int64)
            ac_i, st, en = build_acoustic_knot_spans(ph, du)
            ac_d = np.maximum(np.round(en - st).astype(np.int64), 1)
            ph_list.append(ph)
            du_list.append(du)
            ac_idx_list.append(ac_i)
            ac_dur_list.append(ac_d)

        P_max = max(len(x) for x in ph_list)
        N_max = max(len(x) for x in ac_idx_list)
        T_max = max(int(b_blob["frames"][idx]) for idx in indices)

        phones = np.zeros((B, P_max), dtype=np.int64)
        pclass = np.zeros((B, P_max), dtype=np.int64)
        side_22 = np.zeros((B, P_max, SIDE_FEAT_DIM_V7), dtype=np.float32)
        phone_mask = np.zeros((B, P_max), dtype=np.bool_)
        phone_lens = np.zeros((B,), dtype=np.int64)
        is_stress = np.zeros((B, P_max), dtype=np.bool_)
        is_sep = np.zeros((B, P_max), dtype=np.bool_)
        dur_gt = np.ones((B, P_max), dtype=np.int64)

        ac_idx = np.zeros((B, N_max), dtype=np.int64)
        ac_mask = np.zeros((B, N_max), dtype=np.bool_)
        ac_lens = np.zeros((B,), dtype=np.int64)
        ac_log_dur = np.zeros((B, N_max + 1), dtype=np.float32)
        kn_mask = np.zeros((B, N_max + 1), dtype=np.bool_)
        y_knots = np.zeros((B, N_max + 1, 4), dtype=np.float32)
        w_f0_knots = np.zeros((B, N_max + 1, 2), dtype=np.float32)

        frame_mask = np.zeros((B, T_max), dtype=np.bool_)
        ac_frame_idx = np.zeros((B, T_max), dtype=np.int64)
        ac_frame_u = np.zeros((B, T_max), dtype=np.float32)
        voiced_frame = np.zeros((B, T_max), dtype=np.float32)

        phrase_std = np.zeros((B, 2), dtype=np.float32)
        has_pitch = np.zeros((B,), dtype=np.bool_)
        spk_ids = np.zeros((B,), dtype=np.int64)

        inv_log64 = 1.0 / float(np.log(64.0))
        for b, idx in enumerate(indices):
            ph, du, ac_i, ac_d = ph_list[b], du_list[b], ac_idx_list[b], ac_dur_list[b]
            P, N, T = len(ph), len(ac_i), int(b_blob["frames"][idx])
            s_name = b_blob["speakers"][idx]
            spk_ids[b] = self.spk_to_id.get(s_name, 0)
            st = self.spk_stats[s_name]

            phones[b, :P] = ph
            pclass[b, :P] = phone_classes_np(ph)
            side_22[b, :P] = extract_phone_side_features_v7(ph)
            phone_mask[b, :P] = True
            phone_lens[b] = P
            is_stress[b, :P] = is_stress_phone(ph)
            is_sep[b, :P] = is_separator_phone(ph)
            dur_gt[b, :P] = np.clip(du, 1, MAX_DURATION)

            ac_idx[b, :N] = ac_i
            ac_mask[b, :N] = True
            ac_lens[b] = N
            kn_mask[b, : N + 1] = True

            ld = np.log(np.maximum(ac_d.astype(np.float32), 1.0)) * inv_log64
            if rng is not None and dur_noise_std > 0.0:
                ld = np.clip(ld + rng.normal(0.0, dur_noise_std, size=N).astype(np.float32), 0.0, 1.2)
            ac_log_dur[b, :N] = ld

            mu_u = float(b_blob["mu_u"][idx])
            rmed_u = float(b_blob["rmed_u"][idx])
            k0, k1 = int(k_off[idx]), int(k_off[idx + 1])
            kf = (b_blob["f0_knots_flat"][k0:k1].astype(np.float32) - mu_u) / F0_KNOT_SCALE_ST
            kr = (b_blob["rms_knots_flat"][k0:k1].astype(np.float32) - rmed_u) / RMS_KNOT_SCALE
            kw = b_blob["knot_w_flat"][k0:k1].astype(np.float32)

            y_knots[b, :N, 0] = kf[0 : 2 * N : 2]
            y_knots[b, :N, 1] = kf[1 : 2 * N : 2]
            y_knots[b, N, 0] = kf[2 * N]
            y_knots[b, N, 1] = kf[2 * N]
            y_knots[b, :N, 2] = kr[0 : 2 * N : 2]
            y_knots[b, :N, 3] = kr[1 : 2 * N : 2]
            y_knots[b, N, 2] = kr[2 * N]
            y_knots[b, N, 3] = kr[2 * N]
            w_f0_knots[b, :N, 0] = kw[0 : 2 * N : 2]
            w_f0_knots[b, :N, 1] = kw[1 : 2 * N : 2]
            w_f0_knots[b, N, 0] = kw[2 * N]

            f0, f1 = int(f_off[idx]), int(f_off[idx + 1])
            a_fidx, a_tim = build_frame_expansion_indices(ac_d)
            T_eff = min(T, len(a_fidx))
            ac_frame_idx[b, :T_eff] = a_fidx[:T_eff]
            ac_frame_u[b, :T_eff] = a_tim[:T_eff, 0]
            frame_mask[b, :T_eff] = True
            voiced_frame[b, :T_eff] = b_blob["voiced_flat"][f0 : f0 + T_eff].astype(np.float32)

            # Speaker-relative standardized phrase baseline targets!
            phrase_std[b, 0] = (mu_u - st["mu_mean"]) / max(st["mu_std"], 0.5)
            phrase_std[b, 1] = (rmed_u - st["rmed_mean"]) / max(st["rmed_std"], 0.1)
            has_pitch[b] = bool(b_blob["has_pitch"][idx])

        return dict(
            spk_ids=torch.from_numpy(spk_ids).to(device),
            phones=torch.from_numpy(phones).to(device),
            pclass=torch.from_numpy(pclass).to(device),
            side_feats_22=torch.from_numpy(side_22).to(device),
            phone_mask=torch.from_numpy(phone_mask).to(device),
            phone_lens=torch.from_numpy(phone_lens).to(device),
            is_stress=torch.from_numpy(is_stress).to(device),
            is_sep=torch.from_numpy(is_sep).to(device),
            dur_gt=torch.from_numpy(dur_gt).to(device),
            ac_idx=torch.from_numpy(ac_idx).to(device),
            ac_mask=torch.from_numpy(ac_mask).to(device),
            ac_lens=torch.from_numpy(ac_lens).to(device),
            ac_log_dur=torch.from_numpy(ac_log_dur).to(device),
            kn_mask=torch.from_numpy(kn_mask).to(device),
            y_knots=torch.from_numpy(y_knots).to(device),
            w_f0_knots=torch.from_numpy(w_f0_knots).to(device),
            frame_mask=torch.from_numpy(frame_mask).to(device),
            ac_frame_idx=torch.from_numpy(ac_frame_idx).to(device),
            ac_frame_u=torch.from_numpy(ac_frame_u).to(device),
            voiced_frame=torch.from_numpy(voiced_frame).to(device),
            phrase_std=torch.from_numpy(phrase_std).to(device),
            has_pitch=torch.from_numpy(has_pitch).to(device),
        )


def compute_planner_losses(
    model: RuneVoxV8Base,
    batch: dict,
    vc,
    s_plan: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    p = model.planner
    h_phone = p.encode_linguistic(batch["phones"], batch["pclass"], batch["side_feats_22"], batch["phone_mask"])
    db = p.forward_duration_and_baseline(
        h_phone, batch["phone_mask"], batch["phone_lens"], batch["is_stress"], batch["is_sep"], batch["side_feats_22"], vc
    )

    # 1. Duration categorical CE on non-stress phones
    valid_d = batch["phone_mask"] & (~batch["is_stress"])
    dur_tgt = (batch["dur_gt"] - 1).clamp(0, MAX_DURATION - 1)
    l_dur_ce = F.cross_entropy(db["dur_logits"].float()[valid_d], dur_tgt[valid_d])

    # 2. Group-budget L1 (lexical + separator excess frames)
    excess_gt = (batch["dur_gt"].float() - 1.0).clamp_min(0.0)
    lex_m = (valid_d & (~batch["is_sep"])).float()
    sep_m = (valid_d & batch["is_sep"]).float()
    e_lex_gt = (excess_gt * lex_m).sum(dim=1)
    e_sep_gt = (excess_gt * sep_m).sum(dim=1)
    l_budget = (
        F.smooth_l1_loss(db["e_lex_pred"] / lex_m.sum(dim=1).clamp_min(1.0), e_lex_gt / lex_m.sum(dim=1).clamp_min(1.0))
        + F.smooth_l1_loss(db["e_sep_pred"] / sep_m.sum(dim=1).clamp_min(1.0), e_sep_gt / sep_m.sum(dim=1).clamp_min(1.0))
    )

    # 3. 2D Cholesky phrase baseline NLL
    diff = batch["phrase_std"] - db["base_mean"]
    L = db["base_L"]
    # Solve L z = diff analytically for 2x2 lower-triangular L
    z0 = diff[:, 0] / L[:, 0, 0]
    z1 = (diff[:, 1] - L[:, 1, 0] * z0) / L[:, 1, 1]
    nll_b = 0.5 * (z0.square() + z1.square()) + torch.log(L[:, 0, 0]) + torch.log(L[:, 1, 1])
    hp = batch["has_pitch"].float()
    l_base = (nll_b * hp).sum() / hp.sum().clamp_min(1.0)

    # 4. Shared-boundary 3-knot voicing BCE at frame rate
    h_ac_seq = p.gather_acoustic_context(h_phone, batch["ac_idx"], batch["ac_mask"], batch["ac_lens"])
    v_logits = p.forward_voicing(h_ac_seq, batch["ac_log_dur"], batch["ac_mask"], vc)
    v_frame_logits = interpolate_voicing_logits_to_frames(
        v_logits, batch["ac_frame_idx"], batch["ac_frame_u"], batch["ac_mask"]
    )
    l_voice = F.binary_cross_entropy_with_logits(v_frame_logits[batch["frame_mask"]], batch["voiced_frame"][batch["frame_mask"]])

    # 5. ProsodyFlow OT-CFM velocity matching loss on shared knots
    B = h_phone.shape[0]
    dev = h_phone.device
    y1 = batch["y_knots"]
    y0 = torch.randn_like(y1)
    t_val = torch.rand((B,), device=dev, dtype=torch.float32)
    y_t = (1.0 - t_val[:, None, None]) * y0 + t_val[:, None, None] * y1
    u_tgt = y1 - y0
    v_pred = p.flow_velocity(y_t, t_val, h_ac_seq, batch["ac_log_dur"], batch["phrase_std"], batch["kn_mask"], vc)

    km = batch["kn_mask"].float()
    w_f0 = batch["w_f0_knots"].clamp(0.05, 1.0) * km[:, :, None]
    w_rms = km[:, :, None].expand(-1, -1, 2)
    l_flow_f0 = ((v_pred[:, :, 0:2] - u_tgt[:, :, 0:2]).square() * w_f0).sum() / w_f0.sum().clamp_min(1.0)
    l_flow_rms = ((v_pred[:, :, 2:4] - u_tgt[:, :, 2:4]).square() * w_rms).sum() / w_rms.sum().clamp_min(1.0)
    l_flow = l_flow_f0 + 0.5 * l_flow_rms

    # 6. Unit-Gaussian prior on s_plan
    l_prior = 0.01 * s_plan.square().mean() if s_plan is not None else torch.tensor(0.0, device=dev)

    total = l_dur_ce + 0.5 * l_budget + 0.25 * l_base + 1.5 * l_voice + 1.5 * l_flow + l_prior
    stats = dict(
        dur=float(l_dur_ce.item()),
        bgt=float(l_budget.item()),
        base=float(l_base.item()),
        voi=float(l_voice.item()),
        flow=float(l_flow.item()),
    )
    return total, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=Path("/scratch/runevox/datasets/multispeaker_44k/corpus_v8_v2.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/runevox/runevox_v8/planner_v8_v2"))
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=2_500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    corpus = MultiSpeakerCorpusV8(args.corpus)
    print(f"[planner-v8] loaded {corpus.num_train_speakers} train speakers (core={len(corpus.core_sids)}, donor={len(corpus.donor_sids)}, unseen={len(corpus.unseen_by_spk)})", flush=True)

    model = RuneVoxV8Base(num_train_speakers=corpus.num_train_speakers, planner_dropout=0.08, acoustic_dropout=0.05).to(dev)
    plan_params = (
        list(model.planner.parameters())
        + list(model.spk_plan_emb.parameters())
        + list(model.cond.plan_proj.parameters())
    )
    opt = torch.optim.AdamW(plan_params, lr=5e-4, betas=(0.9, 0.98), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=2e-5)

    meta_start = int(0.75 * args.steps)
    t0 = time.time()
    best_val = 1e9
    log_rows = []

    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        # Meta-enrollment simulation in final 25% of training (every 5th batch, Astra!)
        if step >= meta_start and step % 5 == 0:
            sup_idx, qry_idx = corpus.sample_same_speaker_pair(rng, n_sup=4, n_qry=4)
            sup_b = corpus.collate_planner_batch(sup_idx, dev, rng=rng, dur_noise_std=0.04)
            qry_b = corpus.collate_planner_batch(qry_idx, dev, rng=rng, dur_noise_std=0.04)
            s_code = torch.zeros((1, S_PLAN_DIM), device=dev, requires_grad=True)
            zero_ac = torch.zeros((1, S_AC_DIM), device=dev)
            # 3 fast inner code-only gradient steps from population mean
            for _ in range(3):
                vc_sup = model.cond(s_code.expand(len(sup_idx), -1), zero_ac.expand(len(sup_idx), -1))
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    l_sup, _ = compute_planner_losses(model, sup_b, vc_sup, s_plan=s_code)
                g_code = torch.autograd.grad(l_sup, s_code, create_graph=False)[0]
                s_code = (s_code - 0.15 * g_code).detach().requires_grad_(True)
            vc_qry = model.cond(s_code.detach().expand(len(qry_idx), -1), zero_ac.expand(len(qry_idx), -1))
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                loss, st = compute_planner_losses(model, qry_b, vc_qry, s_plan=s_code.detach())
        else:
            idxs = corpus.sample_train_indices(args.batch_size, rng, core_ratio=0.70)
            batch = corpus.collate_planner_batch(idxs, dev, rng=rng, dur_noise_std=0.04)
            vc, s_plan, _ = model.speaker_controls(batch["spk_ids"], noise_std=0.05)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                loss, st = compute_planner_losses(model, batch, vc, s_plan=s_plan)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(plan_params, 5.0)
        opt.step()
        sched.step()

        if step % 500 == 0 or step == 1:
            print(
                f"[planner-v8] step={step:5d}/{args.steps} ({step/max(time.time()-t0,1e-3):.1f} it/s) | "
                f"dur={st['dur']:.3f} bgt={st['bgt']:.3f} base={st['base']:.3f} voi={st['voi']:.3f} flow={st['flow']:.3f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            val_all = corpus.val_seen_indices
            if len(val_all) > 512:
                val_sample = [val_all[int(i)] for i in np.linspace(0, len(val_all) - 1, 512)]
            else:
                val_sample = list(val_all)
            agg = collections.defaultdict(list)
            with torch.inference_mode():
                for i in range(0, len(val_sample), 32):
                    vb = corpus.collate_planner_batch(val_sample[i : i + 32], dev, rng=None, dur_noise_std=0.0)
                    vc_v, s_v, _ = model.speaker_controls(vb["spk_ids"], noise_std=0.0)
                    tot_v, st_v = compute_planner_losses(model, vb, vc_v, s_plan=s_v)
                    agg["total"].append(float(tot_v.item()))
                    for k, v in st_v.items():
                        agg[k].append(v)
            metrics = {k: round(float(np.mean(v)), 4) for k, v in agg.items()}
            metrics["step"] = step
            metrics["elapsed_s"] = round(time.time() - t0, 1)
            log_rows.append(metrics)
            print(f"[planner-v8 EVAL @ {step}] {json.dumps(metrics)}", flush=True)
            if metrics["total"] < best_val:
                best_val = metrics["total"]
                torch.save(
                    dict(
                        step=step,
                        spk_to_id=corpus.spk_to_id,
                        speaker_stats=corpus.spk_stats,
                        planner=model.planner.state_dict(),
                        spk_plan_emb=model.spk_plan_emb.state_dict(),
                        plan_proj=model.cond.plan_proj.state_dict(),
                        metrics=metrics,
                    ),
                    args.out_dir / "planner_best.pt",
                )
            (args.out_dir / "eval_log.json").write_text(json.dumps(log_rows, indent=2) + "\n")

    print(f"[planner-v8] FINISHED in {(time.time()-t0)/60:.1f} min | best_val={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
