"""Stage 2 v5 deterministic trainer supporting Rung A (planner ablations), Rung B (acoustic G0 bake-off), and Rung C (full G1+G2)."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

if __package__ != "research.stage2_v5":
    raise RuntimeError("Invoke via: research/stage2_v5/run.sh train ...")

import numpy as np
import torch
import torch.nn.functional as F

from research.stage2_v3.data import Stage2V3Corpus
from research.stage2_v3.features import (
    COMB_ST_MAX,
    COMB_ST_MIN,
    F0_REF_HZ,
    HOP_LENGTH,
    allocate_group_bounded_durations,
    close_1frame_voicing_gaps_np,
    derive_half_phone_voicing_mask_batch,
    interpolate_f0_knots_continuous_batch,
    interpolate_rms_knots_continuous_batch,
    interpolate_voicing_logits_to_frames,
    rescale_pitch_contour_to_frames,
    unstandardize_for_v4,
)
from research.stage2_v3.train import configure_runtime, load_frozen_v4, lr_multiplier
from research.vocos_v4.data import ROOT, load_wav_pcm16, read_json, SEAL
from research.vocos_v4.discriminators import VocosV4Discriminators
from research.vocos_v4.losses import MultiResSpectralLoss, sample_pair_aug

from .losses import (
    YINAlignedHarmonicCurvatureLoss,
    acoustic_mel_loss_v5,
    bounded_duration_loss,
    continuous_voicing_bce_loss,
    factor_gaussian_pitch_nll_and_posterior_v5,
    log_rms_envelope_loss,
    phrase_style_gaussian_nll,
    ponder_kl_loss,
    rms_knots_loss,
    stage2_fm_loss,
    stage2_hinge_d_loss,
    stage2_hinge_g_loss,
)
from .model import DEFAULT_MAX_EXPANSION, ModelEMA, Stage2V5Model, load_v5_checkpoint_verified


def make_smooth_f0_jitter(
    B: int, T: int, sigma_st: float, device: torch.device, corr_frames: int = 11
) -> torch.Tensor:
    """Smooth low-passed F0 wander + small per-utterance offset (matches knot-interpolated planner F0 error)."""
    if sigma_st <= 0.0:
        return torch.zeros((B, T), device=device, dtype=torch.float32)
    raw = torch.randn((B, 1, T), device=device, dtype=torch.float32)
    k = corr_frames if corr_frames % 2 == 1 else corr_frames + 1
    ker = torch.hann_window(k, periodic=False, device=device, dtype=torch.float32)
    ker = (ker / ker.norm()).view(1, 1, k)
    smooth = F.conv1d(F.pad(raw, (k // 2, k // 2), mode="reflect"), ker).squeeze(1)
    utt_off = torch.randn((B, 1), device=device, dtype=torch.float32) * (0.5 * sigma_st)
    return 0.85 * sigma_st * smooth + utt_off


class Stage2V5Trainer:
    def __init__(self, prosody_stats: dict, cfg: dict, device: str = "cuda:0"):
        self.cfg = dict(cfg)
        self.mode = cfg["mode"]
        self.device = torch.device(device)

        seed = int(cfg["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.np_rng = np.random.default_rng(seed)
        self.wave_np_rng = np.random.default_rng(seed ^ 0xA574C301)

        self.model = Stage2V5Model(
            planner_arch=cfg["planner_arch"],
            planner_k_max=int(cfg["planner_k_max"]),
            adapter_k=int(cfg["adapter_k"]),
            acoustic_arch=cfg["acoustic_arch"],
            planner_dropout=0.10 if self.mode == "planner" else 0.0,
            acoustic_dropout=0.05 if self.mode == "acoustic" else 0.0,
            max_expansion=float(cfg.get("max_expansion", DEFAULT_MAX_EXPANSION)),
        ).to(self.device)
        self.model.set_prosody_stats(prosody_stats)

        if self.mode == "planner":
            for p in self.model.adapter.parameters():
                p.requires_grad_(False)
            for p in self.model.acoustic.parameters():
                p.requires_grad_(False)
            self.model.adapter.eval()
            self.model.acoustic.eval()
        else:
            if cfg.get("planner_ckpt"):
                self._load_frozen_planner(Path(cfg["planner_ckpt"]))
            for p in self.model.planner.parameters():
                p.requires_grad_(False)
            self.model.planner.eval()

        self.ema = ModelEMA(self.model, decay=float(cfg["ema_decay"]))

        # Parameter groups: high WD applies ONLY to 2D+ encoder/projection matrices, never norms/emb/bias/gates/heads
        phrase_p, decay_p, nodecay_p = [], [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if (
                p.ndim < 2
                or "emb" in name
                or "norm" in name
                or "bias" in name
                or "gate" in name
                or "film" in name
                or "reinj" in name
                or "depth_logits" in name
                or "attnres" in name
                or "halt_" in name
                or "dwconv" in name
            ):
                nodecay_p.append(p)
            elif "phrase_budget_head" in name:
                phrase_p.append(p)
            else:
                decay_p.append(p)
        pgs = []
        if phrase_p:
            pgs.append({"params": phrase_p, "weight_decay": float(cfg["phrase_wd"])})
        if decay_p:
            pgs.append({"params": decay_p, "weight_decay": float(cfg["wd"])})
        if nodecay_p:
            pgs.append({"params": nodecay_p, "weight_decay": 0.0})
        self.opt = torch.optim.AdamW(pgs, lr=float(cfg["lr"]), betas=(0.9, 0.98), eps=1e-8)

        self.step = 0
        self.d_steps = 0
        self.best_planner_score = float("inf")

        self.vocoder = None
        self.mr_stft = None
        self.harm_curv = None
        self.disc = None
        self.opt_d = None
        self._pcm_rows = None
        if self.mode == "acoustic" and int(cfg["total_steps"]) > int(cfg["g1_start"]):
            with torch.random.fork_rng(devices=[]):
                self.vocoder, _ = load_frozen_v4(self.device)
                self.mr_stft = MultiResSpectralLoss().to(self.device)
                self.harm_curv = YINAlignedHarmonicCurvatureLoss().to(self.device)
                if int(cfg["total_steps"]) > int(cfg["g2_start"]):
                    self.disc = VocosV4Discriminators().to(self.device)
                    self.opt_d = torch.optim.AdamW(
                        self.disc.parameters(), lr=float(cfg["d_lr"]), betas=(0.8, 0.99), weight_decay=0.0, eps=1e-8
                    )
            if cfg.get("curv_ref", "v4") == "pcm":
                rows = [json.loads(l) for l in (SEAL / "training-records.jsonl").read_bytes().splitlines()]
                self._pcm_rows = {r["id"]: r for r in rows}

    def _load_frozen_planner(self, ckpt_path: Path):
        st, _ = load_v5_checkpoint_verified(ckpt_path)
        src_full = bool(st["cfg"].get("full_train", False))
        if src_full != bool(self.cfg["full_train"]):
            raise ValueError(
                f"Refusing cross-split planner load: {ckpt_path} has full_train={src_full} "
                f"but current run has full_train={self.cfg['full_train']}"
            )
        ema_sd = st["ema"]
        p_sd = {k[len("planner.") :]: v for k, v in ema_sd.items() if k.startswith("planner.")}
        self.model.planner.load_state_dict(p_sd, strict=True)
        for p in self.model.planner.parameters():
            p.requires_grad_(False)
        self.model.planner.eval()

    def _apply_lr(self, step_idx: int) -> tuple[float, float]:
        mult = lr_multiplier(step_idx, int(self.cfg["warmup_steps"]), int(self.cfg["total_steps"]), float(self.cfg["min_lr_ratio"]))
        lr_g = float(self.cfg["lr"]) * mult
        for pg in self.opt.param_groups:
            pg["lr"] = lr_g
        lr_d = 0.0
        if self.opt_d is not None and step_idx >= int(self.cfg["g2_start"]):
            g2_prog = min(1.0, float(step_idx - int(self.cfg["g2_start"])) / float(max(1, int(self.cfg["total_steps"]) - int(self.cfg["g2_start"]))))
            lr_d = float(self.cfg["d_lr"]) * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * g2_prog)))
            for pg in self.opt_d.param_groups:
                pg["lr"] = lr_d
        return lr_g, lr_d

    def _planner_loss_for_exit(self, ctx: dict, batch: dict, use_pred_phr: torch.Tensor) -> tuple[torch.Tensor, dict]:
        style_in = torch.where(use_pred_phr[:, None], ctx["style_mean"].detach(), batch["phrase_std"])
        loc = self.model.planner.decode_local_prosody(ctx["pros_base"], style_in, batch["phone_mask"])
        l_dur, dur_stats = bounded_duration_loss(
            ctx["dur_logits"], ctx["exp_dur"], ctx["e_lex_pred"], ctx["e_sep_pred"],
            batch["dur_gt"], batch["phone_mask"], batch["is_stress"], batch["is_sep"], batch["word_spans"],
            label_smoothing=0.03, bias_weight=0.5,
        )
        l_phr = phrase_style_gaussian_nll(ctx["style_mean"], ctx["style_L"], batch["phrase_std"], batch["phrase_has_pitch"])
        l_v_bce, v_logits_f = continuous_voicing_bce_loss(
            loc["v_knots"], batch["phone_idx"], batch["timing"][:, :, 0],
            batch["voiced_frame"], batch["frame_mask"], batch["phone_mask"], batch["dur_acoustic"],
        )
        l_rms = rms_knots_loss(loc["rms_knots"], batch["rms_knots_std"], batch["phone_mask"], std_weight=0.0)
        l_f0_nll, l_f0_slope, _ = factor_gaussian_pitch_nll_and_posterior_v5(
            loc["f0_a"], loc["f0_B"], loc["f0_sigma"],
            batch["f0_knots_norm"], batch["f0_obs_mask"], batch["phone_mask"], batch["phrase_has_pitch"],
        )
        l_loc = l_v_bce + 0.5 * l_rms + 0.35 * l_f0_nll + 0.35 * l_f0_slope
        tot = l_dur + 0.50 * l_loc + 0.20 * l_phr
        return tot, dict(
            dur_loss=float(l_dur.detach()), phr_nll=float(l_phr.detach()), v_bce=float(l_v_bce.detach()),
            rms_loss=float(l_rms.detach()), f0_nll=float(l_f0_nll.detach()), f0_slope=float(l_f0_slope.detach()),
            v_logits_f=v_logits_f.detach(), **dur_stats,
        )

    def _train_step_planner(self, batch: dict, step_idx: int, lr_g: float) -> dict:
        B = batch["phones"].shape[0]
        use_bf16 = self.device.type == "cuda"
        ramp_phr = min(1.0, max(0.0, float(step_idx - 4000) / 12000.0))
        use_pred_phr = torch.from_numpy(self.np_rng.random(B) < (0.50 * ramp_phr)).to(self.device)

        self.model.planner.train()
        self.opt.zero_grad(set_to_none=True)

        if self.model.planner.arch == "looped_ponder":
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pack = self.model.planner.encode_context(
                    batch["phones"], batch["side_feats"], batch["phone_mask"], batch["phone_lens"],
                    batch["is_stress"], batch["is_sep"], return_all_exits=True,
                )
            p_halt = pack["p_halt"]  # [B, K]
            K_ex = len(pack["exits"])
            # Compute per-utterance exit losses so every utterance receives its own halting gradient.
            utt_exit_losses = []
            final_v_logits = []
            last_stats = None
            for k, ctx_k in enumerate(pack["exits"]):
                losses_b = []
                for b in range(B):
                    ctx_b = {ck: cv[b : b + 1] for ck, cv in ctx_k.items() if isinstance(cv, torch.Tensor)}
                    batch_b = {bk: bv[b : b + 1] for bk, bv in batch.items()}
                    lb, st_b = self._planner_loss_for_exit(ctx_b, batch_b, use_pred_phr[b : b + 1])
                    losses_b.append(lb)
                    if k == K_ex - 1:
                        final_v_logits.append(st_b["v_logits_f"])
                        if b == 0:
                            last_stats = dict(st_b)
                utt_exit_losses.append(torch.stack(losses_b, dim=0))  # [B]
            loss_bk = torch.stack(utt_exit_losses, dim=1)  # [B, K]
            # Expected loss per utterance weighted by its own halt distribution + geometric prior KL
            exp_loss = (p_halt * loss_bk).sum(dim=-1).mean()
            kl_w = float(self.cfg.get("ponder_kl_weight", 0.02)) * min(1.0, float(step_idx + 1) / 2000.0)
            l_kl = ponder_kl_loss(p_halt, lambda_p=float(self.cfg.get("ponder_lambda", 0.40)))
            total_loss = exp_loss + kl_w * l_kl
            mean_k = float((p_halt * torch.arange(1, p_halt.shape[-1] + 1, device=self.device)[None, :]).sum(dim=-1).mean().item())
            stats = last_stats
            stats["v_logits_f"] = torch.cat(final_v_logits, dim=0)
            stats["ponder_kl"] = float(l_kl.detach())
            stats["mean_k"] = mean_k
        else:
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                ctx = self.model.planner.encode_context(
                    batch["phones"], batch["side_feats"], batch["phone_mask"], batch["phone_lens"],
                    batch["is_stress"], batch["is_sep"],
                )
            total_loss, stats = self._planner_loss_for_exit(ctx, batch, use_pred_phr)
            stats["mean_k"] = float(self.model.planner.k_max if self.model.planner.arch != "untied" else 2.0)

        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Nonfinite planner loss at step {step_idx}")
        total_loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(self.model.planner.parameters(), 1.0, error_if_nonfinite=True))
        self.opt.step()
        self.ema.update(self.model)
        self.step += 1

        v_logits_f = stats.pop("v_logits_f")
        fm = batch["frame_mask"].float()
        v_acc = float((((v_logits_f > 0.0).float() == batch["voiced_frame"].float()).float() * fm).sum().item() / max(float(fm.sum().item()), 1.0))
        return dict(step=self.step, mode="planner", lr=lr_g, bsz=B, total_loss=float(total_loss.detach()), v_acc=v_acc, gn=gn, **stats)

    def _extract_paired_crops(
        self, y_hat: torch.Tensor, mel_std: torch.Tensor, batch: dict, chosen_b: list[int], lens_np: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        crop_f = int(self.cfg["wave_crop_frames"])
        w_pred_l, w_ref_l, w_pcm_l, f0_l, v_l = [], [], [], [], []
        use_pcm = self._pcm_rows is not None
        for b in chosen_b:
            T = int(lens_np[b])
            s0 = int(self.wave_np_rng.integers(0, T - crop_f + 1))
            left = max(0, s0 - 68)
            right = min(T, s0 + crop_f + 1)
            core_off = (s0 - left) * HOP_LENGTH
            core_len = crop_f * HOP_LENGTH

            m_pred_raw = unstandardize_for_v4(y_hat[b : b + 1, :, left:right])
            m_ref_raw = unstandardize_for_v4(mel_std[b : b + 1, :, left:right])
            wp = self.vocoder(m_pred_raw, use_bf16=False)[:, :, core_off : core_off + core_len]
            with torch.no_grad():
                wr = self.vocoder(m_ref_raw, use_bf16=False)[:, :, core_off : core_off + core_len]
            w_pred_l.append(wp)
            w_ref_l.append(wr)

            f0_st_c = batch["f0_st_frame"][b, s0 : s0 + crop_f].float()
            f0_hz_c = float(F0_REF_HZ) * torch.pow(2.0, f0_st_c / 12.0)
            v_c = batch["voiced_frame"][b, s0 : s0 + crop_f]
            f0_l.append(f0_hz_c)
            v_l.append(v_c)

            if use_pcm:
                uid = batch["ids"][b]
                row = self._pcm_rows[uid]
                pcm = load_wav_pcm16(ROOT / row["wav"], expected_samples=row["samples"]).astype(np.float32) / 32768.0
                seg = pcm[s0 * HOP_LENGTH : (s0 + crop_f) * HOP_LENGTH]
                w_pcm_l.append(torch.from_numpy(seg)[None, None].to(self.device))

        w_pred = torch.cat(w_pred_l, dim=0)
        w_ref = torch.cat(w_ref_l, dim=0)
        w_curv_ref = torch.cat(w_pcm_l, dim=0) if use_pcm else w_ref
        return w_pred, w_ref, w_curv_ref, torch.stack(f0_l, dim=0), torch.stack(v_l, dim=0)

    def _train_step_acoustic(self, batch: dict, step_idx: int, lr_g: float, lr_d: float) -> dict:
        B, T = batch["phone_idx"].shape
        use_bf16 = self.device.type == "cuda"
        g1_start = int(self.cfg["g1_start"])
        g2_start = int(self.cfg["g2_start"])
        do_wave = (self.vocoder is not None) and (step_idx >= g1_start)
        do_g2 = do_wave and (self.disc is not None) and (step_idx >= g2_start)
        do_g2_adv = do_g2 and (self.d_steps >= int(self.cfg["d_warmup_steps"]))

        lens_np = batch["frame_lens"].cpu().numpy()
        did_j_np = batch["did_jitter"].cpu().numpy()
        chosen_b: list[int] = []
        if do_wave:
            crop_f = int(self.cfg["wave_crop_frames"])
            valid_b = [b for b in range(B) if int(lens_np[b]) >= crop_f and not bool(did_j_np[b])]
            if valid_b:
                n_c = min(int(self.cfg["wave_crops"]), len(valid_b))
                chosen_b = [valid_b[int(i)] for i in self.wave_np_rng.choice(len(valid_b), size=n_c, replace=False)]

        self.model.planner.eval()
        self.model.adapter.train()
        self.model.acoustic.train()

        with torch.no_grad():
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                ctx = self.model.planner.encode_context(
                    batch["phones"], batch["side_feats"], batch["phone_mask"], batch["phone_lens"],
                    batch["is_stress"], batch["is_sep"],
                )
            h_phone_det = ctx["h_phone"].detach()
            v_in = batch["voiced_frame"].float() * batch["frame_mask"].float()

            j_sigma = float(self.cfg["f0_jitter_st"])
            if self.cfg.get("f0_jitter_mode", "smooth") == "smooth":
                jitter_st = make_smooth_f0_jitter(B, T, j_sigma, self.device)
            else:
                jitter_st = torch.randn((B, T), device=self.device, dtype=torch.float32) * j_sigma
            if do_wave and chosen_b:
                apply_j = torch.ones((B,), device=self.device, dtype=torch.bool)
                apply_j[chosen_b] = False
            else:
                apply_j = torch.from_numpy(self.np_rng.random(B) < 0.50).to(self.device)
            jitter_st = jitter_st * apply_j[:, None].float()

            f0_st_in = (batch["f0_st_frame"].float() + jitter_st).clamp(COMB_ST_MIN, COMB_ST_MAX) * v_in
            f0_std_in = ((f0_st_in - float(self.model.local_f0_mean.item())) / max(float(self.model.local_f0_std.item()), 1e-4)) * v_in
            rms_in = interpolate_rms_knots_continuous_batch(
                batch["rms_knots_std"], batch["dur_acoustic"], batch["frame_lens"], phone_lens=batch["phone_lens"]
            ) * batch["frame_mask"].float()
            pros_in = torch.stack([v_in, f0_std_in, rms_in], dim=-1)

        self.opt.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            h_ac = self.model.adapter(h_phone_det, batch["phones"], batch["side_feats"], batch["phone_mask"])
            h_exp = torch.gather(h_ac, 1, batch["phone_idx"].unsqueeze(-1).expand(B, T, self.model.adapter.out_dim))
            frame_in = torch.cat([h_exp, pros_in.to(h_exp.dtype), batch["timing"].to(h_exp.dtype)], dim=-1)
            frame_in_cf = frame_in.transpose(1, 2).contiguous() * batch["frame_mask"][:, None, :].to(frame_in.dtype)
            y_hat, y_base, _ = self.model.acoustic(frame_in_cf, f0_st_in, v_in, states=None)

        l_mel, mel_stats = acoustic_mel_loss_v5(
            y_hat, batch["mel_std"], batch["frame_mask"], voiced_frame=batch["voiced_frame"],
            raw_df_weight=float(self.cfg["raw_df_weight"]),
            raw_dt_voiced_weight=float(self.cfg["raw_dt_voiced_weight"]),
        )
        l_base, _ = acoustic_mel_loss_v5(
            y_base, batch["mel_std"], batch["frame_mask"], voiced_frame=None, raw_df_weight=0.0, raw_dt_voiced_weight=0.0
        )
        loss_recon = l_mel + 0.15 * l_base

        mr_mel_v, curv_v, env_v, d_v, fm_v, adv_v = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        loss_gan = torch.zeros((), device=self.device, dtype=torch.float32)

        if do_wave and chosen_b:
            w_pred, w_ref, w_curv_ref, f0_hz_c, v_c = self._extract_paired_crops(y_hat, batch["mel_std"], batch, chosen_b, lens_np)
            g1_ramp = min(1.0, float(step_idx - g1_start + 1) / float(max(1, int(self.cfg["g1_ramp_steps"]))))
            l_mr_mel, l_mr_lin, _, _ = self.mr_stft(w_pred, w_ref)
            l_curv = self.harm_curv(w_pred, w_curv_ref, f0_hz_c, v_c)
            l_env = log_rms_envelope_loss(w_pred, w_ref)
            loss_recon = loss_recon + g1_ramp * (
                0.50 * l_mr_mel + 0.15 * l_mr_lin + float(self.cfg["curv_weight"]) * l_curv + 0.25 * l_env
            )
            mr_mel_v = float(l_mr_mel.detach())
            curv_v = float(l_curv.detach())
            env_v = float(l_env.detach())

            if do_g2:
                self.disc.train()
                for p in self.disc.parameters():
                    p.requires_grad_(True)
                aug = sample_pair_aug(w_pred.shape[0], self.wave_np_rng, self.device)
                w_real_aug = w_ref * aug
                w_fake_det = w_pred.detach() * aug
                self.opt_d.zero_grad(set_to_none=True)
                r_logits, _ = self.disc(w_real_aug, use_bf16=use_bf16)
                f_logits, _ = self.disc(w_fake_det, use_bf16=use_bf16)
                l_d = stage2_hinge_d_loss(r_logits, f_logits)
                l_d.backward()
                torch.nn.utils.clip_grad_norm_(self.disc.parameters(), 1.0, error_if_nonfinite=True)
                self.opt_d.step()
                self.d_steps += 1
                d_v = float(l_d.detach())

                if do_g2_adv:
                    adv_step = self.d_steps - int(self.cfg["d_warmup_steps"])
                    adv_ramp = min(1.0, float(adv_step) / float(max(1, int(self.cfg["g2_ramp_steps"]))))
                    for p in self.disc.parameters():
                        p.requires_grad_(False)
                    with torch.no_grad():
                        _, r_fmaps = self.disc(w_real_aug, use_bf16=use_bf16)
                    f_logits_g, f_fmaps_g = self.disc(w_pred * aug, use_bf16=use_bf16)
                    l_fm = stage2_fm_loss(r_fmaps, f_fmaps_g)
                    l_adv = stage2_hinge_g_loss(f_logits_g)
                    loss_gan = adv_ramp * (float(self.cfg["fm_weight"]) * l_fm + float(self.cfg["adv_weight"]) * l_adv)
                    fm_v = float(l_fm.detach())
                    adv_v = float(l_adv.detach())

        total_loss = loss_recon + loss_gan
        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Nonfinite acoustic loss at step {step_idx}")
        total_loss.backward()
        if do_g2_adv and self.disc is not None:
            for p in self.disc.parameters():
                p.requires_grad_(True)
        torch.nn.utils.clip_grad_norm_(self.model.adapter.parameters(), 1.0, error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(self.model.acoustic.parameters(), 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.ema.update(self.model)
        self.step += 1

        stage_lbl = "G2" if step_idx >= g2_start else ("G1" if step_idx >= g1_start else "G0")
        return dict(
            step=self.step, stage=stage_lbl, lr=lr_g, lr_d=lr_d, total_loss=float(total_loss.detach()),
            mr_mel=mr_mel_v, curv=curv_v, env=env_v, d_loss=d_v, fm=fm_v, adv=adv_v, **mel_stats,
        )

    @torch.inference_mode()
    def validate_split(self, corpus: Stage2V3Corpus, items: list, label: str = "s2_cal") -> dict:
        model = self.ema.ema.eval()
        batch = corpus.collate_items(items, device=self.device, rng=None, jitter_prob=0.0)
        B, T = batch["phone_idx"].shape

        ctx = model.planner.encode_context(
            batch["phones"], batch["side_feats"], batch["phone_mask"], batch["phone_lens"],
            batch["is_stress"], batch["is_sep"],
        )
        loc = model.planner.decode_local_prosody(ctx["pros_base"], ctx["style_mean"], batch["phone_mask"])

        l_dur, dur_stats = bounded_duration_loss(
            ctx["dur_logits"], ctx["exp_dur"], ctx["e_lex_pred"], ctx["e_sep_pred"],
            batch["dur_gt"], batch["phone_mask"], batch["is_stress"], batch["is_sep"], batch["word_spans"],
        )
        l_phr = phrase_style_gaussian_nll(ctx["style_mean"], ctx["style_L"], batch["phrase_std"], batch["phrase_has_pitch"])
        l_v_bce, v_logits_f = continuous_voicing_bce_loss(
            loc["v_knots"], batch["phone_idx"], batch["timing"][:, :, 0],
            batch["voiced_frame"], batch["frame_mask"], batch["phone_mask"], batch["dur_gt"],
        )
        l_rms = rms_knots_loss(loc["rms_knots"], batch["rms_knots_std"], batch["phone_mask"])
        l_f0_nll, l_f0_slope, _ = factor_gaussian_pitch_nll_and_posterior_v5(
            loc["f0_a"], loc["f0_B"], loc["f0_sigma"],
            batch["f0_knots_norm"], batch["f0_obs_mask"], batch["phone_mask"], batch["phrase_has_pitch"],
        )

        phone_errs, word_errs, utt_apes, utt_signed = [], [], [], []
        exp_np = ctx["exp_dur"].cpu().numpy()
        elex_np = ctx["e_lex_pred"].cpu().numpy()
        esep_np = ctx["e_sep_pred"].cpu().numpy()
        for b, u in enumerate(items):
            P = len(u.phones)
            pred_d = allocate_group_bounded_durations(exp_np[b, :P], u.is_stress, u.is_sep, float(elex_np[b]), float(esep_np[b]))
            non_s = ~u.is_stress
            phone_errs.extend(np.abs(pred_d[non_s] - u.durations[non_s]).tolist())
            for s, e in u.word_spans:
                word_errs.append(abs(int(pred_d[s:e].sum()) - int(u.durations[s:e].sum())))
            t_p, t_g = int(pred_d.sum()), int(u.durations.sum())
            utt_apes.append(abs(t_p - t_g) / float(t_g))
            utt_signed.append((t_p - t_g) / float(t_g))

        v_hard_np = np.zeros((B, T), dtype=np.float32)
        vl_np = (v_logits_f > 0.0).float().cpu().numpy()
        fl_np = batch["frame_lens"].cpu().numpy()
        for b in range(B):
            Tb = int(fl_np[b])
            v_hard_np[b, :Tb] = close_1frame_voicing_gaps_np(vl_np[b, :Tb])
        v_hard = torch.from_numpy(v_hard_np).to(self.device)
        v_acc = float(((v_hard == batch["voiced_frame"].float()).float() * batch["frame_mask"].float()).sum().item() / max(float(batch["frame_mask"].float().sum().item()), 1.0))
        utt_mape_pct = float(100.0 * np.mean(utt_apes))
        planner_score = (
            float(l_phr.item()) + 10.0 * (utt_mape_pct / 100.0) + float(l_v_bce.item())
            + 0.35 * float(l_f0_nll.item()) + 0.50 * float(l_rms.item())
        )

        # Also measure predicted F0 span ratio using max_expansion=4.0!
        gt_spans, pr_spans = [], []
        med_f0_p, span_f0_p = model.unstandardize_phrase_register_span(ctx["style_mean"])
        pred_v2 = derive_half_phone_voicing_mask_batch(v_hard, batch["dur_gt"], batch["phone_lens"])
        q_op = interpolate_f0_knots_continuous_batch(loc["f0_a"], batch["dur_gt"], batch["frame_lens"], valid_2=pred_v2, phone_lens=batch["phone_lens"])
        _, f0_st_op = rescale_pitch_contour_to_frames(
            q_op, v_hard, batch["frame_mask"], med_f0_p, span_f0_p,
            float(model.local_f0_mean.item()), float(model.local_f0_std.item()), max_expansion=model.max_expansion,
        )
        for b, u in enumerate(items):
            vf_gt = u.voiced_frame.astype(np.bool_)
            if vf_gt.sum() >= 4:
                fv = u.f0_st_frame.astype(np.float32)[vf_gt]
                gt_spans.append(float(np.percentile(fv, 90) - np.percentile(fv, 10)))
            Tb = int(fl_np[b])
            vf_p = v_hard_np[b, :Tb] > 0.5
            if vf_p.sum() >= 4:
                fp = f0_st_op[b, :Tb].cpu().numpy()[vf_p]
                pr_spans.append(float(np.percentile(fp, 90) - np.percentile(fp, 10)))
        f0_span_ratio = float(np.median(pr_spans) / max(np.median(gt_spans), 1e-4)) if gt_spans and pr_spans else 0.0

        out = dict(
            step=self.step, split=label, n_items=len(items),
            dur_loss=float(l_dur.item()), phr_nll=float(l_phr.item()), v_bce=float(l_v_bce.item()), v_acc=v_acc,
            rms_loss=float(l_rms.item()), f0_nll=float(l_f0_nll.item()), f0_slope=float(l_f0_slope.item()),
            phone_mae=float(np.mean(phone_errs)), word_mae=float(np.mean(word_errs)),
            utt_mape_pct=utt_mape_pct, utt_bias_pct=float(100.0 * np.mean(utt_signed)),
            planner_score=planner_score, f0_span_ratio=f0_span_ratio,
            mean_exit_k=float(ctx["exit_k"].mean().item()) if "exit_k" in ctx else float(model.planner.k_max),
        )

        if self.mode == "acoustic":
            h_ac = model.adapter(ctx["h_phone"], batch["phones"], batch["side_feats"], batch["phone_mask"])
            h_exp = torch.gather(h_ac, 1, batch["phone_idx"].unsqueeze(-1).expand(B, T, model.adapter.out_dim))

            v_of = batch["voiced_frame"].float() * batch["frame_mask"].float()
            f0_st_of = batch["f0_st_frame"].float() * v_of
            f0_std_of = ((f0_st_of - float(model.local_f0_mean.item())) / max(float(model.local_f0_std.item()), 1e-4)) * v_of
            rms_of = interpolate_rms_knots_continuous_batch(
                batch["rms_knots_std"], batch["dur_gt"], batch["frame_lens"], phone_lens=batch["phone_lens"]
            ) * batch["frame_mask"].float()
            fin_of = torch.cat([h_exp, torch.stack([v_of, f0_std_of, rms_of], dim=-1), batch["timing"]], dim=-1).transpose(1, 2).contiguous()
            fin_of = fin_of * batch["frame_mask"][:, None, :].float()
            y_of, _, _ = model.acoustic(fin_of, f0_st_of, v_of, states=None)
            _, st_of = acoustic_mel_loss_v5(y_of, batch["mel_std"], batch["frame_mask"], voiced_frame=None, raw_df_weight=0.0, raw_dt_voiced_weight=0.0)

            y_raw_of = unstandardize_for_v4(y_of)
            v_mask = batch["voiced_frame"] & batch["frame_mask"]
            df_low_of = (y_raw_of[:, 1:36, :] - y_raw_of[:, :35, :]).abs().mean(dim=1)[v_mask].mean().item()
            df_mid_of = (y_raw_of[:, 37:70, :] - y_raw_of[:, 36:69, :]).abs().mean(dim=1)[v_mask].mean().item()
            dm = (batch["frame_mask"][:, 1:] & batch["frame_mask"][:, :-1])[:, None, :].float()
            dt_of = float(((y_raw_of[:, :, 1:] - y_raw_of[:, :, :-1]).abs() * dm).sum().item() / max(float(dm.sum().item()) * 100.0, 1.0))
            vv = (v_mask[:, 1:] & v_mask[:, :-1])[:, None, :].float()
            dt_v_of = float(((y_raw_of[:, :, 1:] - y_raw_of[:, :, :-1]).abs() * vv).sum().item() / max(float(vv.sum().item()) * 100.0, 1.0))

            f0_std_op = ((f0_st_op - float(model.local_f0_mean.item())) / max(float(model.local_f0_std.item()), 1e-4)) * v_hard
            rms_op = interpolate_rms_knots_continuous_batch(
                loc["rms_knots"], batch["dur_gt"], batch["frame_lens"], phone_lens=batch["phone_lens"]
            ) * batch["frame_mask"].float()
            fin_op = torch.cat([h_exp, torch.stack([v_hard, f0_std_op, rms_op], dim=-1), batch["timing"]], dim=-1).transpose(1, 2).contiguous()
            fin_op = fin_op * batch["frame_mask"][:, None, :].float()
            y_op, _, _ = model.acoustic(fin_op, f0_st_op, v_hard, states=None)
            _, st_op = acoustic_mel_loss_v5(y_op, batch["mel_std"], batch["frame_mask"], voiced_frame=None, raw_df_weight=0.0, raw_dt_voiced_weight=0.0)

            out.update(
                of_mel_l1=st_of["mel_l1"], of_mel_df=st_of["mel_df"],
                of_vc_low=float(df_low_of), of_vc_mid=float(df_mid_of),
                of_dt_all=dt_of, of_dt_voiced=dt_v_of, op_mel_l1=st_op["mel_l1"],
            )
        return out

    def save(self, path: Path, prosody_stats: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pt.tmp")
        torch.save(
            dict(
                cfg=self.cfg, step=self.step, d_steps=self.d_steps, best_planner_score=self.best_planner_score,
                prosody_stats=prosody_stats, model=self.model.state_dict(), ema=self.ema.ema.state_dict(),
                opt=self.opt.state_dict(),
                disc=None if self.disc is None else self.disc.state_dict(),
                opt_d=None if self.opt_d is None else self.opt_d.state_dict(),
            ),
            tmp,
        )
        os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("planner", "acoustic"), required=True)
    p.add_argument("--planner-arch", choices=("untied", "looped_fixed", "looped_ponder"), default="untied")
    p.add_argument("--planner-k-max", type=int, default=3)
    p.add_argument("--adapter-k", type=int, default=1)
    p.add_argument("--acoustic-arch", choices=("untied_v3", "untied_slim", "tied_4x2", "tied_2x3"), default="tied_4x2")
    p.add_argument("--planner-ckpt", type=Path, default=None)
    p.add_argument("--fork-from", type=Path, default=None, help="Initialize EMA+model weights from a Stage2V5 checkpoint (resets step=0)")
    p.add_argument("--steps", type=int, default=14000)
    p.add_argument("--seed", type=int, default=250501)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--phrase-wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--f0-jitter-mode", choices=("white", "smooth"), default="smooth")
    p.add_argument("--f0-jitter-st", type=float, default=0.08)
    p.add_argument("--raw-df-weight", type=float, default=0.15)
    p.add_argument("--raw-dt-voiced-weight", type=float, default=0.10)
    p.add_argument("--g1-start", type=int, default=20000)
    p.add_argument("--g2-start", type=int, default=32000)
    p.add_argument("--curv-weight", type=float, default=0.30)
    p.add_argument("--curv-ref", choices=("v4", "pcm"), default="v4")
    p.add_argument("--fm-weight", type=float, default=2.0)
    p.add_argument("--adv-weight", type=float, default=0.08)
    p.add_argument("--d-lr", type=float, default=1.5e-4)
    p.add_argument("--ponder-kl-weight", type=float, default=0.02)
    p.add_argument("--ponder-lambda", type=float, default=0.40)
    p.add_argument("--full-train", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting existing artifacts in --out-dir")
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    if args.mode == "acoustic" and args.planner_ckpt is None and args.fork_from is None:
        raise ValueError("Acoustic training requires --planner-ckpt or --fork-from (refusing to freeze random planner)")
    existing = [
        f
        for f in ("final.pt", "best_planner.pt", "pilot_g0.pt", "pilot_g1.pt", "config.json", "train.jsonl", "val.jsonl")
        if (args.out_dir / f).exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Output directory {args.out_dir} already contains {existing} (pass --overwrite to replace)"
        )
    configure_runtime()
    corpus = Stage2V3Corpus(full_train=args.full_train, device=args.device, verify_wav_hashes=False)
    cfg = dict(
        mode=args.mode, planner_arch=args.planner_arch, planner_k_max=args.planner_k_max,
        adapter_k=args.adapter_k, acoustic_arch=args.acoustic_arch,
        planner_ckpt=None if args.planner_ckpt is None else str(args.planner_ckpt),
        total_steps=args.steps, seed=args.seed, lr=args.lr, min_lr_ratio=0.05 if args.mode == "planner" else 0.10,
        wd=args.wd, phrase_wd=args.phrase_wd, warmup_steps=args.warmup, ema_decay=args.ema_decay,
        f0_jitter_mode=args.f0_jitter_mode, f0_jitter_st=args.f0_jitter_st,
        raw_df_weight=args.raw_df_weight, raw_dt_voiced_weight=args.raw_dt_voiced_weight,
        g1_start=args.g1_start, g2_start=args.g2_start, g1_ramp_steps=1000, d_warmup_steps=300, g2_ramp_steps=2000,
        wave_crops=6, wave_crop_frames=64, curv_weight=args.curv_weight, curv_ref=args.curv_ref,
        fm_weight=args.fm_weight, adv_weight=args.adv_weight, d_lr=args.d_lr,
        ponder_kl_weight=args.ponder_kl_weight, ponder_lambda=args.ponder_lambda,
        full_train=args.full_train, max_expansion=DEFAULT_MAX_EXPANSION,
    )
    trainer = Stage2V5Trainer(corpus.prosody_stats, cfg, device=args.device)
    if args.fork_from is not None:
        st_f, _ = load_v5_checkpoint_verified(args.fork_from)
        src_full = bool(st_f["cfg"].get("full_train", False))
        if src_full != bool(args.full_train):
            raise ValueError(
                f"Refusing cross-split fork: {args.fork_from} has full_train={src_full} "
                f"but current run has full_train={args.full_train} (prosody normalization stats would mismatch)"
            )
        if src_full:
            trainer.cfg["full_train"] = True
        trainer.model.load_state_dict(st_f["ema"], strict=True)
        trainer.ema.ema.load_state_dict(st_f["ema"], strict=True)
        if args.mode == "acoustic":
            for p_param in trainer.model.planner.parameters():
                p_param.requires_grad_(False)
            trainer.model.planner.eval()
        print(f"[s2v5] Forked weights from {args.fork_from} (src_step={st_f.get('step')}, full_train={trainer.cfg['full_train']})", flush=True)
    cfg = trainer.cfg
    sz = trainer.model.size_report()
    print(f"[s2v5] out={args.out_dir} mode={args.mode} p={args.planner_arch}(K={args.planner_k_max}) ad_k={args.adapter_k} ac={args.acoustic_arch} wd={args.wd} size={sz}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps({**cfg, "size_report": sz}, indent=2))
    train_log = (args.out_dir / "train.jsonl").open("w")
    val_log = (args.out_dir / "val.jsonl").open("w")

    t0 = time.perf_counter()
    win_steps = 0
    while trainer.step < args.steps:
        batch = corpus.sample_length_bucket_batch(trainer.np_rng, device=trainer.device, target_frames=8192, jitter_prob=0.15)
        lr_g, lr_d = trainer._apply_lr(trainer.step)
        row = trainer._train_step_planner(batch, trainer.step, lr_g) if args.mode == "planner" else trainer._train_step_acoustic(batch, trainer.step, lr_g, lr_d)
        win_steps += 1

        if trainer.step % args.log_every == 0 or trainer.step == args.steps:
            ms = 1000.0 * (time.perf_counter() - t0) / max(1, win_steps)
            eta = (args.steps - trainer.step) * (ms / 1000.0) / 60.0
            if args.mode == "planner":
                print(
                    f"[p-{args.planner_arch}] {trainer.step:5d}/{args.steps} dur={row['dur_loss']:.3f} "
                    f"phr={row['phr_nll']:.3f} vbce={row['v_bce']:.3f} f0={row['f0_nll']:.3f} "
                    f"K={row['mean_k']:.2f} ms={ms:.1f} eta={eta:.1f}m",
                    flush=True,
                )
            else:
                print(
                    f"[ac-{args.acoustic_arch}-{row['stage']}] {trainer.step:5d}/{args.steps} "
                    f"l1={row['mel_l1']:.4f} dt={row['mel_dt']:.4f} df={row['mel_df']:.4f} "
                    f"mr={row['mr_mel']:.3f} curv={row['curv']:.3f} D={row['d_loss']:.3f} ms={ms:.1f} eta={eta:.1f}m",
                    flush=True,
                )
            train_log.write(json.dumps(row) + "\n")
            train_log.flush()
            t0 = time.perf_counter()
            win_steps = 0

        if trainer.step % args.val_every == 0 or trainer.step == args.steps or (args.mode == "acoustic" and trainer.step in (args.g1_start, args.g2_start)):
            v_cal = trainer.validate_split(corpus, corpus.cal_items, "s2_cal")
            v_con = trainer.validate_split(corpus, corpus.continuity_items, "continuity")
            for vr in (v_cal, v_con):
                val_log.write(json.dumps(vr) + "\n")
                if args.mode == "planner":
                    print(
                        f"  [VAL {vr['split']:10s} {vr['step']:5d}] score={vr['planner_score']:.3f} phr={vr['phr_nll']:.3f} "
                        f"vbce={vr['v_bce']:.3f} vAcc={vr['v_acc']:.3f} f0={vr['f0_nll']:.3f} "
                        f"uMAPE={vr['utt_mape_pct']:.2f}% f0Span={vr['f0_span_ratio']:.3f} K={vr['mean_exit_k']:.2f}",
                        flush=True,
                    )
                else:
                    print(
                        f"  [VAL {vr['split']:10s} {vr['step']:5d}] OF_l1={vr['of_mel_l1']:.4f} "
                        f"vcL={vr['of_vc_low']:.3f} vcM={vr['of_vc_mid']:.3f} dt={vr['of_dt_all']:.3f} "
                        f"dtV={vr['of_dt_voiced']:.3f} OP_l1={vr['op_mel_l1']:.4f}",
                        flush=True,
                    )
            val_log.flush()
            if args.mode == "planner" and (not trainer.cfg["full_train"]) and trainer.step >= 6000:
                if v_cal["planner_score"] < trainer.best_planner_score:
                    trainer.best_planner_score = v_cal["planner_score"]
                    trainer.save(args.out_dir / "best_planner.pt", corpus.prosody_stats)
                    print(f"  [PIN best_planner] step={trainer.step} s2_cal score={trainer.best_planner_score:.4f}", flush=True)
            if args.mode == "acoustic" and trainer.step in (args.g1_start, args.g2_start):
                tag = "pilot_g0.pt" if trainer.step == args.g1_start else "pilot_g1.pt"
                trainer.save(args.out_dir / tag, corpus.prosody_stats)

    trainer.save(args.out_dir / "final.pt", corpus.prosody_stats)
    if args.mode == "planner" and trainer.cfg["full_train"]:
        trainer.save(args.out_dir / "best_planner.pt", corpus.prosody_stats)
    train_log.close()
    val_log.close()


if __name__ == "__main__":
    main()
