"""Stage 2 v3 deterministic trainer:
  --mode planner : standalone RoPE PhonePlannerV3 (20k steps, dropout=0.10, phrase wd=0.05, pins best_planner EMA on s2_cal)
  --mode acoustic: frozen-planner AcousticPhoneAdapter + 1-pass causal AcousticGeneratorV3 (G0 0..20k mel -> G1 20..32k paired through-v4 -> G2 32..52k paired + VocosV4Discriminators MPD/MRSD)
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

if __package__ != "research.stage2_v3":
    raise RuntimeError("Invoke Stage 2 v3 training as a package module: python -B -m research.stage2_v3.train")

import numpy as np
import torch

from research.vocos_v4.checkpoint import load_checkpoint_with_sha256 as load_v4_ckpt
from research.vocos_v4.discriminators import VocosV4Discriminators
from research.vocos_v4.losses import HarmonicCurvatureLoss, MultiResSpectralLoss, sample_pair_aug
from research.vocos_v4.model import build_generator as build_v4_generator

from .checkpoint import capture_identities, capture_rng, load_checkpoint_with_sha256, publish, restore_rng, writer_lock
from .data import Stage2V3Corpus
from .features import (
    COMB_ST_MAX,
    COMB_ST_MIN,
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
from .losses import (
    acoustic_mel_loss,
    bounded_duration_loss,
    continuous_voicing_bce_loss,
    factor_gaussian_pitch_nll_and_posterior,
    log_rms_envelope_loss,
    phrase_style_gaussian_nll,
    rms_knots_loss,
    stage2_fm_loss,
    stage2_hinge_d_loss,
    stage2_hinge_g_loss,
)
from .model import ModelEMA, Stage2V3Model

V4_FINAL_CKPT = Path("/scratch/runevox/vocos_v4/arm-f-snake-harm/final")


def configure_runtime():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def lr_multiplier(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def load_frozen_v4(device: torch.device) -> tuple[torch.nn.Module, str]:
    st, sha = load_v4_ckpt(V4_FINAL_CKPT, verify_code=False)
    voc = build_v4_generator(st["cfg"]["arm"]).to(device).eval()
    voc.load_state_dict(st["g_ema"], strict=True)
    for p in voc.parameters():
        p.requires_grad_(False)
    return voc, sha


class Stage2V3Trainer:
    def __init__(
        self,
        prosody_stats: dict,
        mode: str = "acoustic",
        planner_ckpt: Path | None = None,
        seed: int = 230301,
        total_steps: int = 52000,
        target_frames: int = 8192,
        lr: float = 3e-4,
        min_lr_ratio: float = 0.10,
        warmup_steps: int = 1500,
        weight_decay: float = 0.01,
        phrase_weight_decay: float = 0.05,
        grad_clip: float = 1.0,
        ema_decay: float = 0.999,
        jitter_prob: float = 0.15,
        f0_jitter_st: float = 0.08,
        use_bf16: bool = True,
        full_train: bool = False,
        # Acoustic 3-stage schedule (G0 -> G1 -> G2)
        g1_start: int = 20000,
        g2_start: int = 32000,
        g1_ramp_steps: int = 1000,
        d_warmup_steps: int = 300,
        g2_ramp_steps: int = 2000,
        wave_crops: int = 6,
        wave_crop_frames: int = 64,
        wave_every: int = 1,
        mr_mel_weight: float = 0.50,
        mr_lin_weight: float = 0.15,
        curv_weight: float = 0.10,
        env_weight: float = 0.25,
        fm_weight: float = 2.0,
        adv_weight: float = 0.08,
        d_lr: float = 1.5e-4,
        base_anchor_weight: float = 0.15,
        g2_mel_l1_weight: float = 1.0,
        g2_base_anchor_weight: float | None = None,
        dur_label_smoothing: float = 0.03,
        dur_bias_weight: float = 0.5,
        rms_std_weight: float = 0.0,
        pilot_ref_ckpt: Path | None = None,
        device: str = "cuda:0",
        manifest_identities: dict[str, str] | None = None,
    ):
        if mode not in ("planner", "acoustic"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.mode = mode
        self.device = torch.device(device)
        self.startup_identities = capture_identities(manifest_identities=manifest_identities)
        self.cfg = dict(
            mode=mode,
            seed=int(seed),
            total_steps=int(total_steps),
            target_frames=int(target_frames),
            lr=float(lr),
            min_lr_ratio=float(min_lr_ratio),
            warmup_steps=int(warmup_steps),
            weight_decay=float(weight_decay),
            phrase_weight_decay=float(phrase_weight_decay),
            grad_clip=float(grad_clip),
            ema_decay=float(ema_decay),
            jitter_prob=float(jitter_prob),
            f0_jitter_st=float(f0_jitter_st),
            use_bf16=bool(use_bf16),
            full_train=bool(full_train),
            ever_trained_on_dev=bool(full_train),
            g1_start=int(g1_start),
            g2_start=int(g2_start),
            g1_ramp_steps=int(g1_ramp_steps),
            d_warmup_steps=int(d_warmup_steps),
            g2_ramp_steps=int(g2_ramp_steps),
            wave_crops=int(wave_crops),
            wave_crop_frames=int(wave_crop_frames),
            wave_every=int(wave_every),
            mr_mel_weight=float(mr_mel_weight),
            mr_lin_weight=float(mr_lin_weight),
            curv_weight=float(curv_weight),
            env_weight=float(env_weight),
            fm_weight=float(fm_weight),
            adv_weight=float(adv_weight),
            d_lr=float(d_lr),
            base_anchor_weight=float(base_anchor_weight),
            g2_mel_l1_weight=float(g2_mel_l1_weight),
            g2_base_anchor_weight=float(base_anchor_weight if g2_base_anchor_weight is None else g2_base_anchor_weight),
            dur_label_smoothing=float(dur_label_smoothing),
            dur_bias_weight=float(dur_bias_weight),
            rms_std_weight=float(rms_std_weight),
        )

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.np_rng = np.random.default_rng(seed)
        self.wave_np_rng = np.random.default_rng(seed ^ 0xA574C301)

        self.model = Stage2V3Model(
            planner_dropout=0.10 if mode == "planner" else 0.0,
            acoustic_dropout=0.05 if mode == "acoustic" else 0.0,
        ).to(self.device)
        self.model.set_prosody_stats(prosody_stats)

        self.planner_ckpt_sha = None
        if mode == "planner":
            for p in self.model.adapter.parameters():
                p.requires_grad_(False)
            for p in self.model.acoustic.parameters():
                p.requires_grad_(False)
            self.model.adapter.eval()
            self.model.acoustic.eval()
        else:
            if planner_ckpt is not None:
                self._load_frozen_planner(planner_ckpt, prosody_stats)
            for p in self.model.planner.parameters():
                p.requires_grad_(False)
            self.model.planner.eval()

        self.ema = ModelEMA(self.model, decay=ema_decay)

        # Parameter groups (phrase_budget_head gets elevated weight decay 0.05 in planner mode)
        phrase_decay_p, decay_p, nodecay_p = [], [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "emb" in name or "norm" in name or "bias" in name:
                nodecay_p.append(p)
            elif "phrase_budget_head" in name:
                phrase_decay_p.append(p)
            else:
                decay_p.append(p)
        param_groups = []
        if phrase_decay_p:
            param_groups.append({"params": phrase_decay_p, "weight_decay": phrase_weight_decay})
        if decay_p:
            param_groups.append({"params": decay_p, "weight_decay": weight_decay})
        if nodecay_p:
            param_groups.append({"params": nodecay_p, "weight_decay": 0.0})
        self.opt = torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.98), eps=1e-8)

        self.step = 0
        self.d_steps = 0
        self.best_planner_score = float("inf")
        self._pending_pilot_ref_ckpt = pilot_ref_ckpt

        # Frozen Stage 1 v4 vocoder + paired waveform losses + VocosV4Discriminators (acoustic mode only)
        self.vocoder = None
        self.v4_sha = None
        self.mr_stft = None
        self.harm_curv = None
        self.disc = None
        self.opt_d = None
        if mode == "acoustic":
            with torch.random.fork_rng(devices=[]):
                self.vocoder, self.v4_sha = load_frozen_v4(self.device)
                self.mr_stft = MultiResSpectralLoss().to(self.device)
                self.harm_curv = HarmonicCurvatureLoss().to(self.device)
                if total_steps > g2_start:
                    self.disc = VocosV4Discriminators().to(self.device)
                    self.opt_d = torch.optim.AdamW(
                        self.disc.parameters(), lr=d_lr, betas=(0.8, 0.99), weight_decay=0.0, eps=1e-8
                    )
            self.startup_identities["v4_checkpoint_sha256"] = self.v4_sha
            self.cfg["v4_checkpoint_sha256"] = self.v4_sha
            if self._pending_pilot_ref_ckpt is not None:
                p_ref_state, pilot_sha = load_checkpoint_with_sha256(self._pending_pilot_ref_ckpt, verify_code=False)
                p_cfg = p_ref_state.get("cfg", {})
                if p_cfg.get("mode") != "acoustic" or p_cfg.get("full_train") is not False:
                    raise ValueError(
                        f"--pilot-ref-ckpt must be an acoustic pilot (full_train=False), "
                        f"got mode={p_cfg.get('mode')!r}, full_train={p_cfg.get('full_train')!r}"
                    )
                if p_cfg.get("v4_checkpoint_sha256") != self.v4_sha:
                    raise ValueError(
                        f"--pilot-ref-ckpt v4 SHA mismatch: {p_cfg.get('v4_checkpoint_sha256')!r} != {self.v4_sha!r}"
                    )
                self.cfg["pilot_checkpoint_sha256"] = pilot_sha
                self.startup_identities["pilot_checkpoint_sha256"] = pilot_sha

    def _load_frozen_planner(self, planner_ckpt: Path, prosody_stats: dict):
        p_state, p_sha = load_checkpoint_with_sha256(planner_ckpt, verify_code=False)
        src_seen_dev = bool(p_state["cfg"].get("full_train", False)) or bool(p_state["cfg"].get("ever_trained_on_dev", False))
        if src_seen_dev and not bool(self.cfg["full_train"]):
            raise ValueError("Refusing to load a full-train/dev-trained planner into a full_train=False acoustic pilot.")
        self.cfg["ever_trained_on_dev"] = bool(self.cfg["full_train"]) or src_seen_dev
        # Verify prosody stats match between planner and acoustic corpus
        p_stats = p_state.get("prosody_stats", {})
        if p_stats:
            for k in ("local_f0_mean", "local_f0_std", "local_rms_mean", "local_rms_std"):
                if abs(float(p_stats[k]) - float(prosody_stats[k])) > 1e-4:
                    raise ValueError(f"Prosody stat mismatch on {k}: planner={p_stats[k]} vs corpus={prosody_stats[k]}")
        ema_sd = p_state["ema"]
        planner_sd = {k[len("planner.") :]: v for k, v in ema_sd.items() if k.startswith("planner.")}
        if not planner_sd:
            raise ValueError(f"Planner checkpoint {planner_ckpt} contains no 'planner.*' EMA weights")
        self.model.planner.load_state_dict(planner_sd, strict=True)
        for p in self.model.planner.parameters():
            p.requires_grad_(False)
        self.model.planner.eval()
        self.planner_ckpt_sha = p_sha
        self.startup_identities["planner_checkpoint_sha256"] = p_sha
        self.cfg["planner_checkpoint_sha256"] = p_sha

    def _apply_lr(self, step_idx: int) -> tuple[float, float]:
        mult = lr_multiplier(step_idx, self.cfg["warmup_steps"], self.cfg["total_steps"], self.cfg["min_lr_ratio"])
        lr_g = self.cfg["lr"] * mult
        for pg in self.opt.param_groups:
            pg["lr"] = lr_g
        lr_d = 0.0
        if self.opt_d is not None and step_idx >= self.cfg["g2_start"]:
            g2_prog = min(
                1.0,
                float(step_idx - self.cfg["g2_start"]) / float(max(1, self.cfg["total_steps"] - self.cfg["g2_start"])),
            )
            d_mult = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * g2_prog))
            lr_d = self.cfg["d_lr"] * d_mult
            for pg in self.opt_d.param_groups:
                pg["lr"] = lr_d
        return lr_g, lr_d

    def _train_step_planner(self, batch: dict, step_idx: int, lr_g: float) -> dict:
        B = batch["phones"].shape[0]
        use_bf16 = bool(self.cfg["use_bf16"]) and self.device.type == "cuda"

        # Scheduled phrase-style exposure into decode_local_prosody: 0 at 4k -> 0.50 at 16k
        ramp_phr = min(1.0, max(0.0, float(step_idx - 4000) / 12000.0))
        use_pred_phr = torch.from_numpy(self.np_rng.random(B) < (0.50 * ramp_phr)).to(self.device)

        self.model.planner.train()
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            ctx = self.model.planner.encode_context(
                batch["phones"], batch["side_feats"], batch["phone_mask"], batch["phone_lens"],
                batch["is_stress"], batch["is_sep"],
            )
            style_in = torch.where(use_pred_phr[:, None], ctx["style_mean"].detach(), batch["phrase_std"])
            loc = self.model.planner.decode_local_prosody(ctx["pros_base"], style_in, batch["phone_mask"])

        l_dur, dur_stats = bounded_duration_loss(
            ctx["dur_logits"], ctx["exp_dur"], ctx["e_lex_pred"], ctx["e_sep_pred"],
            batch["dur_gt"], batch["phone_mask"], batch["is_stress"], batch["is_sep"], batch["word_spans"],
            label_smoothing=float(self.cfg["dur_label_smoothing"]),
            bias_weight=float(self.cfg["dur_bias_weight"]),
        )
        l_phr = phrase_style_gaussian_nll(ctx["style_mean"], ctx["style_L"], batch["phrase_std"], batch["phrase_has_pitch"])
        l_v_bce, v_logits_f = continuous_voicing_bce_loss(
            loc["v_knots"], batch["phone_idx"], batch["timing"][:, :, 0],
            batch["voiced_frame"], batch["frame_mask"], batch["phone_mask"], batch["dur_acoustic"],
        )
        l_rms = rms_knots_loss(
            loc["rms_knots"], batch["rms_knots_std"], batch["phone_mask"],
            std_weight=float(self.cfg["rms_std_weight"]),
        )
        l_f0_nll, l_f0_slope, _ = factor_gaussian_pitch_nll_and_posterior(
            loc["f0_a"], loc["f0_B"], loc["f0_sigma"],
            batch["f0_knots_norm"], batch["f0_obs_mask"], batch["phone_mask"], batch["phrase_has_pitch"],
        )
        l_loc = l_v_bce + 0.5 * l_rms + 0.35 * l_f0_nll + 0.35 * l_f0_slope
        total_loss = 1.0 * l_dur + 0.50 * l_loc + 0.20 * l_phr

        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Nonfinite planner loss at step {step_idx}: dur={l_dur.item()}, loc={l_loc.item()}, phr={l_phr.item()}")

        total_loss.backward()
        gn = float(
            torch.nn.utils.clip_grad_norm_(
                self.model.planner.parameters(), float(self.cfg["grad_clip"]), error_if_nonfinite=True
            )
        )
        self.opt.step()
        self.ema.update(self.model)
        self.step += 1

        with torch.no_grad():
            fm = batch["frame_mask"].float()
            v_acc = float((((v_logits_f > 0.0).float() == batch["voiced_frame"].float()).float() * fm).sum().item() / max(float(fm.sum().item()), 1.0))

        return dict(
            step=self.step,
            mode="planner",
            lr=lr_g,
            bsz=B,
            frames=int(batch["frame_mask"].sum().item()),
            total_loss=float(total_loss.detach()),
            dur_loss=float(l_dur.detach()),
            phr_nll=float(l_phr.detach()),
            v_bce=float(l_v_bce.detach()),
            v_acc=v_acc,
            rms_loss=float(l_rms.detach()),
            f0_nll=float(l_f0_nll.detach()),
            f0_slope=float(l_f0_slope.detach()),
            gn_planner=gn,
            **dur_stats,
        )

    def _extract_paired_crops(
        self,
        y_hat: torch.Tensor,
        mel_std: torch.Tensor,
        chosen_b: list[int],
        lens_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Slice exact 68L/1R v4 context around 64-frame core crops from full-utterance y_hat & mel_std."""
        crop_f = int(self.cfg["wave_crop_frames"])
        w_pred_list, w_ref_list = [], []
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
            w_pred_list.append(wp)
            w_ref_list.append(wr)
        return torch.cat(w_pred_list, dim=0), torch.cat(w_ref_list, dim=0)

    def _train_step_acoustic(self, batch: dict, step_idx: int, lr_g: float, lr_d: float, measure_gn_ratio: bool = False) -> dict:
        B, T = batch["phone_idx"].shape
        use_bf16 = bool(self.cfg["use_bf16"]) and self.device.type == "cuda"
        g1_start = int(self.cfg["g1_start"])
        g2_start = int(self.cfg["g2_start"])
        wave_every = int(self.cfg["wave_every"])
        do_wave = (step_idx >= g1_start) and ((step_idx - g1_start) % wave_every == 0)
        do_g2 = do_wave and (self.disc is not None) and (step_idx >= g2_start)
        # Count actual discriminator updates (not global steps) for D warmup so --wave-every > 1 stays exact!
        do_g2_adv = do_g2 and (self.d_steps >= int(self.cfg["d_warmup_steps"]))

        # Choose unjittered paired waveform crops BEFORE F0 jitter so cropped rows stay exactly aligned with v4(GT mel)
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

        # Frozen planner phone representation + exact centered frame YIN F0 + smooth cross-phone RMS
        with torch.no_grad():
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                ctx = self.model.planner.encode_context(
                    batch["phones"], batch["side_feats"], batch["phone_mask"], batch["phone_lens"],
                    batch["is_stress"], batch["is_sep"],
                )
            h_phone_det = ctx["h_phone"].detach()
            v_in = batch["voiced_frame"].float() * batch["frame_mask"].float()

            # Apply 0.08 st voiced F0 jitter to uncropped utterances (50% in G0; all non-crops in G1/G2)
            jitter_st = torch.randn((B, T), device=self.device, dtype=torch.float32) * float(self.cfg["f0_jitter_st"])
            if do_wave and chosen_b:
                apply_j = torch.ones((B,), device=self.device, dtype=torch.bool)
                apply_j[chosen_b] = False
            else:
                apply_j = torch.from_numpy(self.np_rng.random(B) < 0.50).to(self.device)
            jitter_st = jitter_st * apply_j[:, None].float()

            f0_st_in = (batch["f0_st_frame"].float() + jitter_st).clamp(COMB_ST_MIN, COMB_ST_MAX) * v_in
            f0_std_in = (
                (f0_st_in - float(self.model.local_f0_mean.item())) / max(float(self.model.local_f0_std.item()), 1e-4)
            ) * v_in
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

        mel_l1_w = float(self.cfg["g2_mel_l1_weight"]) if step_idx >= g2_start else 1.0
        base_anc_w = float(self.cfg["g2_base_anchor_weight"]) if step_idx >= g2_start else float(self.cfg["base_anchor_weight"])
        l_mel, mel_stats = acoustic_mel_loss(y_hat, batch["mel_std"], batch["frame_mask"], l1_weight=mel_l1_w)
        l_base, _ = acoustic_mel_loss(y_base, batch["mel_std"], batch["frame_mask"], l1_weight=mel_l1_w)
        loss_recon = l_mel + base_anc_w * l_base

        mr_mel_val = 0.0
        mr_lin_val = 0.0
        curv_val = 0.0
        env_val = 0.0
        d_loss_val = 0.0
        fm_val = 0.0
        adv_val = 0.0
        gn_ratio_val = 0.0
        loss_gan = torch.zeros((), device=self.device, dtype=torch.float32)

        if do_wave and chosen_b:
            w_pred, w_ref = self._extract_paired_crops(y_hat, batch["mel_std"], chosen_b, lens_np)
            g1_ramp = min(1.0, float(step_idx - g1_start + 1) / float(max(1, int(self.cfg["g1_ramp_steps"]))))
            l_mr_mel, l_mr_lin, _, _ = self.mr_stft(w_pred, w_ref)
            l_curv = self.harm_curv(w_pred, w_ref)
            l_env = log_rms_envelope_loss(w_pred, w_ref)
            loss_wave_paired = g1_ramp * (
                float(self.cfg["mr_mel_weight"]) * l_mr_mel
                + float(self.cfg["mr_lin_weight"]) * l_mr_lin
                + float(self.cfg["curv_weight"]) * l_curv
                + float(self.cfg["env_weight"]) * l_env
            )
            loss_recon = loss_recon + loss_wave_paired
            mr_mel_val = float(l_mr_mel.detach())
            mr_lin_val = float(l_mr_lin.detach())
            curv_val = float(l_curv.detach())
            env_val = float(l_env.detach())

            if do_g2:
                self.disc.train()
                for p in self.disc.parameters():
                    p.requires_grad_(True)
                aug = sample_pair_aug(w_pred.shape[0], self.wave_np_rng, self.device)
                w_real_aug = w_ref * aug
                w_fake_det_aug = w_pred.detach() * aug

                self.opt_d.zero_grad(set_to_none=True)
                r_logits, _ = self.disc(w_real_aug, use_bf16=use_bf16)
                f_logits, _ = self.disc(w_fake_det_aug, use_bf16=use_bf16)
                l_d = stage2_hinge_d_loss(r_logits, f_logits)
                if not torch.isfinite(l_d):
                    raise RuntimeError(f"Nonfinite discriminator loss at step {step_idx}: {l_d.item()}")
                l_d.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.disc.parameters(), float(self.cfg["grad_clip"]), error_if_nonfinite=True
                )
                self.opt_d.step()
                self.d_steps += 1
                d_loss_val = float(l_d.detach())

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
                    fm_val = float(l_fm.detach())
                    adv_val = float(l_adv.detach())

                    if measure_gn_ratio and adv_ramp > 0.0:
                        g_rec = torch.autograd.grad(loss_recon, y_hat, retain_graph=True)[0]
                        g_gan = torch.autograd.grad(loss_gan, y_hat, retain_graph=True)[0]
                        gn_ratio_val = float(g_gan.float().norm().item() / max(float(g_rec.float().norm().item()), 1e-8))

        total_loss = loss_recon + loss_gan
        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"Nonfinite acoustic loss at step {step_idx}: recon={loss_recon.item()}, gan={loss_gan.item()}"
            )

        total_loss.backward()
        if do_g2_adv and self.disc is not None:
            for p in self.disc.parameters():
                p.requires_grad_(True)

        clip = float(self.cfg["grad_clip"])
        gn_adapter = float(
            torch.nn.utils.clip_grad_norm_(self.model.adapter.parameters(), clip, error_if_nonfinite=True)
        )
        gn_acoustic = float(
            torch.nn.utils.clip_grad_norm_(self.model.acoustic.parameters(), clip, error_if_nonfinite=True)
        )
        self.opt.step()
        self.ema.update(self.model)
        self.step += 1

        stage_lbl = "G2" if step_idx >= g2_start else ("G1" if step_idx >= g1_start else "G0")
        return dict(
            step=self.step,
            mode="acoustic",
            stage=stage_lbl,
            lr=lr_g,
            lr_d=lr_d,
            bsz=B,
            frames=int(batch["frame_mask"].sum().item()),
            total_loss=float(total_loss.detach()),
            loss_recon=float(loss_recon.detach()),
            base_mel_l1=float(l_base.detach()),
            mr_mel=mr_mel_val,
            mr_lin=mr_lin_val,
            curv=curv_val,
            env=env_val,
            d_loss=d_loss_val,
            fm=fm_val,
            adv=adv_val,
            gn_gan_ratio=gn_ratio_val,
            gn_adapter=gn_adapter,
            gn_acoustic=gn_acoustic,
            **mel_stats,
        )

    def train_step(self, batch: dict, measure_gn_ratio: bool = False) -> dict:
        step_idx = self.step
        lr_g, lr_d = self._apply_lr(step_idx)
        if self.mode == "planner":
            return self._train_step_planner(batch, step_idx, lr_g)
        return self._train_step_acoustic(batch, step_idx, lr_g, lr_d, measure_gn_ratio=measure_gn_ratio)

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
        l_f0_nll, l_f0_slope, _ = factor_gaussian_pitch_nll_and_posterior(
            loc["f0_a"], loc["f0_B"], loc["f0_sigma"],
            batch["f0_knots_norm"], batch["f0_obs_mask"], batch["phone_mask"], batch["phrase_has_pitch"],
        )

        # Deployed bounded duration accuracy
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

        # Voicing accuracy with 1-frame gap closure
        v_hard_np = np.zeros((B, T), dtype=np.float32)
        vl_np = (v_logits_f > 0.0).float().cpu().numpy()
        fl_np = batch["frame_lens"].cpu().numpy()
        for b in range(B):
            Tb = int(fl_np[b])
            v_hard_np[b, :Tb] = close_1frame_voicing_gaps_np(vl_np[b, :Tb])
        v_hard = torch.from_numpy(v_hard_np).to(self.device)
        v_acc = float(
            ((v_hard == batch["voiced_frame"].float()).float() * batch["frame_mask"].float()).sum().item()
            / max(float(batch["frame_mask"].float().sum().item()), 1.0)
        )
        utt_mape_pct = float(100.0 * np.mean(utt_apes))
        planner_score = (
            float(l_phr.item())
            + 10.0 * (utt_mape_pct / 100.0)
            + float(l_v_bce.item())
            + 0.35 * float(l_f0_nll.item())
            + 0.50 * float(l_rms.item())
        )

        out = dict(
            step=self.step,
            split=label,
            n_items=len(items),
            dur_loss=float(l_dur.item()),
            phr_nll=float(l_phr.item()),
            v_bce=float(l_v_bce.item()),
            v_acc=v_acc,
            rms_loss=float(l_rms.item()),
            f0_nll=float(l_f0_nll.item()),
            f0_slope=float(l_f0_slope.item()),
            phone_mae=float(np.mean(phone_errs)),
            word_mae=float(np.mean(word_errs)),
            utt_mape_pct=utt_mape_pct,
            utt_bias_pct=float(100.0 * np.mean(utt_signed)),
            planner_score=planner_score,
            **dur_stats,
        )

        if self.mode == "acoustic":
            # Evaluate BOTH OF (exact oracle frame YIN F0/voicing) and OP (predicted planner prosody)
            h_ac = model.adapter(ctx["h_phone"], batch["phones"], batch["side_feats"], batch["phone_mask"])
            h_exp = torch.gather(h_ac, 1, batch["phone_idx"].unsqueeze(-1).expand(B, T, model.adapter.out_dim))

            # OF: oracle frame voicing + oracle frame F0 + oracle RMS knots
            v_of = batch["voiced_frame"].float() * batch["frame_mask"].float()
            f0_st_of = batch["f0_st_frame"].float() * v_of
            f0_std_of = ((f0_st_of - float(model.local_f0_mean.item())) / max(float(model.local_f0_std.item()), 1e-4)) * v_of
            rms_of = interpolate_rms_knots_continuous_batch(
                batch["rms_knots_std"], batch["dur_gt"], batch["frame_lens"], phone_lens=batch["phone_lens"]
            ) * batch["frame_mask"].float()
            fin_of = torch.cat([h_exp, torch.stack([v_of, f0_std_of, rms_of], dim=-1), batch["timing"]], dim=-1).transpose(1, 2).contiguous()
            fin_of = fin_of * batch["frame_mask"][:, None, :].float()
            y_of, _, _ = model.acoustic(fin_of, f0_st_of, v_of, states=None)
            _, st_of = acoustic_mel_loss(y_of, batch["mel_std"], batch["frame_mask"])

            # Compute OF vc_low / vc_mid / dt_all strictly in raw log-mel units
            y_raw_of = unstandardize_for_v4(y_of)
            v_mask = batch["voiced_frame"] & batch["frame_mask"]
            if v_mask.any():
                df_low_of = (y_raw_of[:, 1:36, :] - y_raw_of[:, :35, :]).abs().mean(dim=1)[v_mask].mean().item()
                df_mid_of = (y_raw_of[:, 37:70, :] - y_raw_of[:, 36:69, :]).abs().mean(dim=1)[v_mask].mean().item()
            else:
                df_low_of, df_mid_of = 0.0, 0.0
            dm = (batch["frame_mask"][:, 1:] & batch["frame_mask"][:, :-1])[:, None, :].float()
            dt_of = float(
                ((y_raw_of[:, :, 1:] - y_raw_of[:, :, :-1]).abs() * dm).sum().item()
                / max(float(dm.sum().item()) * 100.0, 1.0)
            )

            # OP: predicted planner voicing/F0/RMS on oracle durations
            med_f0_p, span_f0_p = model.unstandardize_phrase_register_span(ctx["style_mean"])
            pred_v2 = derive_half_phone_voicing_mask_batch(v_hard, batch["dur_gt"], batch["phone_lens"])
            q_op = interpolate_f0_knots_continuous_batch(
                loc["f0_a"], batch["dur_gt"], batch["frame_lens"], valid_2=pred_v2, phone_lens=batch["phone_lens"]
            )
            f0_std_op, f0_st_op = rescale_pitch_contour_to_frames(
                q_op, v_hard, batch["frame_mask"], med_f0_p, span_f0_p,
                float(model.local_f0_mean.item()), float(model.local_f0_std.item()), max_expansion=2.0,
            )
            rms_op = interpolate_rms_knots_continuous_batch(
                loc["rms_knots"], batch["dur_gt"], batch["frame_lens"], phone_lens=batch["phone_lens"]
            ) * batch["frame_mask"].float()
            fin_op = torch.cat([h_exp, torch.stack([v_hard, f0_std_op, rms_op], dim=-1), batch["timing"]], dim=-1).transpose(1, 2).contiguous()
            fin_op = fin_op * batch["frame_mask"][:, None, :].float()
            y_op, _, _ = model.acoustic(fin_op, f0_st_op, v_hard, states=None)
            _, st_op = acoustic_mel_loss(y_op, batch["mel_std"], batch["frame_mask"])

            out.update(
                of_mel_l1=st_of["mel_l1"],
                of_mel_df=st_of["mel_df"],
                of_vc_low=float(df_low_of),
                of_vc_mid=float(df_mid_of),
                of_dt_all=dt_of,
                op_mel_l1=st_op["mel_l1"],
            )
        return out

    def state_payload(self, prosody_stats: dict) -> dict:
        return dict(
            cfg=self.cfg,
            step=self.step,
            d_steps=self.d_steps,
            best_planner_score=self.best_planner_score,
            identities=self.startup_identities,
            prosody_stats=prosody_stats,
            model=self.model.state_dict(),
            ema=self.ema.ema.state_dict(),
            opt=self.opt.state_dict(),
            disc=None if self.disc is None else self.disc.state_dict(),
            opt_d=None if self.opt_d is None else self.opt_d.state_dict(),
            rng=capture_rng(self.np_rng, self.wave_np_rng),
        )

    def load_state(self, ckpt_path: Path, strict_resume: bool = True):
        state, sha = load_checkpoint_with_sha256(
            ckpt_path,
            verify_code=strict_resume,
            expected_identities=self.startup_identities if strict_resume else None,
        )
        if strict_resume:
            saved_cfg = state["cfg"]
            # Allow `--resume` without re-specifying `--planner-ckpt` / `--pilot-ref-ckpt` by adopting verified provenance
            for prov_k in ("planner_checkpoint_sha256", "pilot_checkpoint_sha256"):
                if prov_k in saved_cfg and prov_k not in self.cfg:
                    self.cfg[prov_k] = saved_cfg[prov_k]
                    self.startup_identities[prov_k] = saved_cfg[prov_k]
                    if prov_k == "planner_checkpoint_sha256":
                        self.planner_ckpt_sha = saved_cfg[prov_k]
            for k, v in saved_cfg.items():
                if self.cfg.get(k) != v:
                    raise ValueError(f"Strict resume cfg mismatch on {k!r}: saved={v!r} vs current={self.cfg.get(k)!r}")
            self.model.load_state_dict(state["model"], strict=True)
            self.ema.ema.load_state_dict(state["ema"], strict=True)
            self.opt.load_state_dict(state["opt"])
            if self.disc is not None and state.get("disc") is not None:
                self.disc.load_state_dict(state["disc"], strict=True)
                self.opt_d.load_state_dict(state["opt_d"])
            self.step = int(state["step"])
            self.d_steps = int(state.get("d_steps", 0))
            self.best_planner_score = float(state.get("best_planner_score", float("inf")))
            restore_rng(state["rng"], self.np_rng, self.wave_np_rng)
        else:
            src_seen_dev = bool(state["cfg"].get("full_train", False)) or bool(state["cfg"].get("ever_trained_on_dev", False))
            if src_seen_dev and not bool(self.cfg["full_train"]):
                raise ValueError("Refusing to fork a full-refit/dev-trained checkpoint into a full_train=False pilot run.")
            if self.mode == "acoustic":
                src_v4 = state["cfg"].get("v4_checkpoint_sha256")
                if src_v4 is not None and src_v4 != self.v4_sha:
                    raise ValueError(f"Fork v4 SHA mismatch: src={src_v4!r} vs loaded={self.v4_sha!r}")
                src_p = state["cfg"].get("planner_checkpoint_sha256")
                if src_p is not None and "planner_checkpoint_sha256" not in self.cfg:
                    self.cfg["planner_checkpoint_sha256"] = src_p
                    self.startup_identities["planner_checkpoint_sha256"] = src_p
                    self.planner_ckpt_sha = src_p
            self.cfg["ever_trained_on_dev"] = bool(self.cfg["full_train"]) or src_seen_dev
            self.model.load_state_dict(state["model"], strict=True)
            self.ema.ema.load_state_dict(state["ema"], strict=True)
            if self.mode == "acoustic":
                # Keep planner strictly frozen at EMA weights
                self.model.planner.load_state_dict(self.ema.ema.planner.state_dict(), strict=True)
                for p in self.model.planner.parameters():
                    p.requires_grad_(False)
                self.model.planner.eval()
            self.step = 0
            self.d_steps = 0
        return state, sha


def _truncate_jsonl(path: Path, max_step: int):
    if not path.exists():
        return
    kept = []
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            # Tolerate a torn trailing line from an interrupted run; fail on mid-file corruption
            if i == len(lines) - 1:
                break
            raise
        if int(obj.get("step", 0)) <= max_step:
            kept.append(line)
    tmp = path.with_name(f".tmp_{path.name}")
    tmp.write_text("\n".join(kept) + ("\n" if kept else ""))
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _check_run_dir_hygiene(out_dir: Path, resume_path: Path | None):
    has_gens = any(p.is_dir() and p.name.startswith("gen_") for p in out_dir.iterdir())
    has_cur = (out_dir / "CURRENT").exists()
    has_logs = (out_dir / "train.jsonl").exists() or (out_dir / "val.jsonl").exists()
    if resume_path is None:
        if has_cur or has_gens or has_logs:
            raise RuntimeError(
                f"Refusing fresh start into existing run directory {out_dir}. Pass --resume or choose a new --out-dir."
            )
    else:
        if has_gens and not has_cur:
            raise RuntimeError(
                f"Ambiguous run directory {out_dir}: gen_* directories exist without CURRENT pointer."
            )
        if has_cur:
            cur_name = (out_dir / "CURRENT").read_text().strip()
            cur_dir = (out_dir / cur_name).resolve()
            res_dir = resume_path.resolve()
            if res_dir.is_file() and res_dir.name == "CURRENT":
                res_dir = (res_dir.parent / res_dir.read_text().strip()).resolve()
            elif (res_dir / "CURRENT").is_file() and not (res_dir / "meta.json").is_file():
                res_dir = (res_dir / (res_dir / "CURRENT").read_text().strip()).resolve()
            if res_dir != cur_dir:
                raise RuntimeError(
                    f"Refusing resume from non-CURRENT checkpoint {res_dir} into existing {out_dir} (CURRENT={cur_dir}). "
                    f"Use a fresh --out-dir to branch from an older generation."
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("planner", "acoustic"), required=True)
    p.add_argument("--planner-ckpt", type=Path, default=None, help="Frozen best_planner checkpoint (required for acoustic mode)")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--stop-at", type=int, default=None)
    p.add_argument("--seed", type=int, default=230301)
    p.add_argument("--target-frames", type=int, default=8192)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--full-train", action="store_true")
    p.add_argument("--pilot-ref-ckpt", type=Path, default=None, help="Verified pilot checkpoint whose lineage this full-train refit binds")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--fork-from", type=Path, default=None, help="Fork weights (resets step=0 & optimizer/disc for fresh stage tuning)")
    p.add_argument("--g1-start", type=int, default=20000)
    p.add_argument("--g2-start", type=int, default=32000)
    p.add_argument("--g1-ramp", type=int, default=1000)
    p.add_argument("--d-warmup", type=int, default=300)
    p.add_argument("--g2-ramp", type=int, default=2000)
    p.add_argument("--wave-crops", type=int, default=6)
    p.add_argument("--wave-every", type=int, default=1)
    p.add_argument("--curv-weight", type=float, default=0.10)
    p.add_argument("--fm-weight", type=float, default=2.0)
    p.add_argument("--adv-weight", type=float, default=0.08)
    p.add_argument("--d-lr", type=float, default=1.5e-4)
    p.add_argument("--g2-mel-l1-weight", type=float, default=1.0)
    p.add_argument("--g2-base-anchor-weight", type=float, default=None)
    p.add_argument("--dur-label-smoothing", type=float, default=0.03)
    p.add_argument("--dur-bias-weight", type=float, default=0.5)
    p.add_argument("--rms-std-weight", type=float, default=0.0)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    configure_runtime()
    steps = (20000 if args.mode == "planner" else 52000) if args.steps is None else args.steps
    warmup = (1000 if args.mode == "planner" else 1500) if args.warmup is None else args.warmup
    ema_decay = (0.998 if args.mode == "planner" else 0.999) if args.ema_decay is None else args.ema_decay
    val_every = (2000 if args.mode == "planner" else 4000) if args.val_every is None else args.val_every
    save_every = (2000 if args.mode == "planner" else 4000) if args.save_every is None else args.save_every
    stop_at = steps if args.stop_at is None else args.stop_at

    if args.resume is not None and args.fork_from is not None:
        raise ValueError("Pass at most one of --resume and --fork-from")
    if args.mode == "acoustic" and args.planner_ckpt is None and args.resume is None and args.fork_from is None:
        raise ValueError("--mode acoustic requires --planner-ckpt (or --resume / --fork-from)")
    if args.mode == "acoustic" and args.full_train and args.pilot_ref_ckpt is None and args.resume is None:
        raise ValueError("--mode acoustic --full-train requires --pilot-ref-ckpt binding a verified acoustic pilot")

    t0 = time.perf_counter()
    corpus = Stage2V3Corpus(full_train=args.full_train, device=args.device)
    print(
        f"Loaded Stage 2 v3 corpus in {time.perf_counter()-t0:.1f}s ({args.mode}): "
        f"train={len(corpus.train_items)}, cal={len(corpus.cal_items)}, "
        f"confirm={len(corpus.confirm_items)}, continuity={len(corpus.continuity_items)}",
        flush=True,
    )

    trainer = Stage2V3Trainer(
        prosody_stats=corpus.prosody_stats,
        mode=args.mode,
        planner_ckpt=args.planner_ckpt,
        seed=args.seed,
        total_steps=steps,
        target_frames=args.target_frames,
        lr=args.lr,
        min_lr_ratio=0.05 if args.mode == "planner" else 0.10,
        warmup_steps=warmup,
        ema_decay=ema_decay,
        full_train=args.full_train,
        g1_start=args.g1_start,
        g2_start=args.g2_start,
        g1_ramp_steps=args.g1_ramp,
        d_warmup_steps=args.d_warmup,
        g2_ramp_steps=args.g2_ramp,
        wave_crops=args.wave_crops,
        wave_every=args.wave_every,
        curv_weight=args.curv_weight,
        fm_weight=args.fm_weight,
        adv_weight=args.adv_weight,
        d_lr=args.d_lr,
        g2_mel_l1_weight=args.g2_mel_l1_weight,
        g2_base_anchor_weight=args.g2_base_anchor_weight,
        dur_label_smoothing=args.dur_label_smoothing,
        dur_bias_weight=args.dur_bias_weight,
        rms_std_weight=args.rms_std_weight,
        pilot_ref_ckpt=args.pilot_ref_ckpt,
        device=args.device,
        manifest_identities=corpus.manifest_identities(),
    )

    with writer_lock(args.out_dir):
        _check_run_dir_hygiene(args.out_dir, args.resume)
        if args.resume is not None:
            trainer.load_state(args.resume, strict_resume=True)
            _truncate_jsonl(args.out_dir / "train.jsonl", trainer.step)
            _truncate_jsonl(args.out_dir / "val.jsonl", trainer.step)
            print(f"Resumed strictly from {args.resume} at step {trainer.step}", flush=True)
        elif args.fork_from is not None:
            trainer.load_state(args.fork_from, strict_resume=False)
            print(f"Forked weights from {args.fork_from} -> fresh stage starting at step 0", flush=True)

        train_log = (args.out_dir / "train.jsonl").open("a")
        val_log = (args.out_dir / "val.jsonl").open("a")
        try:
            t_win = time.perf_counter()
            win_steps = 0
            while trainer.step < stop_at:
                batch = corpus.sample_length_bucket_batch(
                    trainer.np_rng,
                    device=trainer.device,
                    target_frames=args.target_frames,
                    jitter_prob=trainer.cfg["jitter_prob"],
                )
                is_log = ((trainer.step + 1) % args.log_every == 0) or ((trainer.step + 1) == stop_at)
                row = trainer.train_step(batch, measure_gn_ratio=is_log)
                win_steps += 1

                if is_log:
                    ms = 1000.0 * (time.perf_counter() - t_win) / max(1, win_steps)
                    eta_m = (stop_at - trainer.step) * (ms / 1000.0) / 60.0
                    vram = torch.cuda.max_memory_allocated(trainer.device) / 1e9 if torch.cuda.is_available() else 0.0
                    if args.mode == "planner":
                        print(
                            f"[s2v3-planner] step {trainer.step:6d}/{steps} "
                            f"dur={row['dur_loss']:.3f} uMAPE={100*row['dur_utt_mape']:.2f}% phr={row['phr_nll']:.3f} "
                            f"vbce={row['v_bce']:.3f} vAcc={row['v_acc']:.3f} f0={row['f0_nll']:.3f} "
                            f"lr={row['lr']:.2e} ms={ms:.1f} vram={vram:.2f}G eta={eta_m:.1f}m",
                            flush=True,
                        )
                    else:
                        w_str = ""
                        if row["mr_mel"] > 0.0:
                            w_str = f" mr={row['mr_mel']:.3f} curv={row['curv']:.3f} env={row['env']:.3f}"
                        if row["d_loss"] > 0.0:
                            w_str += f" D={row['d_loss']:.3f} fm={row['fm']:.3f} adv={row['adv']:.3f} gnR={row['gn_gan_ratio']:.2f}"
                        print(
                            f"[s2v3-{row['stage']}] step {trainer.step:6d}/{steps} "
                            f"l1={row['mel_l1']:.4f} dt={row['mel_dt']:.4f} df={row['mel_df']:.4f}"
                            f"{w_str} lr={row['lr']:.2e} ms={ms:.1f} vram={vram:.2f}G eta={eta_m:.1f}m",
                            flush=True,
                        )
                    train_log.write(json.dumps(row) + "\n")
                    train_log.flush()
                    t_win = time.perf_counter()
                    win_steps = 0

                is_milestone = (
                    (args.mode == "acoustic" and trainer.step in (args.g1_start, args.g2_start))
                    or (trainer.step == stop_at)
                )
                is_val = (trainer.step % val_every == 0) or is_milestone
                saved_best_planner = False
                if is_val:
                    v_cal = trainer.validate_split(corpus, corpus.cal_items, label="s2_cal")
                    v_con = trainer.validate_split(corpus, corpus.continuity_items, label="continuity")
                    for vr in (v_cal, v_con):
                        val_log.write(json.dumps(vr) + "\n")
                        if args.mode == "planner":
                            print(
                                f"  [VAL {vr['split']:10s} step={vr['step']}] "
                                f"score={vr['planner_score']:.3f} phr={vr['phr_nll']:.3f} vbce={vr['v_bce']:.3f} "
                                f"vAcc={vr['v_acc']:.3f} pMAE={vr['phone_mae']:.3f} wMAE={vr['word_mae']:.3f} "
                                f"uMAPE={vr['utt_mape_pct']:.2f}% bias={vr['utt_bias_pct']:+.2f}%",
                                flush=True,
                            )
                        else:
                            print(
                                f"  [VAL {vr['split']:10s} step={vr['step']}] "
                                f"OF_l1={vr['of_mel_l1']:.4f} vcL={vr['of_vc_low']:.3f} vcM={vr['of_vc_mid']:.3f} "
                                f"dt={vr['of_dt_all']:.3f} OP_l1={vr['op_mel_l1']:.4f}",
                                flush=True,
                            )
                    val_log.flush()

                    if args.mode == "planner" and (not args.full_train) and trainer.step >= 6000:
                        if v_cal["planner_score"] < trainer.best_planner_score:
                            trainer.best_planner_score = v_cal["planner_score"]
                            publish(args.out_dir, trainer.step, trainer.state_payload(corpus.prosody_stats), pin_name="best_planner")
                            print(f"  [PIN best_planner] step={trainer.step} s2_cal score={trainer.best_planner_score:.4f}", flush=True)
                            saved_best_planner = True

                if (trainer.step % save_every == 0) or is_milestone:
                    pin = None
                    if args.mode == "planner":
                        if trainer.step == steps:
                            pin = "best_planner" if args.full_train else "final"
                    else:
                        if trainer.step == args.g1_start and not args.full_train:
                            pin = "pilot_g0"
                        elif trainer.step == args.g2_start and not args.full_train:
                            pin = "pilot_g1"
                        elif trainer.step == steps:
                            pin = "final"
                    if not (saved_best_planner and pin is None):
                        publish(args.out_dir, trainer.step, trainer.state_payload(corpus.prosody_stats), pin_name=pin)
        finally:
            train_log.close()
            val_log.close()


if __name__ == "__main__":
    main()
