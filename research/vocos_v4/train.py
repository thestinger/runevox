"""Stage 1 v4 training driver: Hybrid Mel-ConvNeXt + SnakeBeta-MRF + istft16 (`snake_base` vs `snake_harm`)."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import random
import time

if __package__ != "research.vocos_v4":
    raise RuntimeError("Invoke Stage 1 v4 training as a package module: python -B -m research.vocos_v4.train")

import numpy as np
import torch

from .audit import audit_corpus
from .checkpoint import (
    GEN_RE,
    PTR_RE,
    SCHEMA,
    STAGING_RE,
    _cpu_tree,
    capture_identities,
    capture_rng,
    has_pin_at_step,
    load_checkpoint,
    publish,
    resolve_generation,
    restore_rng,
    writer_lock,
)
from .data import VocosCorpus
from .discriminators import CRITIC_WEIGHTS, VocosV4Discriminators
from .features import HOP_LENGTH, ola_consistency_metrics
from .losses import (
    HarmonicCurvatureLoss,
    MultiResSpectralLoss,
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
    sample_pair_aug,
)
from .model import GeneratorEMA, build_generator


def configure_runtime():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


@contextmanager
def frozen(module: torch.nn.Module):
    flags = [p.requires_grad for p in module.parameters()]
    module.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in zip(module.parameters(), flags, strict=True):
            p.requires_grad_(flag)


def hold_cosine_multiplier(step: int, warmup_steps: int, hold_until: int, total_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if step < hold_until:
        return 1.0
    progress = min(1.0, float(step - hold_until) / float(max(1, total_steps - hold_until)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def render_grouped_crops(model: torch.nn.Module, batch: dict, use_bf16: bool = True) -> torch.Tensor:
    scored_samples = batch["scored_frames"] * HOP_LENGTH
    bsz = batch["target"].shape[0]
    pieces, order = [], []
    for grp in batch["groups"]:
        wave = model(grp["mel"], use_bf16=use_bf16)
        starts = grp["core_starts"]
        if len(set(starts)) == 1:
            s0 = starts[0] * HOP_LENGTH
            core = wave[:, :, s0 : s0 + scored_samples]
        else:
            core = torch.stack(
                [wave[i, :, st * HOP_LENGTH : st * HOP_LENGTH + scored_samples] for i, st in enumerate(starts)], dim=0
            )
        pieces.append(core)
        order.append(grp["indices"])
    all_cores = torch.cat(pieces, dim=0)
    all_idx = torch.cat(order, dim=0)
    out = torch.empty((bsz, 1, scored_samples), dtype=all_cores.dtype, device=all_cores.device)
    out.index_copy_(0, all_idx, all_cores)
    return out


def _wn_row_grad_norm(conv_module: torch.nn.Module, row_idx: int) -> torch.Tensor:
    p_mod = conv_module.parametrizations.weight
    g0 = p_mod.original0.grad
    g1 = p_mod.original1.grad
    sq = torch.zeros((), device=p_mod.original1.device)
    if g0 is not None:
        sq = sq + g0[row_idx].square().sum()
    if g1 is not None:
        sq = sq + g1[row_idx].square().sum()
    return torch.sqrt(sq)


class VocosV4Trainer:
    def __init__(
        self,
        arm: str = "snake_base",
        seed: int = 220401,
        total_steps: int = 150000,
        batch_size: int = 16,
        scored_frames: int = 64,
        lr_g: float = 4e-4,
        lr_d: float = 2e-4,
        min_lr_ratio: float = 0.1,
        lr_warmup: int = 250,
        lr_hold_until: int = 40000,
        gan_start: int = 1000,
        gan_ramp_steps: int = 2000,
        mel_weight: float = 45.0,
        linear_weight: float = 1.0,
        fm_weight: float = 2.0,
        harm_weight: float | None = None,
        g_grad_clip: float = 2500.0,
        d_grad_clip: float = 750.0,
        ema_decay: float = 0.999,
        use_bf16: bool = True,
        device: str = "cuda:0",
        manifest_identities: dict[str, str] | None = None,
    ):
        if arm not in ("snake_base", "snake_harm"):
            raise ValueError(f"Unknown Stage 1 v4 arm: {arm!r}")
        if harm_weight is None:
            harm_weight = 2.0 if arm == "snake_harm" else 0.0
        self.startup_identities = capture_identities(manifest_identities=manifest_identities)
        self.cfg = dict(
            arm=arm,
            seed=seed,
            total_steps=total_steps,
            batch_size=batch_size,
            scored_frames=scored_frames,
            lr_g=lr_g,
            lr_d=lr_d,
            min_lr_ratio=min_lr_ratio,
            lr_warmup=lr_warmup,
            lr_hold_until=lr_hold_until,
            gan_start=gan_start,
            gan_ramp_steps=gan_ramp_steps,
            mel_weight=mel_weight,
            linear_weight=linear_weight,
            fm_weight=fm_weight,
            harm_weight=float(harm_weight),
            g_grad_clip=g_grad_clip,
            d_grad_clip=d_grad_clip,
            ema_decay=ema_decay,
            use_bf16=use_bf16,
        )
        self.device = torch.device(device)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        self.np_rng = np.random.default_rng(seed)

        # Bit-identical generator and critic initialization across snake_base and snake_harm.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.g = build_generator(arm).to(self.device)
        self.g_ema = GeneratorEMA(self.g, decay=ema_decay)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 1000)
            self.d = VocosV4Discriminators().to(self.device)
        self.spectral = MultiResSpectralLoss().to(self.device)
        self.harm_loss = HarmonicCurvatureLoss().to(self.device)

        fused = self.device.type == "cuda"
        self.opt_g = torch.optim.AdamW(self.g.parameters(), lr=lr_g, betas=(0.8, 0.99), eps=1e-8, weight_decay=0.0, fused=fused)
        self.opt_d = torch.optim.AdamW(self.d.parameters(), lr=lr_d, betas=(0.8, 0.99), eps=1e-8, weight_decay=0.0, fused=fused)
        self.sched_g = torch.optim.lr_scheduler.LambdaLR(
            self.opt_g, lr_lambda=lambda s: hold_cosine_multiplier(s, lr_warmup, lr_hold_until, total_steps, min_lr_ratio)
        )
        d_total = max(1, total_steps - gan_start)
        d_hold = max(lr_warmup, lr_hold_until - gan_start)
        self.sched_d = torch.optim.lr_scheduler.LambdaLR(
            self.opt_d, lr_lambda=lambda s: hold_cosine_multiplier(s, lr_warmup, d_hold, d_total, min_lr_ratio)
        )
        self.step_count = 0
        self.d_steps = 0
        self.best_val_mel = float("inf")

    def gan_ramp(self, step: int) -> float:
        start = self.cfg["gan_start"]
        if step < start:
            return 0.0
        return min(1.0, float(step - start + 1) / float(max(1, self.cfg["gan_ramp_steps"])))

    def train_step(self, batch: dict) -> dict:
        tick = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        use_bf16 = self.cfg["use_bf16"]
        target = batch["target"]
        bsz = target.shape[0]
        pair_scale = sample_pair_aug(bsz, self.np_rng, self.device)

        ramp = self.gan_ramp(self.step_count)
        gan_active = self.step_count >= self.cfg["gan_start"]
        fake = render_grouped_crops(self.g, batch, use_bf16=use_bf16)

        lr_d = self.opt_d.param_groups[0]["lr"]
        if gan_active:
            target_aug = target * pair_scale
            fake_aug_det = fake.detach() * pair_scale
            self.opt_d.zero_grad(set_to_none=True)
            real_logits, _ = self.d(target_aug, use_bf16=use_bf16)
            fake_logits, _ = self.d(fake_aug_det, use_bf16=use_bf16)
            d_loss = discriminator_hinge_loss(real_logits, fake_logits, critic_weights=CRITIC_WEIGHTS)
            d_loss.backward()
            d_norm = torch.nn.utils.clip_grad_norm_(self.d.parameters(), self.cfg["d_grad_clip"])
            if not (torch.isfinite(d_loss) and torch.isfinite(d_norm)):
                raise RuntimeError(f"Nonfinite D phase at step {self.step_count}")
            self.opt_d.step()
            self.sched_d.step()
            self.opt_d.zero_grad(set_to_none=True)
            self.d_steps += 1
            del real_logits, fake_logits, fake_aug_det
        else:
            target_aug = None
            d_loss = torch.zeros((), device=self.device)
            d_norm = torch.zeros((), device=self.device)

        self.opt_g.zero_grad(set_to_none=True)
        l_mel, l_linear, l_lin_log, l_lin_sc = self.spectral(fake, target)
        if self.cfg["harm_weight"] > 0.0:
            l_harm = self.harm_loss(fake, target)
        else:
            l_harm = torch.zeros((), device=self.device)
        if gan_active:
            fake_aug = fake * pair_scale
            with frozen(self.d):
                with torch.no_grad():
                    _, real_fmaps = self.d(target_aug, use_bf16=use_bf16)
                fake_logits_g, fake_fmaps = self.d(fake_aug, use_bf16=use_bf16)
            l_adv = generator_hinge_loss(fake_logits_g, critic_weights=CRITIC_WEIGHTS)
            l_fm = feature_matching_loss(real_fmaps, fake_fmaps, critic_weights=CRITIC_WEIGHTS)
            del real_fmaps, fake_fmaps, fake_logits_g, fake_aug
        else:
            l_adv = torch.zeros((), device=self.device)
            l_fm = torch.zeros((), device=self.device)

        g_loss = (
            self.cfg["mel_weight"] * l_mel
            + self.cfg["linear_weight"] * l_linear
            + self.cfg["harm_weight"] * l_harm
            + ramp * (self.cfg["fm_weight"] * l_fm + l_adv)
        )
        g_loss.backward()
        dc_row_norm = _wn_row_grad_norm(self.g.conv_post.conv, 0)
        nyq_row_norm = _wn_row_grad_norm(self.g.conv_post.conv, 15)
        g_norm = torch.nn.utils.clip_grad_norm_(self.g.parameters(), self.cfg["g_grad_clip"])
        if not (torch.isfinite(g_loss) and torch.isfinite(g_norm)):
            raise RuntimeError(f"Nonfinite G phase at step {self.step_count}")
        lr_g = self.opt_g.param_groups[0]["lr"]
        self.opt_g.step()
        self.sched_g.step()
        self.opt_g.zero_grad(set_to_none=True)

        self.step_count += 1
        if self.step_count <= self.cfg["gan_start"]:
            self.g_ema.copy_from(self.g)
        else:
            self.g_ema.update(self.g)

        scalars = (
            torch.stack([g_loss, d_loss, l_mel, l_linear, l_lin_log, l_lin_sc, l_harm, l_adv, l_fm, g_norm, d_norm, dc_row_norm, nyq_row_norm])
            .detach()
            .tolist()
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_gb = torch.cuda.max_memory_allocated(self.device) / 1e9
        else:
            peak_gb = 0.0
        ms = (time.perf_counter() - tick) * 1000.0
        return dict(
            step=self.step_count,
            g_loss=scalars[0],
            d_loss=scalars[1],
            l_mel=scalars[2],
            l_linear=scalars[3],
            l_lin_log=scalars[4],
            l_lin_sc=scalars[5],
            l_harm=scalars[6],
            l_adv=scalars[7],
            l_fm=scalars[8],
            g_norm=scalars[9],
            d_norm=scalars[10],
            g_clipped=scalars[9] > self.cfg["g_grad_clip"],
            d_clipped=scalars[10] > self.cfg["d_grad_clip"],
            head_dc_norm=scalars[11],
            head_nyq_norm=scalars[12],
            lr_g=lr_g,
            lr_d=lr_d,
            gan_ramp=ramp,
            step_ms=ms,
            peak_vram_gb=peak_gb,
        )

    def measure_in_conv_term_grad_norms(self, val_corpus: VocosCorpus) -> dict:
        """Diagnostic: measure separate weighted loss-term grad norms on `in_conv` without touching RNG or opt grads."""
        diag_rng = np.random.default_rng(700004)
        batch = val_corpus.sample_batch(
            min(4, self.cfg["batch_size"]),
            self.cfg["scored_frames"],
            diag_rng,
            self.device,
            left_ctx=self.g.left_context,
            right_ctx=self.g.right_context,
        )
        use_bf16 = self.cfg["use_bf16"]
        target = batch["target"]
        pre_params = list(self.g.in_conv.parameters())
        fake = render_grouped_crops(self.g, batch, use_bf16=use_bf16)
        l_mel, l_linear, _, _ = self.spectral(fake, target)
        l_harm = self.harm_loss(fake, target) if self.cfg["harm_weight"] > 0.0 else None
        ramp = self.gan_ramp(max(0, self.step_count - 1)) if self.step_count > 0 else self.gan_ramp(0)

        terms = [
            ("mel_weighted", self.cfg["mel_weight"] * l_mel),
            ("linear_weighted", self.cfg["linear_weight"] * l_linear),
        ]
        if l_harm is not None:
            terms.append(("harm_weighted", self.cfg["harm_weight"] * l_harm))
        if ramp > 0.0:
            with frozen(self.d):
                with torch.no_grad():
                    _, real_fmaps = self.d(target, use_bf16=use_bf16)
                fake_logits, fake_fmaps = self.d(fake, use_bf16=use_bf16)
            l_adv = generator_hinge_loss(fake_logits, critic_weights=CRITIC_WEIGHTS)
            l_fm = feature_matching_loss(real_fmaps, fake_fmaps, critic_weights=CRITIC_WEIGHTS)
            terms.append(("fm_weighted", ramp * self.cfg["fm_weight"] * l_fm))
            terms.append(("adv_weighted", ramp * l_adv))

        out = dict(mel_weighted=0.0, linear_weighted=0.0, harm_weighted=0.0, fm_weighted=0.0, adv_weighted=0.0)
        for idx, (name, loss_val) in enumerate(terms):
            grads = torch.autograd.grad(loss_val, pre_params, retain_graph=(idx < len(terms) - 1), allow_unused=False)
            norm = torch.sqrt(sum(g.detach().float().square().sum() for g in grads)).item()
            out[name] = float(norm)
        return out

    @torch.inference_mode()
    def evaluate(self, val_corpus: VocosCorpus, use_ema: bool = True) -> dict:
        model = self.g_ema.shadow if use_ema else self.g
        was_train = model.training
        model.eval()
        mel_vals, lin_vals, ola_rel, ola_pwr = [], [], [], []
        pairs, gt_units = [], []
        try:
            for utt in val_corpus.items:
                mel = utt.mel.unsqueeze(0).to(self.device)
                gt_np = utt.pcm16[: utt.frames * HOP_LENGTH].astype(np.float32) / np.float32(32768.0)
                gt = torch.from_numpy(gt_np).to(self.device)
                spec = model.predict_spectrum(mel, use_bf16=False)
                ola = ola_consistency_metrics(spec, n_fft=model.n_fft, hop_length=model.hop_length, window=model.window)
                ola_rel.append(ola["rel_complex_inconsistency"])
                ola_pwr.append(ola["interior_power_ratio_db"])
                pred = model(mel, use_bf16=False)[0, 0]
                lm, ll, _, _ = self.spectral(pred[None, None], gt[None, None])
                mel_vals.append(float(lm))
                lin_vals.append(float(ll))
                pairs.append((utt.id, pred.cpu().numpy(), gt_np))
                gt_units.append(gt_np)
        finally:
            model.train(was_train)

        tonal = audit_corpus(pairs, gt_unit_waves=gt_units)
        return dict(
            step=self.step_count,
            arm=self.cfg["arm"],
            use_ema=use_ema,
            val_mel_l1=float(np.mean(mel_vals)),
            val_linear=float(np.mean(lin_vals)),
            ola_rel_inconsistency=float(np.mean(ola_rel)),
            ola_power_ratio_db=float(np.mean(ola_pwr)),
            tonal_summary=tonal["summary"],
        )

    def snapshot(self) -> dict:
        return dict(
            schema=SCHEMA,
            step=self.step_count,
            d_steps=self.d_steps,
            best_val_mel=self.best_val_mel,
            cfg=self.cfg,
            identities=self.startup_identities,
            g=_cpu_tree(self.g.state_dict()),
            g_ema=_cpu_tree(self.g_ema.shadow.state_dict()),
            d=_cpu_tree(self.d.state_dict()),
            opt_g=_cpu_tree(self.opt_g.state_dict()),
            opt_d=_cpu_tree(self.opt_d.state_dict()),
            sched_g=self.sched_g.state_dict(),
            sched_d=self.sched_d.state_dict(),
            rng=capture_rng(self.np_rng),
        )

    def restore(self, state: dict):
        if state.get("cfg") != self.cfg:
            raise ValueError(f"Checkpoint config mismatch on resume: saved={state.get('cfg')} vs current={self.cfg}")
        self.g.load_state_dict(state["g"], strict=True)
        self.g_ema.shadow.load_state_dict(state["g_ema"], strict=True)
        self.d.load_state_dict(state["d"], strict=True)
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])
        self.sched_g.load_state_dict(state["sched_g"])
        self.sched_d.load_state_dict(state["sched_d"])
        self.step_count = int(state["step"])
        self.d_steps = int(state["d_steps"])
        self.best_val_mel = float(state.get("best_val_mel", float("inf")))
        restore_rng(state["rng"], self.np_rng)


def truncate_metrics(path: Path, max_step: int):
    if not path.exists():
        return
    with path.open("r+b") as f:
        while True:
            off = f.tell()
            line = f.readline()
            if not line:
                break
            bad = not line.endswith(b"\n")
            if not bad:
                try:
                    row = json.loads(line)
                    step = row.get("step") if isinstance(row, dict) else None
                    bad = type(step) is not int or step > max_step
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                    bad = True
            if bad:
                f.truncate(off)
                f.flush()
                os.fsync(f.fileno())
                break


def _has_val_at_step(val_path: Path, step: int) -> bool:
    if not val_path.exists():
        return False
    for line in val_path.read_bytes().splitlines():
        if not line:
            continue
        try:
            row = json.loads(line)
            if isinstance(row, dict) and row.get("step") == step:
                return True
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return False


def _run_validation_and_maybe_pin_best(out_dir: Path, vf, trainer: VocosV4Trainer, val_corpus: VocosCorpus):
    val = trainer.evaluate(val_corpus, use_ema=True)
    val["in_conv_term_grad_norms"] = trainer.measure_in_conv_term_grad_norms(val_corpus)
    vf.write(json.dumps(val, allow_nan=False) + "\n")
    vf.flush()
    os.fsync(vf.fileno())
    q2048 = val["tonal_summary"]["fft_2048"].get("quiet", {})
    l100 = val["tonal_summary"]["local_100ms"]
    curv = val["tonal_summary"]["harmonic_curvature"]["mean_weighted_err"]
    gn = val["in_conv_term_grad_norms"]
    print(
        f"  [VAL {trainer.cfg['arm']} step={trainer.step_count}] val_mel={val['val_mel_l1']:.4f} "
        f"val_lin={val['val_linear']:.4f} curv={curv:.3f} ola={val['ola_rel_inconsistency']:.3f} "
        f"q1378={q2048.get('mean_excess_1378_db', 0):+.2f}dB "
        f"q5512={q2048.get('mean_excess_5512_db', 0):+.2f}dB "
        f"q11025={q2048.get('mean_excess_11025_db', 0):+.2f}dB "
        f"6-11k={q2048.get('mean_band_6_11k_delta_db', 0):+.2f}dB "
        f"conf={l100['confirmed_tonal_events']} wh={l100['total_fricative_whistles_20_80ms']} "
        f"inG(m/l/h/fm/a)={gn['mel_weighted']:.1f}/{gn['linear_weighted']:.1f}/{gn['harm_weighted']:.1f}/{gn['fm_weighted']:.1f}/{gn['adv_weighted']:.1f}",
        flush=True,
    )
    if val["val_mel_l1"] < trainer.best_val_mel:
        trainer.best_val_mel = val["val_mel_l1"]
        publish(out_dir, trainer.snapshot(), pin_name="best_val")


def finalize_run_if_complete(
    out_dir: Path,
    val_path: Path,
    mf,
    vf,
    trainer: VocosV4Trainer,
    val_corpus: VocosCorpus,
    target_stop: int,
    total_steps: int,
):
    if trainer.step_count > target_stop:
        raise ValueError(f"Cannot finalize backward target_stop={target_stop} < restored step={trainer.step_count}")
    if trainer.step_count < target_stop:
        return
    if not _has_val_at_step(val_path, target_stop):
        _run_validation_and_maybe_pin_best(out_dir, vf, trainer, val_corpus)
    pin = "final" if target_stop == total_steps else f"pilot_{target_stop:06d}"
    if not has_pin_at_step(out_dir, pin, target_stop):
        mf.flush()
        os.fsync(mf.fileno())
        publish(out_dir, trainer.snapshot(), pin_name=pin)


def _cleanup_uncommitted_startup_artifacts(out_dir: Path):
    import shutil

    if (out_dir / "CURRENT").exists():
        return
    for p in list(out_dir.iterdir()):
        if STAGING_RE.fullmatch(p.name) or GEN_RE.fullmatch(p.name):
            if p.is_dir():
                shutil.rmtree(p)
        elif PTR_RE.fullmatch(p.name):
            p.unlink()


def prepare_run_directory(
    out_dir: Path, resume: Path | None, trainer: VocosV4Trainer, target_stop: int | None = None
) -> tuple[Path, Path]:
    metrics_path = out_dir / "metrics.jsonl"
    val_path = out_dir / "val.jsonl"

    if resume is not None:
        has_current = (out_dir / "CURRENT").exists()
        if not has_current:
            _cleanup_uncommitted_startup_artifacts(out_dir)
        existing = [p.name for p in out_dir.iterdir() if p.name not in (".lock", ".publish.lock")]
        if has_current:
            src_root, src_gen = resolve_generation(resume)
            dst_root, dst_gen = resolve_generation(out_dir)
            if src_root.resolve() != dst_root.resolve() or src_gen != dst_gen:
                raise ValueError(
                    "Cannot branch from an older/other checkpoint into an existing run directory; use a fresh --out-dir"
                )
        elif existing:
            raise ValueError(
                f"Cannot branch into non-fresh output directory {out_dir} ({existing[:5]}); use a new --out-dir"
            )
        state = load_checkpoint(resume, verify_code=True, expected_identities=trainer.startup_identities)
        if target_stop is not None and int(state["step"]) > target_stop:
            raise ValueError(f"Backward --stop-at {target_stop} is below restored checkpoint step {state['step']}")
        trainer.restore(state)
        if not has_current:
            publish(out_dir, trainer.snapshot(), pin_name="branch_start")
        truncate_metrics(metrics_path, trainer.step_count)
        truncate_metrics(val_path, trainer.step_count)
        print(f"Resumed {trainer.cfg['arm']} from {resume} at step {trainer.step_count}", flush=True)
    else:
        if not (out_dir / "CURRENT").exists():
            _cleanup_uncommitted_startup_artifacts(out_dir)
        existing = [p.name for p in out_dir.iterdir() if p.name not in (".lock", ".publish.lock")]
        if existing:
            raise ValueError(
                f"Output directory {out_dir} is not fresh ({existing[:5]}); pass --resume or use a new --out-dir"
            )
        publish(out_dir, trainer.snapshot(), pin_name="initial")
    return metrics_path, val_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("snake_base", "snake_harm"), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=150000, help="Full schedule horizon (stays fixed across pilot + continuation)")
    p.add_argument("--stop-at", type=int, default=None, help="Optional early stop step (e.g. 30000 for pilot)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--scored-frames", type=int, default=64)
    p.add_argument("--seed", type=int, default=220401)
    p.add_argument("--val-every", type=int, default=10000)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--pin-every", type=int, default=30000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--resume", type=Path)
    args = p.parse_args()

    target_stop = args.steps if args.stop_at is None else args.stop_at
    if not (1 <= target_stop <= args.steps):
        raise ValueError(f"--stop-at {target_stop} must be within [1, {args.steps}]")

    configure_runtime()
    with writer_lock(args.out_dir):
        t0 = time.monotonic()
        train_corpus = VocosCorpus("training", preload=True)
        val_corpus = VocosCorpus("validation", preload=True)
        if train_corpus.records_sha256 != val_corpus.records_sha256 or train_corpus.cohorts_sha256 != val_corpus.cohorts_sha256:
            raise ValueError("Training and validation corpora loaded mismatched manifest bytes")
        manifest_identities = {
            "manifest/training-records.jsonl": train_corpus.records_sha256,
            "manifest/cohorts.json": train_corpus.cohorts_sha256,
        }
        print(f"Loaded {len(train_corpus.items)} train + {len(val_corpus.items)} val utterances in {time.monotonic()-t0:.1f}s", flush=True)

        trainer = VocosV4Trainer(
            arm=args.arm,
            seed=args.seed,
            total_steps=args.steps,
            batch_size=args.batch_size,
            scored_frames=args.scored_frames,
            use_bf16=not args.no_bf16,
            manifest_identities=manifest_identities,
        )
        metrics_path, val_path = prepare_run_directory(args.out_dir, args.resume, trainer, target_stop=target_stop)
        left_ctx, right_ctx = trainer.g.left_context, trainer.g.right_context

        t_start = time.monotonic()
        start_step = trainer.step_count
        g_clip_window, d_clip_window = [], []
        with metrics_path.open("a", buffering=1) as mf, val_path.open("a", buffering=1) as vf:
            while trainer.step_count < target_stop:
                batch = train_corpus.sample_batch(
                    args.batch_size, args.scored_frames, trainer.np_rng, trainer.device, left_ctx=left_ctx, right_ctx=right_ctx
                )
                row = trainer.train_step(batch)
                g_clip_window.append(1.0 if row["g_clipped"] else 0.0)
                if trainer.step_count > trainer.cfg["gan_start"]:
                    d_clip_window.append(1.0 if row["d_clipped"] else 0.0)
                if trainer.step_count % args.log_every == 0 or trainer.step_count == target_stop or trainer.step_count == 1:
                    mf.write(json.dumps(row, allow_nan=False) + "\n")
                if trainer.step_count % 1000 == 0 or trainer.step_count == target_stop:
                    elapsed = time.monotonic() - t_start
                    done = max(1, trainer.step_count - start_step)
                    avg_ms = (elapsed / done) * 1000.0
                    eta_m = (target_stop - trainer.step_count) * avg_ms / 60000.0
                    gc_pct = 100.0 * (sum(g_clip_window[-1000:]) / max(1, len(g_clip_window[-1000:])))
                    dc_pct = 100.0 * (sum(d_clip_window[-1000:]) / max(1, len(d_clip_window[-1000:])))
                    print(
                        f"[{args.arm}] step {trainer.step_count:6d}/{target_stop} "
                        f"mel={row['l_mel']:.4f} lin={row['l_linear']:.4f} harm={row['l_harm']:.3f} "
                        f"D={row['d_loss']:.3f} adv={row['l_adv']:.3f} fm={row['l_fm']:.3f} "
                        f"gn={row['g_norm']:.1f}({gc_pct:.1f}%) dn={row['d_norm']:.1f}({dc_pct:.1f}%) "
                        f"dcG={row['head_dc_norm']:.1f} nyqG={row['head_nyq_norm']:.1f} ms={avg_ms:.1f} vram={row['peak_vram_gb']:.2f}G eta={eta_m:.1f}m",
                        flush=True,
                    )

                if trainer.step_count < target_stop:
                    if trainer.step_count % args.val_every == 0:
                        _run_validation_and_maybe_pin_best(args.out_dir, vf, trainer, val_corpus)
                    if trainer.step_count % args.pin_every == 0:
                        mf.flush()
                        os.fsync(mf.fileno())
                        publish(args.out_dir, trainer.snapshot(), pin_name=f"step_{trainer.step_count:06d}")
                    elif trainer.step_count % args.save_every == 0:
                        mf.flush()
                        os.fsync(mf.fileno())
                        publish(args.out_dir, trainer.snapshot(), pin_name=None)

            finalize_run_if_complete(args.out_dir, val_path, mf, vf, trainer, val_corpus, target_stop, args.steps)


if __name__ == "__main__":
    main()
