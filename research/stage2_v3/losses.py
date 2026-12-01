"""Stage 2 v3 losses: planner losses (3D phrase NLL, additive+bounded-rate duration, continuous shared-boundary voicing, rank-4 Woodbury F0), acoustic mel + equal-band df loss, short-window log-RMS envelope loss, and normalized frozen-v4 MPD/MRSD Hinge + layer-averaged FM losses."""
import math
import torch
import torch.nn.functional as F

from research.vocos_v4.discriminators import CRITIC_WEIGHTS
from research.vocos_v4.losses import (
    discriminator_hinge_loss,
    generator_hinge_loss,
)

from .features import (
    N_MELS,
    build_shared_boundary_voicing_knots,
)

_CRITIC_WEIGHT_SUM = float(sum(CRITIC_WEIGHTS))


def phrase_style_gaussian_nll(
    mean: torch.Tensor, L: torch.Tensor, target: torch.Tensor, has_pitch: torch.Tensor
) -> torch.Tensor:
    """Exact 3D Cholesky Gaussian NLL in FP32 over [med_f0, log_f0_span, med_rms]; marginalizes pitch dims when ~has_pitch."""
    losses = []
    if has_pitch.any():
        m3 = mean[has_pitch].float()
        L3 = L[has_pitch].float()
        t3 = target[has_pitch].float()
        z3 = torch.linalg.solve_triangular(L3, (t3 - m3).unsqueeze(-1), upper=False).squeeze(-1)
        logdet3 = torch.diagonal(L3, dim1=-2, dim2=-1).clamp_min(1e-6).log().sum(dim=-1)
        nll3 = 0.5 * z3.square().sum(dim=-1) + logdet3 + 1.5 * math.log(2.0 * math.pi)
        losses.append(nll3 / 3.0)
    if (~has_pitch).any():
        m1 = mean[~has_pitch, 2].float()
        L_sub = L[~has_pitch].float()
        cov = torch.bmm(L_sub, L_sub.transpose(-1, -2))
        var1 = cov[:, 2, 2].clamp_min(1e-6)
        t1 = target[~has_pitch, 2].float()
        nll1 = 0.5 * (t1 - m1).square() / var1 + 0.5 * torch.log(var1) + 0.5 * math.log(2.0 * math.pi)
        losses.append(nll1)
    return torch.cat(losses, dim=0).mean() if losses else mean.sum() * 0.0


def bounded_duration_loss(
    dur_logits: torch.Tensor,
    exp_dur: torch.Tensor,
    e_lex_pred: torch.Tensor,
    e_sep_pred: torch.Tensor,
    dur_gt: torch.Tensor,
    phone_mask: torch.Tensor,
    is_stress: torch.Tensor,
    is_sep: torch.Tensor,
    word_spans: list[list[tuple[int, int]]],
    label_smoothing: float = 0.03,
    bias_weight: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    """Mild frame-weighted CE + additive/bounded-rate lexical & separator budget + deployed total-frame MAPE & signed bias."""
    valid_nonstress = phone_mask & (~is_stress)
    targets_cls = (dur_gt - 1).clamp(0, dur_logits.shape[-1] - 1)
    ce_all = F.cross_entropy(
        dur_logits.transpose(1, 2),
        targets_cls,
        reduction="none",
        label_smoothing=float(label_smoothing),
    )
    frame_w = 1.0 + 0.05 * (dur_gt - 1).clamp(0, 16).float()
    w_mask = valid_nonstress.float() * frame_w
    ce = (ce_all * w_mask).sum() / w_mask.sum().clamp_min(1.0)

    # Deployed total-frame metric e = (P + E_lex + E_sep - T) / T
    P_valid = phone_mask.float().sum(dim=1)
    T_true = (dur_gt.float() * phone_mask.float()).sum(dim=1).clamp_min(1.0)
    dur_extra_pred = e_lex_pred.float() + e_sep_pred.float()
    rel_err = (P_valid + dur_extra_pred - T_true) / T_true
    utt_mape = rel_err.abs().mean()
    utt_bias = rel_err.mean().abs()

    # Separate lexical & separator extra-frame budget losses (normalized by T_true) + signed group bias control
    sep_valid = phone_mask & is_sep & (~is_stress)
    lex_valid = phone_mask & (~is_sep) & (~is_stress)
    e_lex_gt = ((dur_gt.float() - 1.0).clamp_min(0.0) * lex_valid.float()).sum(dim=1)
    e_sep_gt = ((dur_gt.float() - 1.0).clamp_min(0.0) * sep_valid.float()).sum(dim=1)
    lex_diff = (e_lex_pred.float() - e_lex_gt) / T_true
    sep_diff = (e_sep_pred.float() - e_sep_gt) / T_true
    group_loss = lex_diff.abs().mean() + sep_diff.abs().mean()
    group_bias = lex_diff.mean().abs() + sep_diff.mean().abs()

    # Auxiliary consistency on raw categorical expected sum + lexical word-total log ratio
    pred_utt_exp = (exp_dur.float() * phone_mask.float()).sum(dim=1).clamp_min(1.0)
    exp_utt_loss = (torch.log(pred_utt_exp) - torch.log(T_true)).abs().mean()

    word_terms = []
    for b, spans in enumerate(word_spans):
        for s, e in spans:
            pw = exp_dur[b, s:e].float().sum().clamp_min(1.0)
            tw = dur_gt[b, s:e].float().sum().clamp_min(1.0)
            word_terms.append((torch.log(pw) - torch.log(tw)).abs())
    word_loss = torch.stack(word_terms).mean() if word_terms else exp_dur.sum() * 0.0

    bw = float(bias_weight)
    total = ce + 0.5 * word_loss + 2.0 * utt_mape + bw * utt_bias + 1.0 * group_loss + 0.5 * bw * group_bias + 0.5 * exp_utt_loss
    return total, dict(
        dur_ce=float(ce.detach()),
        dur_word=float(word_loss.detach()),
        dur_utt_mape=float(utt_mape.detach()),
        dur_utt_bias=float(rel_err.mean().detach()),
        dur_group=float(group_loss.detach()),
    )


def continuous_voicing_bce_loss(
    v_knots: torch.Tensor,
    phone_idx: torch.Tensor,
    u_pos: torch.Tensor,
    voiced_frame_gt: torch.Tensor,
    frame_mask: torch.Tensor,
    phone_mask: torch.Tensor,
    dur_acoustic: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Frame-lattice BCE on shared-boundary continuous voicing logits + 0.25x agreeing-edge boundary BCE.

    Returns (total_voicing_loss, v_frame_logits [B, T]).
    """
    B, T = phone_idx.shape
    v_cont, edges = build_shared_boundary_voicing_knots(v_knots, phone_mask)
    gather_idx = phone_idx.unsqueeze(-1).expand(B, T, 3)
    vk = torch.gather(v_cont, 1, gather_idx)
    u = u_pos.float()
    t_lo = (2.0 * u).clamp(0.0, 1.0)
    t_hi = (2.0 * (u - 0.5)).clamp(0.0, 1.0)
    v_logits_f = torch.where(
        u <= 0.5,
        (1.0 - t_lo) * vk[:, :, 0] + t_lo * vk[:, :, 1],
        (1.0 - t_hi) * vk[:, :, 1] + t_hi * vk[:, :, 2],
    )

    fm = frame_mask.float()
    frame_bce = (
        F.binary_cross_entropy_with_logits(v_logits_f, voiced_frame_gt.float(), reduction="none") * fm
    ).sum() / fm.sum().clamp_min(1.0)

    # Interior boundary BCE wherever adjacent frames across a phone boundary share the same voicing label
    P = v_knots.shape[1]
    if P > 1:
        edge_valid = phone_mask[:, :-1] & phone_mask[:, 1:]  # [B, P-1]
        ends = torch.cumsum(dur_acoustic * phone_mask.long(), dim=1)  # [B, P]
        left_f_idx = (ends[:, :-1] - 1).clamp(0, T - 1)
        right_f_idx = ends[:, :-1].clamp(0, T - 1)
        v_gt_b = voiced_frame_gt.bool()
        v_l = torch.gather(v_gt_b, 1, left_f_idx)
        v_r = torch.gather(v_gt_b, 1, right_f_idx)
        agree = edge_valid & (v_l == v_r)
        if agree.any():
            edge_bce = (
                F.binary_cross_entropy_with_logits(edges, v_l.float(), reduction="none") * agree.float()
            ).sum() / agree.float().sum().clamp_min(1.0)
        else:
            edge_bce = edges.sum() * 0.0
    else:
        edge_bce = v_logits_f.sum() * 0.0

    return frame_bce + 0.25 * edge_bce, v_logits_f


def rms_knots_loss(
    rms_pred: torch.Tensor,
    rms_target: torch.Tensor,
    phone_mask: torch.Tensor,
    std_weight: float = 0.0,
) -> torch.Tensor:
    pm = phone_mask[:, :, None].float()
    denom = (pm.sum() * 2.0).clamp_min(1.0)
    base = (F.smooth_l1_loss(rms_pred.float(), rms_target.float(), reduction="none", beta=0.5) * pm).sum() / denom
    if float(std_weight) <= 0.0:
        return base
    # Per-utterance dynamic range (std) preservation over valid phones so predicted RMS doesn't compress pauses/peaks
    std_terms = []
    for b in range(rms_pred.shape[0]):
        m = phone_mask[b]
        if int(m.sum().item()) >= 4:
            sp = rms_pred[b, m].float().reshape(-1).std(unbiased=False)
            st = rms_target[b, m].float().reshape(-1).std(unbiased=False)
            std_terms.append((sp - st).abs())
    std_l = torch.stack(std_terms).mean() if std_terms else base * 0.0
    return base + float(std_weight) * std_l


def factor_gaussian_pitch_nll_and_posterior(
    f0_a: torch.Tensor,
    f0_B: torch.Tensor,
    f0_sigma: torch.Tensor,
    f0_target: torch.Tensor,
    f0_obs_mask: torch.Tensor,
    phone_mask: torch.Tensor,
    has_pitch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact masked rank-K Woodbury/Cholesky Gaussian NLL + posterior mean m [B, K] + adjacent-knot slope loss."""
    B_sz, P, _, K = f0_B.shape
    dev = f0_a.device
    eye_k = torch.eye(K, device=dev, dtype=torch.float32)

    nll_list = []
    slope_list = []
    z_post = torch.zeros((B_sz, K), device=dev, dtype=torch.float32)

    for b in range(B_sz):
        if not bool(has_pitch[b].item()):
            continue
        obs = (f0_obs_mask[b] & phone_mask[b, :, None]).reshape(-1)
        M = int(obs.sum().item())
        if M == 0:
            continue
        a_v = f0_a[b].float().reshape(-1)[obs]
        B_v = f0_B[b].float().reshape(-1, K)[obs]
        sig_v = f0_sigma[b].float().reshape(-1)[obs].clamp_min(0.05)
        q_v = f0_target[b].float().reshape(-1)[obs]

        r = q_v - a_v
        inv_var = 1.0 / (sig_v * sig_v)
        Bt_Dinv = B_v.transpose(0, 1) * inv_var[None, :]
        C = eye_k + torch.matmul(Bt_Dinv, B_v)
        L = torch.linalg.cholesky(C)
        rhs = torch.matmul(Bt_Dinv, r)
        u = torch.linalg.solve_triangular(L, rhs[:, None], upper=False).squeeze(-1)
        m = torch.linalg.solve_triangular(L.transpose(0, 1), u[:, None], upper=True).squeeze(-1)
        z_post[b] = m

        quad = ((r * r) * inv_var).sum() - (u * u).sum()
        logdet = (2.0 * torch.log(sig_v)).sum() + 2.0 * torch.diagonal(L).clamp_min(1e-6).log().sum()
        nll_b = 0.5 * (quad.clamp_min(0.0) + logdet + float(M) * math.log(2.0 * math.pi)) / float(M)
        nll_list.append(nll_b)

        if M >= 2:
            dq = q_v[1:] - q_v[:-1]
            da = a_v[1:] - a_v[:-1]
            post_v = a_v + torch.matmul(B_v, m)
            dp = post_v[1:] - post_v[:-1]
            sl_b = 0.5 * F.smooth_l1_loss(da, dq, beta=0.25) + 0.5 * F.smooth_l1_loss(dp, dq, beta=0.25)
            slope_list.append(sl_b)

    nll_loss = torch.stack(nll_list).mean() if nll_list else f0_a.sum() * 0.0
    slope_loss = torch.stack(slope_list).mean() if slope_list else f0_a.sum() * 0.0
    return nll_loss, slope_loss, z_post


def acoustic_mel_loss(
    y_hat: torch.Tensor,
    mel_std: torch.Tensor,
    frame_mask: torch.Tensor,
    l1_weight: float = 1.0,
    dt_weight: float = 0.25,
    df_weight: float = 0.30,
) -> tuple[torch.Tensor, dict]:
    """l1_weight * L1 + dt_weight * L1(Delta_t) + df_weight * equal-band L1(Delta_f) over low/mid/high."""
    yh = y_hat.float()
    yt = mel_std.float()
    fm = frame_mask[:, None, :].float()
    denom = (fm.sum() * float(N_MELS)).clamp_min(1.0)
    l1 = ((yh - yt).abs() * fm).sum() / denom

    dm = (frame_mask[:, 1:] & frame_mask[:, :-1])[:, None, :].float()
    denom_dt = (dm.sum() * float(N_MELS)).clamp_min(1.0)
    l1_dt = (((yh[:, :, 1:] - yh[:, :, :-1]) - (yt[:, :, 1:] - yt[:, :, :-1])).abs() * dm).sum() / denom_dt

    df_p = yh[:, 1:, :] - yh[:, :-1, :]  # [B, 99, T]
    df_t = yt[:, 1:, :] - yt[:, :-1, :]
    df_err = (df_p - df_t).abs() * fm
    fm_sum = fm.sum().clamp_min(1.0)
    # Equal-band df weighting across low (0..35 -> 35 diffs), mid (36..69 -> 33 diffs), high (70..99 -> 29 diffs)
    df_low = df_err[:, :35, :].sum() / (fm_sum * 35.0)
    df_mid = df_err[:, 36:69, :].sum() / (fm_sum * 33.0)
    df_hi = df_err[:, 70:99, :].sum() / (fm_sum * 29.0)
    l1_df = (df_low + df_mid + df_hi) / 3.0

    total = float(l1_weight) * l1 + float(dt_weight) * l1_dt + float(df_weight) * l1_df
    return total, dict(
        mel_l1=float(l1.detach()),
        mel_dt=float(l1_dt.detach()),
        mel_df=float(l1_df.detach()),
        mel_df_low=float(df_low.detach()),
        mel_df_mid=float(df_mid.detach()),
    )


def log_rms_envelope_loss(
    wav_pred: torch.Tensor,
    wav_ref: torch.Tensor,
    win_len: int = 256,
    hop_len: int = 64,
) -> torch.Tensor:
    """Short-window (2.9 ms hop) log-RMS envelope + delta-envelope L1 loss to suppress frame-edge micro-dips."""
    with torch.autocast(wav_pred.device.type, enabled=False):
        p = wav_pred[:, 0].float() if wav_pred.ndim == 3 else wav_pred.float()
        t = wav_ref[:, 0].float() if wav_ref.ndim == 3 else wav_ref.float()
        if p.shape[-1] < win_len:
            return p.sum() * 0.0
        fp = p.unfold(-1, win_len, hop_len)
        ft = t.unfold(-1, win_len, hop_len)
        ep = 0.5 * torch.log(fp.square().mean(dim=-1) + 1e-8)
        with torch.no_grad():
            et = 0.5 * torch.log(ft.square().mean(dim=-1) + 1e-8)
        l_e = (ep - et).abs().mean()
        if ep.shape[-1] > 1:
            l_de = ((ep[:, 1:] - ep[:, :-1]) - (et[:, 1:] - et[:, :-1])).abs().mean()
            return l_e + 0.5 * l_de
        return l_e


def stage2_hinge_d_loss(real_logits: list[torch.Tensor], fake_logits: list[torch.Tensor]) -> torch.Tensor:
    """Normalized VocosV4 MPD+MRSD discriminator hinge loss (divided by sum(CRITIC_WEIGHTS) = 6.5)."""
    return discriminator_hinge_loss(real_logits, fake_logits, CRITIC_WEIGHTS) / _CRITIC_WEIGHT_SUM


def stage2_hinge_g_loss(fake_logits: list[torch.Tensor]) -> torch.Tensor:
    """Normalized VocosV4 MPD+MRSD generator hinge loss (divided by sum(CRITIC_WEIGHTS) = 6.5)."""
    return generator_hinge_loss(fake_logits, CRITIC_WEIGHTS) / _CRITIC_WEIGHT_SUM


def stage2_fm_loss(real_fmaps: list[list[torch.Tensor]], fake_fmaps: list[list[torch.Tensor]]) -> torch.Tensor:
    """Layer-averaged & critic-weight-normalized feature matching loss over VocosV4 MPD+MRSD."""
    critic_terms = []
    for w, r_layers, f_layers in zip(CRITIC_WEIGHTS, real_fmaps, fake_fmaps, strict=True):
        layer_terms = [(r.detach().float() - f.float()).abs().mean() for r, f in zip(r_layers, f_layers, strict=True)]
        critic_terms.append((w / _CRITIC_WEIGHT_SUM) * torch.stack(layer_terms).mean())
    return torch.stack(critic_terms).sum()
