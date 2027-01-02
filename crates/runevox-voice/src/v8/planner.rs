//! `RuneVox` v8 multi-speaker phone-rate planner (`PhonePlannerV8(ProsodyFlow)` +
//! `AcousticPhoneAdapterV8` + shared physical prosody coordinates + `trunk.in_proj_phone`).

use runevox_model::Archive;

use crate::kernels::{
    Epilogue, LinearLayer, PackedLinear, depthwise_conv1d_tm, rmsnorm_unit_rows,
    rmsnorm_weighted_rows, silu_inplace, softplus, transpose_dw_weights,
};
use crate::planner::{
    ContinuityStep, MAX_FLOW_STEPS, MAX_PHONES, NATIVE_PITCH_MAX, NATIVE_PITCH_MIN, PhrasePlan,
    PlanError, PlanNoise, PlanOptions, RequestProsody, allocate_group_bounded_durations,
    build_acoustic_knot_spans, build_frame_expansion_indices, compute_scaled_budgets,
    extract_phone_side_features, interpolate_and_morph_voicing, render_shared_knots,
    splitmix64_normal_pair,
};
use crate::schema::{MAX_DURATION, SIDE_FEAT_DIM, SchemaError, VOCAB_SIZE, load_linear_layer, read_f32_tensor};
use crate::v8::schema::{TRUNK_DIM_V8, VoicePackV8};

const PLANNER_DIM: usize = 192;
const PLANNER_EXP: usize = 512;
const PLANNER_HEADS: usize = 6;
const FLOW_DIM: usize = 128;
const FLOW_EXP: usize = 256;
const FLOW_HEADS: usize = 4;
const ADAPTER_DIM: usize = 192;
const ADAPTER_EXP: usize = 384;
const SPACE_ID: u16 = 16;
const STRESS_PRIMARY_ID: u16 = 156;
const STRESS_SECONDARY_ID: u16 = 157;
const MAX_TEMP: f32 = 4.0;
const MAX_LATENT_ABS: f32 = 16.0;

// Shared global physical prosody coordinates (matching `model_v8.py`)
const GLOBAL_F0_MEAN_ST: f32 = 18.0;
const GLOBAL_F0_STD_ST: f32 = 6.0;
const GLOBAL_RMS_MEAN: f32 = -3.2;
const GLOBAL_RMS_STD: f32 = 1.4;
const F0_REF_HZ: f64 = 55.0;
const F0_MIN_HZ_V8: f64 = 50.0;
const F0_MAX_HZ_V8: f64 = 550.0;
const F0_KNOT_SCALE_ST: f32 = 4.0;
const RMS_KNOT_SCALE: f32 = 1.0;

/// Pre-folded planner & adapter voice controls computed once when preparing a `.rvvoice` pack.
#[derive(Clone, Debug)]
pub struct PreparedPlannerVoice {
    /// Voice prosody calibration `[mu_mean, mu_std, rmed_mean, rmed_std, f0_p005, f0_p995, post_gain, reserved]`.
    pub calib: [f32; 8],
    /// Duration head hidden bias `[192]`.
    pub dur_bias: Vec<f32>,
    /// Phrase baseline head hidden bias `[96]`.
    pub phrase_bias: Vec<f32>,
    /// Voicing head hidden bias `[192]`.
    pub v_bias: Vec<f32>,
    /// `ProsodyFlow` time-conditioning bias `[128]`.
    pub flow_g_bias: Vec<f32>,
    /// Acoustic phone adapter input bias `[192]`.
    pub ad_in_bias: Vec<f32>,
    /// Pre-multiplied `adapter.out_norm[c] * voice.ad_out_scale[c]` (`[192]`).
    pub ad_out_eff_scale: Vec<f32>,
    /// Acoustic phone adapter output bias `[192]`.
    pub ad_out_bias: Vec<f32>,
}

struct SymmetricConvBlock {
    dim: usize,
    dilation: usize,
    dw_tap_major: Vec<f32>,
    pw1: LinearLayer,
    pw2: LinearLayer,
}

struct RoPeAttnBlock {
    dim: usize,
    heads: usize,
    head_dim: usize,
    qkv: LinearLayer,
    out_proj: LinearLayer,
    ff1: LinearLayer,
    ff2: LinearLayer,
}

struct AdaLnConvBlock {
    dilation: usize,
    norm: Vec<f32>,
    dw_tap_major: Vec<f32>,
    pw1: LinearLayer,
    pw2: LinearLayer,
    ada: PackedLinear,
}

struct ProsodyFlowV8 {
    cond_proj: PackedLinear,
    y_in: PackedLinear,
    t_mlp_0: PackedLinear,
    t_mlp_2: PackedLinear,
    t_freqs: [f32; 16],
    conv_blocks: [AdaLnConvBlock; 3],
    attn_ada: PackedLinear,
    attn_block: RoPeAttnBlock,
    out_proj: PackedLinear,
}

struct AdapterLoopPass {
    dilation: usize,
    dw_tap_major: Vec<f32>,
    res_gate: [f32; ADAPTER_DIM],
}

/// Immutable packed weights for `PhonePlannerV8(ProsodyFlow)` + `AcousticPhoneAdapterV8` + `trunk.in_proj_phone`.
pub struct Stage2PlannerV8 {
    emb: Vec<f32>,
    side_proj: PackedLinear,
    conv0: SymmetricConvBlock,
    conv1: SymmetricConvBlock,
    conv2: SymmetricConvBlock,
    attn0: RoPeAttnBlock,
    attn1: RoPeAttnBlock,
    rope_inv_freq: [f32; 16],
    final_norm: Vec<f32>,
    dur_fc1: LinearLayer,
    dur_proj: PackedLinear,
    phrase_fc1: PackedLinear,
    phrase_fc2: PackedLinear,
    v_fc1: PackedLinear,
    v_proj: PackedLinear,
    eos_emb: Vec<f32>,
    flow: ProsodyFlowV8,
    ad_h_proj: LinearLayer,
    ad_emb_proj: Vec<f32>,
    ad_side_proj: PackedLinear,
    ad_pw1: LinearLayer,
    ad_pw2: LinearLayer,
    ad_passes: Box<[AdapterLoopPass; 3]>,
    ad_out_norm: Vec<f32>,
    ac_in_proj_phone: LinearLayer,
}

impl Stage2PlannerV8 {
    /// Loads and packs `PhonePlannerV8` + `AcousticPhoneAdapterV8` from a validated v8 base archive.
    ///
    /// # Errors
    ///
    /// Returns a schema error if any required tensor is missing or invalid.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn from_archive(archive: &Archive<'_>) -> Result<Self, SchemaError> {
        let rd = |name: &str| read_f32_tensor(archive, name);
        let load_fp32 = |name: &str,
                         bias_name: Option<&str>,
                         out_d: usize,
                         in_d: usize|
         -> Result<PackedLinear, SchemaError> {
            let w = rd(name)?;
            let b = bias_name.map(rd).transpose()?;
            Ok(PackedLinear::pack(&w, b.as_deref(), out_d, in_d))
        };

        let emb = rd("planner.emb")?;
        let side_proj = load_fp32("planner.side_proj", None, PLANNER_DIM, SIDE_FEAT_DIM)?;

        let load_conv = |i: usize, dil: usize| -> Result<SymmetricConvBlock, SchemaError> {
            Ok(SymmetricConvBlock {
                dim: PLANNER_DIM,
                dilation: dil,
                dw_tap_major: transpose_dw_weights(
                    &rd(&format!("planner.conv.{i}.dw"))?,
                    PLANNER_DIM,
                    5,
                ),
                pw1: load_linear_layer(
                    archive,
                    &format!("planner.conv.{i}.pw1"),
                    None,
                    PLANNER_EXP,
                    PLANNER_DIM,
                )?,
                pw2: load_linear_layer(
                    archive,
                    &format!("planner.conv.{i}.pw2"),
                    None,
                    PLANNER_DIM,
                    PLANNER_EXP,
                )?,
            })
        };
        let conv0 = load_conv(0, 1)?;
        let conv1 = load_conv(1, 2)?;
        let conv2 = load_conv(2, 4)?;

        let load_attn = |prefix: &str,
                         dim: usize,
                         heads: usize,
                         exp: usize|
         -> Result<RoPeAttnBlock, SchemaError> {
            Ok(RoPeAttnBlock {
                dim,
                heads,
                head_dim: dim / heads,
                qkv: load_linear_layer(archive, &format!("{prefix}.qkv"), None, 3 * dim, dim)?,
                out_proj: load_linear_layer(archive, &format!("{prefix}.out_proj"), None, dim, dim)?,
                ff1: load_linear_layer(archive, &format!("{prefix}.ff1"), None, exp, dim)?,
                ff2: load_linear_layer(archive, &format!("{prefix}.ff2"), None, dim, exp)?,
            })
        };
        let attn0 = load_attn("planner.attn.0", PLANNER_DIM, PLANNER_HEADS, PLANNER_EXP)?;
        let attn1 = load_attn("planner.attn.1", PLANNER_DIM, PLANNER_HEADS, PLANNER_EXP)?;

        let rope_vec = rd("planner.rope_inv_freq")?;
        let mut rope_inv_freq = [0.0_f32; 16];
        rope_inv_freq.copy_from_slice(&rope_vec);

        let final_norm = rd("planner.final_norm")?;
        let dur_fc1 = load_linear_layer(archive, "planner.dur_fc1", None, PLANNER_DIM, PLANNER_DIM)?;
        let dur_proj = load_fp32("planner.dur_proj", None, MAX_DURATION, PLANNER_DIM)?;
        let phrase_fc1 = load_fp32("planner.phrase_fc1", None, 96, 2 * PLANNER_DIM + 4)?;
        let phrase_fc2 = load_fp32("planner.phrase_fc2", None, 7, 96)?;
        let v_fc1 = load_fp32("planner.v_fc1", None, PLANNER_DIM, PLANNER_DIM + 2)?;
        let v_proj = load_fp32("planner.v_proj_w", Some("planner.v_proj_b"), 3, PLANNER_DIM)?;
        let eos_emb = rd("planner.eos_emb")?;

        let tf_vec = rd("planner.flow.t_freqs")?;
        let mut t_freqs = [0.0_f32; 16];
        t_freqs.copy_from_slice(&tf_vec);
        let load_fl_conv = |i: usize, dil: usize| -> Result<AdaLnConvBlock, SchemaError> {
            Ok(AdaLnConvBlock {
                dilation: dil,
                norm: rd(&format!("planner.flow.conv.{i}.norm"))?,
                dw_tap_major: transpose_dw_weights(
                    &rd(&format!("planner.flow.conv.{i}.dw"))?,
                    FLOW_DIM,
                    5,
                ),
                pw1: load_linear_layer(
                    archive,
                    &format!("planner.flow.conv.{i}.pw1"),
                    None,
                    FLOW_EXP,
                    FLOW_DIM,
                )?,
                pw2: load_linear_layer(
                    archive,
                    &format!("planner.flow.conv.{i}.pw2"),
                    None,
                    FLOW_DIM,
                    FLOW_EXP,
                )?,
                ada: load_fp32(
                    &format!("planner.flow.conv.{i}.ada_w"),
                    Some(&format!("planner.flow.conv.{i}.ada_b")),
                    3 * FLOW_DIM,
                    FLOW_DIM,
                )?,
            })
        };
        let flow = ProsodyFlowV8 {
            cond_proj: load_fp32("planner.flow.cond_proj", None, FLOW_DIM, PLANNER_DIM + 3)?,
            y_in: load_fp32("planner.flow.y_in_w", Some("planner.flow.y_in_b"), FLOW_DIM, 4)?,
            t_mlp_0: load_fp32(
                "planner.flow.t_mlp_0_w",
                Some("planner.flow.t_mlp_0_b"),
                FLOW_DIM,
                34,
            )?,
            t_mlp_2: load_fp32(
                "planner.flow.t_mlp_2_w",
                Some("planner.flow.t_mlp_2_b"),
                FLOW_DIM,
                FLOW_DIM,
            )?,
            t_freqs,
            conv_blocks: [load_fl_conv(0, 1)?, load_fl_conv(1, 2)?, load_fl_conv(2, 4)?],
            attn_ada: load_fp32(
                "planner.flow.attn.ada_w",
                Some("planner.flow.attn.ada_b"),
                2 * FLOW_DIM,
                FLOW_DIM,
            )?,
            attn_block: load_attn("planner.flow.attn", FLOW_DIM, FLOW_HEADS, FLOW_EXP)?,
            out_proj: load_fp32(
                "planner.flow.out_proj_w",
                Some("planner.flow.out_proj_b"),
                4,
                FLOW_DIM,
            )?,
        };

        let ad_h_proj =
            load_linear_layer(archive, "adapter.h_proj", None, ADAPTER_DIM, PLANNER_DIM)?;
        let ad_emb_proj = rd("adapter.emb_proj")?;
        let ad_side_proj = load_fp32("adapter.side_proj", None, ADAPTER_DIM, SIDE_FEAT_DIM)?;
        let ad_pw1 = load_linear_layer(archive, "adapter.pw1", None, ADAPTER_EXP, ADAPTER_DIM)?;
        let ad_pw2 = load_linear_layer(archive, "adapter.pw2", None, ADAPTER_DIM, ADAPTER_EXP)?;
        let load_pass = |idx: usize, dilation: usize| -> Result<AdapterLoopPass, SchemaError> {
            let dw = transpose_dw_weights(
                &rd(&format!("adapter.pass.{idx}.dw"))?,
                ADAPTER_DIM,
                5,
            );
            let g_vec = rd(&format!("adapter.pass.{idx}.gate"))?;
            let mut res_gate = [0.0_f32; ADAPTER_DIM];
            res_gate.copy_from_slice(&g_vec);
            Ok(AdapterLoopPass {
                dilation,
                dw_tap_major: dw,
                res_gate,
            })
        };
        let ad_passes = Box::new([load_pass(0, 1)?, load_pass(1, 2)?, load_pass(2, 4)?]);
        let ad_out_norm = rd("adapter.out_norm")?;
        let ac_in_proj_phone =
            load_linear_layer(archive, "trunk.in_proj_phone", None, TRUNK_DIM_V8, ADAPTER_DIM)?;

        Ok(Self {
            emb,
            side_proj,
            conv0,
            conv1,
            conv2,
            attn0,
            attn1,
            rope_inv_freq,
            final_norm,
            dur_fc1,
            dur_proj,
            phrase_fc1,
            phrase_fc2,
            v_fc1,
            v_proj,
            eos_emb,
            flow,
            ad_h_proj,
            ad_emb_proj,
            ad_side_proj,
            ad_pw1,
            ad_pw2,
            ad_passes,
            ad_out_norm,
            ac_in_proj_phone,
        })
    }

    /// Pre-folds `adapter.out_norm` with the voice's `ad_out_scale` once at voice load time.
    #[must_use]
    pub fn prepare_voice(&self, pack: &VoicePackV8) -> PreparedPlannerVoice {
        let ad_out_eff_scale: Vec<f32> = self
            .ad_out_norm
            .iter()
            .zip(&pack.ad_out_scale)
            .map(|(&nw, &s)| nw * s)
            .collect();
        PreparedPlannerVoice {
            calib: pack.calib,
            dur_bias: pack.dur_bias.clone(),
            phrase_bias: pack.phrase_bias.clone(),
            v_bias: pack.v_bias.clone(),
            flow_g_bias: pack.flow_g_bias.clone(),
            ad_in_bias: pack.ad_in_bias.clone(),
            ad_out_eff_scale,
            ad_out_bias: pack.ad_out_bias.clone(),
        }
    }

    /// Plans one phrase for `voice` using deterministic `SplitMix64` noise.
    ///
    /// # Errors
    ///
    /// Rejects invalid phones, options, or noise values.
    #[allow(clippy::too_many_lines)]
    pub fn plan(
        &self,
        phones: &[u16],
        voice: &PreparedPlannerVoice,
        opts: PlanOptions,
        noise: PlanNoise,
        continuity: Option<(&mut RequestProsody, ContinuityStep)>,
        flow_y0_override: Option<&[f32]>,
    ) -> Result<PhrasePlan, PlanError> {
        Self::validate_inputs(phones, opts, noise, flow_y0_override)?;
        let p_len = phones.len();

        let side_feats = extract_phone_side_features(phones);
        let is_stress: Vec<bool> = phones
            .iter()
            .map(|&pid| pid == STRESS_PRIMARY_ID || pid == STRESS_SECONDARY_ID)
            .collect();
        let is_sep: Vec<bool> = phones
            .iter()
            .map(|&pid| pid == SPACE_ID || (1..=15).contains(&pid))
            .collect();

        // 1. Pure linguistic phone encoder (100% speaker-free):
        //    emb + side_proj -> conv0(d=1) -> conv1(d=2) -> conv2(d=4) -> attn0 -> attn1 -> final_norm.
        let mut x = vec![0.0_f32; p_len * PLANNER_DIM];
        self.side_proj
            .forward(&side_feats, p_len, &mut x, false, Epilogue::None);
        for (i, &pid) in phones.iter().enumerate() {
            let e_row = &self.emb[pid as usize * PLANNER_DIM..(pid as usize + 1) * PLANNER_DIM];
            let x_row = &mut x[i * PLANNER_DIM..(i + 1) * PLANNER_DIM];
            for (dst, &ev) in x_row.iter_mut().zip(e_row) {
                *dst += ev;
            }
        }

        let mut norm_buf = vec![0.0_f32; p_len * PLANNER_DIM];
        let mut padded = vec![0.0_f32; (p_len + 16) * PLANNER_DIM];
        let mut dw_out = vec![0.0_f32; p_len * PLANNER_DIM];
        let mut ff_mid = vec![0.0_f32; p_len * PLANNER_EXP];
        let mut qkv = vec![0.0_f32; p_len * 3 * PLANNER_DIM];
        let mut ctx_buf = vec![0.0_f32; p_len * PLANNER_DIM];
        let mut scores = vec![0.0_f32; p_len * p_len];
        let mut i8_quant = vec![0_i8; p_len * PLANNER_EXP];
        let mut i8_scales = vec![0.0_f32; p_len];
        let phone_rope = RopeTable::new(&self.rope_inv_freq, p_len);

        for conv in [&self.conv0, &self.conv1, &self.conv2] {
            run_symmetric_conv_block(
                conv,
                &mut x,
                p_len,
                &mut norm_buf,
                &mut padded,
                &mut dw_out,
                &mut ff_mid,
                &mut i8_quant,
                &mut i8_scales,
            );
        }
        for attn in [&self.attn0, &self.attn1] {
            run_rope_attn_block(
                attn,
                &phone_rope,
                &mut x,
                p_len,
                &mut norm_buf,
                &mut qkv,
                &mut ctx_buf,
                &mut scores,
                &mut ff_mid,
                &mut i8_quant,
                &mut i8_scales,
            );
        }

        let mut h_phone = vec![0.0_f32; p_len * PLANNER_DIM];
        rmsnorm_weighted_rows(&x, &mut h_phone, p_len, PLANNER_DIM, 1e-5, &self.final_norm);

        // 2. Speaker-modulated duration head (`silu(dur_fc1(h_phone) + dur_bias)`).
        let mut dur_h = vec![0.0_f32; p_len * PLANNER_DIM];
        self.dur_fc1.forward_with_scratch(
            &h_phone,
            p_len,
            &mut dur_h,
            false,
            Epilogue::None,
            &mut i8_quant,
            &mut i8_scales,
        );
        for row in dur_h.as_chunks_mut::<PLANNER_DIM>().0 {
            for (d, &b) in row.iter_mut().zip(&voice.dur_bias) {
                *d += b;
            }
        }
        silu_inplace(&mut dur_h);
        let mut dur_logits = vec![0.0_f32; p_len * MAX_DURATION];
        self.dur_proj
            .forward(&dur_h, p_len, &mut dur_logits, false, Epilogue::None);

        #[allow(clippy::cast_precision_loss)]
        let exp_dur: Vec<f32> = (0..p_len)
            .map(|i| {
                let row = &dur_logits[i * MAX_DURATION..(i + 1) * MAX_DURATION];
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0_f32;
                let mut arith = 0.0_f32;
                for (k, &v) in row.iter().enumerate() {
                    let e = libm::expf(v - max_v);
                    sum_e += e;
                    arith = e.mul_add((k + 1) as f32, arith);
                }
                arith / sum_e
            })
            .collect();

        // 3. Speaker-modulated phrase baseline head (`silu(phrase_fc1(inp) + phrase_bias)`).
        let mut pb_in = [0.0_f32; 2 * PLANNER_DIM + 4];
        #[allow(clippy::cast_precision_loss)]
        let denom = (p_len as f32).max(1.0);
        for i in 0..p_len {
            let row = &h_phone[i * PLANNER_DIM..(i + 1) * PLANNER_DIM];
            for (dst, &v) in pb_in[..PLANNER_DIM].iter_mut().zip(row) {
                *dst += v;
            }
        }
        for v in &mut pb_in[..PLANNER_DIM] {
            *v /= denom;
        }
        pb_in[PLANNER_DIM..2 * PLANNER_DIM]
            .copy_from_slice(&h_phone[(p_len - 1) * PLANNER_DIM..p_len * PLANNER_DIM]);
        pb_in[2 * PLANNER_DIM] = libm::logf(denom) / libm::logf(256.0);
        #[allow(clippy::cast_precision_loss)]
        let stress_cnt = is_stress.iter().filter(|&&b| b).count() as f32;
        let space_cnt: f32 = (0..p_len).map(|i| side_feats[i * SIDE_FEAT_DIM + 4]).sum();
        let punct_cnt: f32 = (0..p_len).map(|i| side_feats[i * SIDE_FEAT_DIM + 5]).sum();
        pb_in[2 * PLANNER_DIM + 1] = stress_cnt / denom;
        pb_in[2 * PLANNER_DIM + 2] = space_cnt / denom;
        pb_in[2 * PLANNER_DIM + 3] = punct_cnt / denom;

        let mut pb_mid = [0.0_f32; 96];
        self.phrase_fc1
            .forward(&pb_in, 1, &mut pb_mid, false, Epilogue::None);
        for (d, &b) in pb_mid.iter_mut().zip(&voice.phrase_bias) {
            *d += b;
        }
        silu_inplace(&mut pb_mid);
        let mut pb_out = [0.0_f32; 7];
        self.phrase_fc2
            .forward(&pb_mid, 1, &mut pb_out, false, Epilogue::None);

        #[allow(clippy::cast_precision_loss)]
        let cap = (MAX_DURATION - 1) as f32;
        let mut e_lex_base = 0.0_f32;
        let mut e_sep_base = 0.0_f32;
        let mut n_lex = 0usize;
        let mut n_sep = 0usize;
        for i in 0..p_len {
            if is_stress[i] {
                continue;
            }
            let ex = (exp_dur[i] - 1.0).max(0.0);
            if is_sep[i] {
                e_sep_base += ex;
                n_sep += 1;
            } else {
                e_lex_base += ex;
                n_lex += 1;
            }
        }
        let rate_log_bound = libm::logf(1.25);
        let raw_log_rate_lex = rate_log_bound * libm::tanhf(pb_out[0]);
        let mut staged_continuity = continuity.map(|(carry, step)| {
            let mut trial = *carry;
            let stepped = trial.step(noise.base_eps, raw_log_rate_lex, step);
            (carry, trial, stepped)
        });
        let (base_eps, log_rate_lex) = match &staged_continuity {
            Some((_, _, stepped)) => *stepped,
            None => (noise.base_eps, raw_log_rate_lex),
        };
        let rate_lex = libm::expf(log_rate_lex);
        let rate_sep = libm::expf(rate_log_bound * libm::tanhf(pb_out[1]));
        #[allow(clippy::cast_precision_loss)]
        let e_lex_pred = (rate_lex * e_lex_base).min(cap * (n_lex as f32));
        #[allow(clippy::cast_precision_loss)]
        let e_sep_pred = (rate_sep * e_sep_base).min(cap * (n_sep as f32));

        let (e_lex_alloc, e_sep_alloc, base_num_frames) = compute_scaled_budgets(
            p_len,
            n_lex,
            n_sep,
            f64::from(e_lex_pred),
            f64::from(e_sep_pred),
            opts.speed,
        );
        let durations = allocate_group_bounded_durations(
            &exp_dur,
            &is_stress,
            &is_sep,
            e_lex_alloc,
            e_sep_alloc,
        );
        let num_frames: usize = durations.iter().sum();
        // A terminal pause may be trimmed by the text synthesizer. Its unscaled
        // duration only depends on the separator budget, independent of lexical phones.
        let base_final_separator_frames = if !is_sep[p_len - 1] {
            0
        } else if base_num_frames == 0 {
            durations[p_len - 1]
        } else {
            allocate_group_bounded_durations(
                &exp_dur,
                &is_stress,
                &is_sep,
                0.0,
                f64::from(e_sep_pred),
            )[p_len - 1]
        };
        let base_num_frames = if base_num_frames == 0 {
            num_frames
        } else {
            base_num_frames
        };
        #[allow(clippy::cast_precision_loss)]
        let effective_speed = (base_num_frames as f32) / (num_frames.max(1) as f32);

        // Speaker-relative baseline -> physical `(mu_u, rmed_u)` using voice.calib!
        let l00 = softplus(pb_out[4]) + 0.05;
        let l10 = pb_out[5];
        let l11 = softplus(pb_out[6]) + 0.05;
        let base_std = if opts.base_temp <= 0.0 {
            [pb_out[2], pb_out[3]]
        } else {
            let e0 = base_eps[0] * opts.base_temp;
            let e1 = base_eps[1] * opts.base_temp;
            [pb_out[2] + l00 * e0, pb_out[3] + l10 * e0 + l11 * e1]
        };
        let mu_u = voice.calib[0] + base_std[0] * voice.calib[1];
        let rmed_u = voice.calib[2] + base_std[1] * voice.calib[3];

        // 4. Acoustic phone context `[N_ac + 1, 192]` (EOS slot = `self.eos_emb` directly!).
        let (ac_idx, ac_span_dur, span_starts, span_ends) =
            build_acoustic_knot_spans(phones, &durations);
        let n_ac = ac_idx.len();
        let l_kn = n_ac + 1;

        let mut h_ac_seq = vec![0.0_f32; l_kn * PLANNER_DIM];
        for (j, &pi) in ac_idx.iter().enumerate() {
            h_ac_seq[j * PLANNER_DIM..(j + 1) * PLANNER_DIM]
                .copy_from_slice(&h_phone[pi * PLANNER_DIM..(pi + 1) * PLANNER_DIM]);
        }
        h_ac_seq[n_ac * PLANNER_DIM..l_kn * PLANNER_DIM].copy_from_slice(&self.eos_emb);

        #[allow(clippy::cast_precision_loss)]
        let inv_log64 = 1.0_f32 / libm::logf(MAX_DURATION as f32);
        let mut ac_ld = vec![0.0_f32; l_kn];
        for j in 0..n_ac {
            #[allow(clippy::cast_precision_loss)]
            {
                ac_ld[j] = libm::logf((ac_span_dur[j].max(1)) as f32) * inv_log64;
            }
        }

        // 5. Speaker-modulated shared-boundary voicing head (`[h_ac, d_prev, d_cur]`, `v_bias`).
        let mut v_in = vec![0.0_f32; n_ac * (PLANNER_DIM + 2)];
        for j in 0..n_ac {
            let dst = &mut v_in[j * (PLANNER_DIM + 2)..(j + 1) * (PLANNER_DIM + 2)];
            dst[..PLANNER_DIM]
                .copy_from_slice(&h_ac_seq[j * PLANNER_DIM..(j + 1) * PLANNER_DIM]);
            dst[PLANNER_DIM] = if j == 0 { 0.0 } else { ac_ld[j - 1] };
            dst[PLANNER_DIM + 1] = ac_ld[j];
        }
        let mut v_h = vec![0.0_f32; n_ac * PLANNER_DIM];
        self.v_fc1
            .forward(&v_in, n_ac, &mut v_h, false, Epilogue::None);
        for row in v_h.as_chunks_mut::<PLANNER_DIM>().0 {
            for (d, &b) in row.iter_mut().zip(&voice.v_bias) {
                *d += b;
            }
        }
        silu_inplace(&mut v_h);
        let mut v_knots = vec![0.0_f32; n_ac * 3];
        self.v_proj
            .forward(&v_h, n_ac, &mut v_knots, false, Epilogue::None);

        let (ac_frame_idx, ac_timing) = build_frame_expansion_indices(&ac_span_dur, num_frames);
        let v_hard =
            interpolate_and_morph_voicing(&v_knots, n_ac, &ac_frame_idx, &ac_timing, num_frames);

        // 6. ProsodyFlow OT-CFM (4-step Euler ODE matching `PhonePlannerV8.sample_flow`).
        let mut flow_cond_in = vec![0.0_f32; l_kn * (PLANNER_DIM + 3)];
        for j in 0..l_kn {
            let dst = &mut flow_cond_in[j * (PLANNER_DIM + 3)..(j + 1) * (PLANNER_DIM + 3)];
            dst[..PLANNER_DIM]
                .copy_from_slice(&h_ac_seq[j * PLANNER_DIM..(j + 1) * PLANNER_DIM]);
            dst[PLANNER_DIM] = ac_ld[j];
            dst[PLANNER_DIM + 1] = base_std[0];
            dst[PLANNER_DIM + 2] = base_std[1];
        }
        let mut flow_cond = vec![0.0_f32; l_kn * FLOW_DIM];
        self.flow
            .cond_proj
            .forward(&flow_cond_in, l_kn, &mut flow_cond, false, Epilogue::None);

        let mut y_flow = vec![0.0_f32; l_kn * 4];
        if let Some(y0) = flow_y0_override {
            for (dst, &v) in y_flow.iter_mut().zip(y0) {
                *dst = v * opts.prosody_temp;
            }
        } else if opts.prosody_temp > 0.0 {
            let mut st = noise.flow_seed;
            for pair in y_flow.as_chunks_mut::<2>().0 {
                let (z0, z1) = splitmix64_normal_pair(&mut st);
                pair[0] = z0 * opts.prosody_temp;
                pair[1] = z1 * opts.prosody_temp;
            }
        }

        let steps = opts.flow_steps;
        #[allow(clippy::cast_precision_loss)]
        let dt = 1.0_f32 / (steps as f32);
        let flow_rope = RopeTable::new(&self.rope_inv_freq, l_kn);
        let mut flow_scratch = FlowScratch::new(l_kn);
        let mut v_buf = vec![0.0_f32; l_kn * 4];
        for s in 0..steps {
            #[allow(clippy::cast_precision_loss)]
            let t_cur = (s as f32) * dt;
            run_flow_velocity_v8(
                &self.flow,
                &flow_rope,
                &y_flow,
                t_cur,
                base_std,
                &voice.flow_g_bias,
                &flow_cond,
                l_kn,
                &mut flow_scratch,
                &mut v_buf,
            );
            for (yc, &v) in y_flow.iter_mut().zip(&v_buf) {
                *yc = dt.mul_add(v, *yc);
            }
        }

        // 7. Unpack 2*N+1 knots, render via A = S*L, clamp to speaker F0 band, convert to GLOBAL shared coordinates!
        let k_len = 2 * n_ac + 1;
        let mut k_f0_abs = vec![0.0_f32; k_len];
        let mut k_rms_abs = vec![0.0_f32; k_len];
        for j in 0..n_ac {
            k_f0_abs[2 * j] = y_flow[j * 4].mul_add(F0_KNOT_SCALE_ST, mu_u);
            k_f0_abs[2 * j + 1] = y_flow[j * 4 + 1].mul_add(F0_KNOT_SCALE_ST, mu_u);
            k_rms_abs[2 * j] = y_flow[j * 4 + 2].mul_add(RMS_KNOT_SCALE, rmed_u);
            k_rms_abs[2 * j + 1] = y_flow[j * 4 + 3].mul_add(RMS_KNOT_SCALE, rmed_u);
        }
        k_f0_abs[2 * n_ac] = y_flow[n_ac * 4].mul_add(F0_KNOT_SCALE_ST, mu_u);
        k_rms_abs[2 * n_ac] = y_flow[n_ac * 4 + 2].mul_add(RMS_KNOT_SCALE, rmed_u);

        let f0_raw = render_shared_knots(&k_f0_abs, &span_starts, &span_ends, num_frames);
        let rms_raw = render_shared_knots(&k_rms_abs, &span_starts, &span_ends, num_frames);

        let f0_lo = voice.calib[4] - 2.0;
        let f0_hi = voice.calib[5] + 2.0;
        let pitch_scale = if opts.pitch.is_finite() {
            f64::from(opts.pitch.clamp(NATIVE_PITCH_MIN, NATIVE_PITCH_MAX))
        } else {
            1.0
        };
        let mut f0_st = vec![0.0_f32; num_frames];
        let mut f0_std = vec![0.0_f32; num_frames];
        let mut f0_osc_hz = vec![0.0_f32; num_frames];
        let mut rms = vec![0.0_f32; num_frames];
        for t in 0..num_frames {
            let f0_c = f0_raw[t].clamp(f0_lo, f0_hi);
            let r_c = rms_raw[t].clamp(-10.0, 0.0);
            let v = v_hard[t];
            f0_st[t] = f0_c;
            f0_std[t] = ((f0_c - GLOBAL_F0_MEAN_ST) / GLOBAL_F0_STD_ST) * v;
            rms[t] = (r_c - GLOBAL_RMS_MEAN) / GLOBAL_RMS_STD;
            let hz = F0_REF_HZ * libm::pow(2.0, f64::from(f0_c) / 12.0) * pitch_scale;
            #[allow(clippy::cast_possible_truncation)]
            {
                f0_osc_hz[t] = hz.clamp(F0_MIN_HZ_V8, F0_MAX_HZ_V8) as f32;
            }
        }

        let (phone_idx, timing) = build_frame_expansion_indices(&durations, num_frames);

        // 8. AcousticPhoneAdapterV8 with voice `ad_in_bias`, pre-folded `out_norm * ad_out_scale`, `ad_out_bias`.
        let mut ad_quant = vec![0_i8; p_len * ADAPTER_EXP];
        let mut ad_scales = vec![0.0_f32; p_len];
        let mut ad_x = vec![0.0_f32; p_len * ADAPTER_DIM];
        self.ad_h_proj.forward_with_scratch(
            &h_phone,
            p_len,
            &mut ad_x,
            false,
            Epilogue::None,
            &mut ad_quant,
            &mut ad_scales,
        );
        self.ad_side_proj
            .forward(&side_feats, p_len, &mut ad_x, true, Epilogue::None);
        for (i, &pid) in phones.iter().enumerate() {
            let e_row =
                &self.ad_emb_proj[pid as usize * ADAPTER_DIM..(pid as usize + 1) * ADAPTER_DIM];
            let dst = &mut ad_x[i * ADAPTER_DIM..(i + 1) * ADAPTER_DIM];
            for ((d, &e), &ab) in dst.iter_mut().zip(e_row).zip(&voice.ad_in_bias) {
                *d += e + ab;
            }
        }

        let mut ad_norm_buf = vec![0.0_f32; p_len * ADAPTER_DIM];
        let mut ad_dw_out = vec![0.0_f32; p_len * ADAPTER_DIM];
        let mut ad_ff_mid = vec![0.0_f32; p_len * ADAPTER_EXP];
        let mut pass_out = vec![0.0_f32; p_len * ADAPTER_DIM];
        for pass in self.ad_passes.as_slice() {
            rmsnorm_unit_rows(&ad_x, &mut ad_norm_buf, p_len, ADAPTER_DIM, 1e-5);
            let pad = 2 * pass.dilation;
            let mut padded = vec![0.0_f32; (p_len + 2 * pad) * ADAPTER_DIM];
            padded[pad * ADAPTER_DIM..(pad + p_len) * ADAPTER_DIM].copy_from_slice(&ad_norm_buf);
            depthwise_conv1d_tm(
                &padded,
                &mut ad_dw_out,
                p_len,
                ADAPTER_DIM,
                5,
                pass.dilation,
                &pass.dw_tap_major,
                None,
            );
            self.ad_pw1.forward_with_scratch(
                &ad_dw_out,
                p_len,
                &mut ad_ff_mid,
                false,
                Epilogue::Silu,
                &mut ad_quant,
                &mut ad_scales,
            );
            self.ad_pw2.forward_with_scratch(
                &ad_ff_mid,
                p_len,
                &mut pass_out,
                false,
                Epilogue::None,
                &mut ad_quant,
                &mut ad_scales,
            );
            for (dst_row, src_row) in ad_x
                .as_chunks_mut::<ADAPTER_DIM>()
                .0
                .iter_mut()
                .zip(pass_out.as_chunks::<ADAPTER_DIM>().0)
            {
                for ((dst, &src), &g) in dst_row.iter_mut().zip(src_row).zip(&pass.res_gate) {
                    *dst = src.mul_add(g, *dst);
                }
            }
        }

        let mut h_ac_out = vec![0.0_f32; p_len * ADAPTER_DIM];
        rmsnorm_weighted_rows(
            &ad_x,
            &mut h_ac_out,
            p_len,
            ADAPTER_DIM,
            1e-5,
            &voice.ad_out_eff_scale,
        );
        for row in h_ac_out.as_chunks_mut::<ADAPTER_DIM>().0 {
            for (d, &b) in row.iter_mut().zip(&voice.ad_out_bias) {
                *d += b;
            }
        }

        let mut phone_proj = vec![0.0_f32; p_len * TRUNK_DIM_V8];
        self.ac_in_proj_phone.forward_with_scratch(
            &h_ac_out,
            p_len,
            &mut phone_proj,
            false,
            Epilogue::None,
            &mut ad_quant,
            &mut ad_scales,
        );

        if f0_st.iter().any(|v| !v.is_finite())
            || f0_std.iter().any(|v| !v.is_finite())
            || f0_osc_hz.iter().any(|v| !v.is_finite())
            || rms.iter().any(|v| !v.is_finite())
            || phone_proj.iter().any(|v| !v.is_finite())
        {
            return Err(PlanError::new(
                "planner produced non-finite prosody or acoustic projection values",
            ));
        }
        if let Some((carry, trial, _)) = staged_continuity.take() {
            *carry = trial;
        }

        Ok(PhrasePlan {
            num_phones: p_len,
            num_frames,
            base_num_frames,
            base_final_separator_frames,
            effective_speed,
            durations,
            exp_dur,
            phone_proj,
            v_hard,
            f0_st,
            f0_std,
            f0_osc_hz,
            rms,
            phone_idx,
            timing,
            side_feats,
            h_phone,
            h_ac: h_ac_out,
        })
    }

    fn validate_inputs(
        phones: &[u16],
        opts: PlanOptions,
        noise: PlanNoise,
        flow_y0_override: Option<&[f32]>,
    ) -> Result<(), PlanError> {
        if phones.is_empty() || phones.len() > MAX_PHONES {
            return Err(PlanError::new(format!(
                "invalid phone length {} (expected 1..={MAX_PHONES})",
                phones.len()
            )));
        }
        if let Some(&bad) = phones.iter().find(|&&pid| (pid as usize) >= VOCAB_SIZE) {
            return Err(PlanError::new(format!(
                "phone ID {bad} out of range (0..{VOCAB_SIZE})"
            )));
        }
        if opts.flow_steps == 0 || opts.flow_steps > MAX_FLOW_STEPS {
            return Err(PlanError::new(format!(
                "invalid flow_steps {} (expected 1..={MAX_FLOW_STEPS})",
                opts.flow_steps
            )));
        }
        if !opts.base_temp.is_finite() || !(0.0..=MAX_TEMP).contains(&opts.base_temp) {
            return Err(PlanError::new(format!(
                "invalid base_temp {}",
                opts.base_temp
            )));
        }
        if !opts.prosody_temp.is_finite() || !(0.0..=MAX_TEMP).contains(&opts.prosody_temp) {
            return Err(PlanError::new(format!(
                "invalid prosody_temp {}",
                opts.prosody_temp
            )));
        }
        if !opts.speed.is_finite() || opts.speed <= 0.0 || !opts.pitch.is_finite() || opts.pitch <= 0.0
        {
            return Err(PlanError::new("speed and pitch must be finite and > 0.0"));
        }
        if !noise.base_eps[0].is_finite()
            || !noise.base_eps[1].is_finite()
            || noise.base_eps[0].abs() > MAX_LATENT_ABS
            || noise.base_eps[1].abs() > MAX_LATENT_ABS
        {
            return Err(PlanError::new("invalid base_eps in PlanNoise"));
        }
        if let Some(y0) = flow_y0_override {
            let n_ac = phones
                .iter()
                .filter(|&&p| p != STRESS_PRIMARY_ID && p != STRESS_SECONDARY_ID)
                .count()
                .max(1);
            let expected = (n_ac + 1) * 4;
            if y0.len() != expected
                || y0.iter().any(|&v| !v.is_finite() || v.abs() > MAX_LATENT_ABS)
            {
                return Err(PlanError::new(format!(
                    "invalid flow_y0 override (len={}, expected={expected})",
                    y0.len()
                )));
            }
        }
        Ok(())
    }
}

struct FlowScratch {
    x: Vec<f32>,
    norm_buf: Vec<f32>,
    padded: Vec<f32>,
    dw_out: Vec<f32>,
    ff_mid: Vec<f32>,
    qkv: Vec<f32>,
    ctx_buf: Vec<f32>,
    scores: Vec<f32>,
    i8_quant: Vec<i8>,
    i8_scales: Vec<f32>,
}

impl FlowScratch {
    fn new(l_kn: usize) -> Self {
        let max_pad = 8;
        Self {
            x: vec![0.0_f32; l_kn * FLOW_DIM],
            norm_buf: vec![0.0_f32; l_kn * FLOW_DIM],
            padded: vec![0.0_f32; (l_kn + 2 * max_pad) * FLOW_DIM],
            dw_out: vec![0.0_f32; l_kn * FLOW_DIM],
            ff_mid: vec![0.0_f32; l_kn * FLOW_EXP],
            qkv: vec![0.0_f32; l_kn * 3 * FLOW_DIM],
            ctx_buf: vec![0.0_f32; l_kn * FLOW_DIM],
            scores: vec![0.0_f32; l_kn * l_kn],
            i8_quant: vec![0_i8; l_kn * FLOW_EXP],
            i8_scales: vec![0.0_f32; l_kn],
        }
    }
}

struct RopeTable {
    cos: Vec<[f32; 16]>,
    sin: Vec<[f32; 16]>,
}

impl RopeTable {
    #[allow(clippy::cast_precision_loss)]
    fn new(inv_freq: &[f32; 16], len: usize) -> Self {
        let mut cos = Vec::with_capacity(len);
        let mut sin = Vec::with_capacity(len);
        for pos in 0..len {
            let p_f = pos as f32;
            let mut c_row = [0.0_f32; 16];
            let mut s_row = [0.0_f32; 16];
            for j in 0..16 {
                let ang = p_f * inv_freq[j];
                c_row[j] = libm::cosf(ang);
                s_row[j] = libm::sinf(ang);
            }
            cos.push(c_row);
            sin.push(s_row);
        }
        Self { cos, sin }
    }
}

fn run_flow_conv_block(
    blk: &AdaLnConvBlock,
    g_cond: &[f32; FLOW_DIM],
    l_kn: usize,
    sc: &mut FlowScratch,
) {
    let mut ada_out = [0.0_f32; 3 * FLOW_DIM];
    blk.ada
        .forward(g_cond, 1, &mut ada_out, false, Epilogue::None);
    let scale = &ada_out[0..FLOW_DIM];
    let shift = &ada_out[FLOW_DIM..2 * FLOW_DIM];
    let gate = &ada_out[2 * FLOW_DIM..3 * FLOW_DIM];

    rmsnorm_weighted_rows(&sc.x, &mut sc.norm_buf, l_kn, FLOW_DIM, 1e-5, &blk.norm);
    for row in sc.norm_buf.as_chunks_mut::<FLOW_DIM>().0 {
        for ((v, &s), &b) in row.iter_mut().zip(scale).zip(shift) {
            *v = (*v).mul_add(1.0 + s, b);
        }
    }
    let pad = 2 * blk.dilation;
    let pad_len = (l_kn + 2 * pad) * FLOW_DIM;
    let padded = &mut sc.padded[..pad_len];
    padded[..pad * FLOW_DIM].fill(0.0);
    padded[pad * FLOW_DIM..(pad + l_kn) * FLOW_DIM].copy_from_slice(&sc.norm_buf);
    padded[(pad + l_kn) * FLOW_DIM..].fill(0.0);
    depthwise_conv1d_tm(
        padded,
        &mut sc.dw_out,
        l_kn,
        FLOW_DIM,
        5,
        blk.dilation,
        &blk.dw_tap_major,
        None,
    );
    blk.pw1.forward_with_scratch(
        &sc.dw_out,
        l_kn,
        &mut sc.ff_mid,
        false,
        Epilogue::Silu,
        &mut sc.i8_quant,
        &mut sc.i8_scales,
    );
    blk.pw2.forward_with_scratch(
        &sc.ff_mid,
        l_kn,
        &mut sc.norm_buf,
        false,
        Epilogue::None,
        &mut sc.i8_quant,
        &mut sc.i8_scales,
    );
    for (dst_row, src_row) in sc
        .x
        .as_chunks_mut::<FLOW_DIM>()
        .0
        .iter_mut()
        .zip(sc.norm_buf.as_chunks::<FLOW_DIM>().0)
    {
        for ((d, &s), &g) in dst_row.iter_mut().zip(src_row).zip(gate) {
            *d = s.mul_add(1.0 + g, *d);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_flow_velocity_v8(
    flow: &ProsodyFlowV8,
    rope: &RopeTable,
    y_cur: &[f32],
    t_val: f32,
    base_std: [f32; 2],
    flow_g_bias: &[f32],
    cond: &[f32],
    l_kn: usize,
    sc: &mut FlowScratch,
    out: &mut [f32],
) {
    let mut te = [0.0_f32; 34];
    for k in 0..16 {
        let ang = t_val * 100.0 * flow.t_freqs[k];
        te[k] = libm::sinf(ang);
        te[16 + k] = libm::cosf(ang);
    }
    te[32] = base_std[0];
    te[33] = base_std[1];

    let mut t_mid = [0.0_f32; FLOW_DIM];
    flow.t_mlp_0
        .forward(&te, 1, &mut t_mid, false, Epilogue::Silu);
    let mut g_cond = [0.0_f32; FLOW_DIM];
    flow.t_mlp_2
        .forward(&t_mid, 1, &mut g_cond, false, Epilogue::Silu);
    for (g, &b) in g_cond.iter_mut().zip(flow_g_bias) {
        *g += b;
    }

    flow.y_in
        .forward(y_cur, l_kn, &mut sc.x, false, Epilogue::None);
    for (dst, &c) in sc.x.iter_mut().zip(cond) {
        *dst += c;
    }

    for blk in &flow.conv_blocks {
        run_flow_conv_block(blk, &g_cond, l_kn, sc);
    }

    let mut attn_ada = [0.0_f32; 2 * FLOW_DIM];
    flow.attn_ada
        .forward(&g_cond, 1, &mut attn_ada, false, Epilogue::None);
    let a_scale = &attn_ada[0..FLOW_DIM];
    let a_shift = &attn_ada[FLOW_DIM..2 * FLOW_DIM];
    for row in sc.x.as_chunks_mut::<FLOW_DIM>().0 {
        for ((v, &s), &b) in row.iter_mut().zip(a_scale).zip(a_shift) {
            *v = (*v).mul_add(1.0 + s, b);
        }
    }
    run_rope_attn_block(
        &flow.attn_block,
        rope,
        &mut sc.x,
        l_kn,
        &mut sc.norm_buf,
        &mut sc.qkv,
        &mut sc.ctx_buf,
        &mut sc.scores,
        &mut sc.ff_mid,
        &mut sc.i8_quant,
        &mut sc.i8_scales,
    );

    rmsnorm_unit_rows(&sc.x, &mut sc.norm_buf, l_kn, FLOW_DIM, 1e-5);
    flow.out_proj
        .forward(&sc.norm_buf, l_kn, out, false, Epilogue::None);
}

#[allow(clippy::too_many_arguments)]
fn run_symmetric_conv_block(
    blk: &SymmetricConvBlock,
    x: &mut [f32],
    p_len: usize,
    norm_buf: &mut [f32],
    padded_buf: &mut [f32],
    dw_out: &mut [f32],
    ff_mid: &mut [f32],
    i8_quant: &mut [i8],
    i8_scales: &mut [f32],
) {
    let dim = blk.dim;
    rmsnorm_unit_rows(x, norm_buf, p_len, dim, 1e-5);
    let pad = 2 * blk.dilation;
    let pad_len = (p_len + 2 * pad) * dim;
    let padded = &mut padded_buf[..pad_len];
    padded[..pad * dim].fill(0.0);
    padded[pad * dim..(pad + p_len) * dim].copy_from_slice(norm_buf);
    padded[(pad + p_len) * dim..].fill(0.0);
    depthwise_conv1d_tm(
        padded,
        dw_out,
        p_len,
        dim,
        5,
        blk.dilation,
        &blk.dw_tap_major,
        None,
    );
    blk.pw1.forward_with_scratch(
        dw_out,
        p_len,
        ff_mid,
        false,
        Epilogue::Silu,
        i8_quant,
        i8_scales,
    );
    blk.pw2.forward_with_scratch(
        ff_mid,
        p_len,
        x,
        true,
        Epilogue::None,
        i8_quant,
        i8_scales,
    );
}

fn apply_rope_qk(qkv: &mut [f32], rope: &RopeTable, p_len: usize, dim: usize, heads: usize, head_dim: usize) {
    for pos in 0..p_len {
        let row = &mut qkv[pos * 3 * dim..(pos + 1) * 3 * dim];
        let cos_v = &rope.cos[pos];
        let sin_v = &rope.sin[pos];
        for qk_off in [0usize, dim] {
            for h in 0..heads {
                let base = qk_off + h * head_dim;
                for j in 0..16 {
                    let x1 = row[base + j];
                    let x2 = row[base + 16 + j];
                    row[base + j] = x1.mul_add(cos_v[j], -x2 * sin_v[j]);
                    row[base + 16 + j] = x1.mul_add(sin_v[j], x2 * cos_v[j]);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn run_rope_attn_block(
    blk: &RoPeAttnBlock,
    rope: &RopeTable,
    x: &mut [f32],
    p_len: usize,
    norm_buf: &mut [f32],
    qkv: &mut [f32],
    ctx_buf: &mut [f32],
    scores: &mut [f32],
    ff_mid: &mut [f32],
    i8_quant: &mut [i8],
    i8_scales: &mut [f32],
) {
    let dim = blk.dim;
    let heads = blk.heads;
    let head_dim = blk.head_dim;
    debug_assert_eq!(head_dim / 2, 16);

    rmsnorm_unit_rows(x, norm_buf, p_len, dim, 1e-5);
    blk.qkv.forward_with_scratch(
        norm_buf,
        p_len,
        qkv,
        false,
        Epilogue::None,
        i8_quant,
        i8_scales,
    );
    apply_rope_qk(qkv, rope, p_len, dim, heads, head_dim);

    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    ctx_buf.fill(0.0);
    for h in 0..heads {
        let q_off = h * head_dim;
        let k_off = dim + h * head_dim;
        let v_off = 2 * dim + h * head_dim;
        for qi in 0..p_len {
            let q_vec = &qkv[qi * 3 * dim + q_off..qi * 3 * dim + q_off + head_dim];
            let s_row = &mut scores[qi * p_len..(qi + 1) * p_len];
            let mut max_s = f32::NEG_INFINITY;
            for (ki, slot) in s_row.iter_mut().enumerate() {
                let k_vec = &qkv[ki * 3 * dim + k_off..ki * 3 * dim + k_off + head_dim];
                let mut dot = 0.0_f32;
                for (&qv, &kv) in q_vec.iter().zip(k_vec) {
                    dot = qv.mul_add(kv, dot);
                }
                let sc = dot * scale;
                *slot = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum_e = 0.0_f32;
            for s in s_row.iter_mut() {
                let e = libm::expf(*s - max_s);
                *s = e;
                sum_e += e;
            }
            let inv_sum = 1.0_f32 / sum_e;
            let dst = &mut ctx_buf[qi * dim + h * head_dim..qi * dim + (h + 1) * head_dim];
            for (ki, &w_unnorm) in s_row.iter().enumerate() {
                let w = w_unnorm * inv_sum;
                let v_vec = &qkv[ki * 3 * dim + v_off..ki * 3 * dim + v_off + head_dim];
                for (d, &vv) in dst.iter_mut().zip(v_vec) {
                    *d = w.mul_add(vv, *d);
                }
            }
        }
    }

    blk.out_proj.forward_with_scratch(
        ctx_buf,
        p_len,
        x,
        true,
        Epilogue::None,
        i8_quant,
        i8_scales,
    );
    rmsnorm_unit_rows(x, norm_buf, p_len, dim, 1e-5);
    blk.ff1.forward_with_scratch(
        norm_buf,
        p_len,
        ff_mid,
        false,
        Epilogue::Silu,
        i8_quant,
        i8_scales,
    );
    blk.ff2.forward_with_scratch(
        ff_mid,
        p_len,
        x,
        true,
        Epilogue::None,
        i8_quant,
        i8_scales,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v8_planner_validation_rejects_extreme_inputs_without_overflow() {
        let valid_phones = [50_u16, 25, 4];
        let noise = PlanNoise::from_seed(42);
        let opts = PlanOptions::v8_default();

        assert!(Stage2PlannerV8::validate_inputs(&[], opts, noise, None).is_err());
        assert!(
            Stage2PlannerV8::validate_inputs(
                &[u16::try_from(VOCAB_SIZE).expect("vocab fits u16")],
                opts,
                noise,
                None
            )
            .is_err()
        );
        assert!(
            Stage2PlannerV8::validate_inputs(&vec![50_u16; MAX_PHONES + 1], opts, noise, None)
                .is_err()
        );
        assert!(
            Stage2PlannerV8::validate_inputs(
                &valid_phones,
                PlanOptions {
                    flow_steps: 0,
                    ..opts
                },
                noise,
                None
            )
            .is_err()
        );
        assert!(
            Stage2PlannerV8::validate_inputs(
                &valid_phones,
                PlanOptions {
                    flow_steps: usize::MAX,
                    ..opts
                },
                noise,
                None
            )
            .is_err()
        );
        assert!(
            Stage2PlannerV8::validate_inputs(
                &valid_phones,
                PlanOptions {
                    base_temp: f32::NAN,
                    ..opts
                },
                noise,
                None
            )
            .is_err()
        );
        assert!(
            Stage2PlannerV8::validate_inputs(
                &valid_phones,
                PlanOptions {
                    prosody_temp: f32::INFINITY,
                    ..opts
                },
                noise,
                None
            )
            .is_err()
        );
        assert!(
            Stage2PlannerV8::validate_inputs(&valid_phones, opts, noise, Some(&[0.0_f32; 4]))
                .is_err()
        );
        let mut bad_y0 = vec![0.0_f32; (valid_phones.len() + 1) * 4];
        bad_y0[0] = f32::NAN;
        assert!(
            Stage2PlannerV8::validate_inputs(&valid_phones, opts, noise, Some(&bad_y0)).is_err()
        );
        bad_y0[0] = f32::MAX;
        assert!(
            Stage2PlannerV8::validate_inputs(&valid_phones, opts, noise, Some(&bad_y0)).is_err()
        );
        let extreme_noise = PlanNoise {
            base_eps: [f32::MAX, 0.0],
            ..noise
        };
        assert!(
            Stage2PlannerV8::validate_inputs(&valid_phones, opts, extreme_noise, None).is_err()
        );
        // Extreme 53-bit Box-Muller tail seed (~8.57 stdev) must pass validation cleanly.
        let tail_noise = PlanNoise::from_seed(0xf836_4607_b86e_aabc);
        assert!(Stage2PlannerV8::validate_inputs(&valid_phones, opts, tail_noise, None).is_ok());
    }
}
