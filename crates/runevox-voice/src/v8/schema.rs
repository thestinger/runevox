//! Strict binary archive schemas for `RuneVox` v8 (`44.1 kHz` multi-speaker `base.runevox`
//! `0x5256_0801` + zero-MAC plug-in `.rvvoice` `0x5256_5601`).

use runevox_model::Archive;

use crate::schema::{MAX_DURATION, SIDE_FEAT_DIM, SchemaError, TensorSpec, VOCAB_SIZE, read_f32_tensor};

/// Identifies native `44.1 kHz` multi-speaker `RuneVox` v8 frozen base archive.
pub const RUNEVOX_V8_SCHEMA_VERSION: u32 = 0x5256_0801;
/// Identifies plug-in `.rvvoice` v1 Tier 1b zero-MAC voice pack archive.
pub const RVVOICE_V1_SCHEMA_VERSION: u32 = 0x5256_5601;

/// Native `44.1 kHz` audio sample rate in Hz.
pub const SAMPLE_RATE_44K: usize = 44_100;
/// Waveform samples per acoustic frame (`11.61 ms`, exact 2x of v7).
pub const HOP_SAMPLES_44K: usize = 512;
/// Waveform samples per `H1024Full513Slim` STFT subframe (`5.80 ms`, 75% overlap).
pub const SUB_HOP_SAMPLES_44K: usize = 256;
/// STFT FFT size (`1024` samples = `43.07 Hz/bin`).
pub const N_FFT_44K: usize = 1024;
/// Number of real-FFT frequency bins (`N_FFT_44K / 2 + 1`).
pub const N_BINS_44K: usize = 513;
/// Causal trunk channel width.
pub const TRUNK_DIM_V8: usize = 256;
/// Causal trunk expanded FFN width (`448`, widened from v7's `320` for 60+ speaker capacity).
pub const TRUNK_EXP_V8: usize = 448;

fn spec(name: impl Into<String>, dims: &[usize]) -> TensorSpec {
    TensorSpec {
        name: name.into(),
        dims: dims.iter().map(|&d| d as u64).collect(),
    }
}

/// Canonical `W8A8` quantization policy for `RuneVox` v8 base archives (`53` matrices:
/// `25` planner + `3` adapter + `17` trunk + `8` head).
#[must_use]
#[allow(clippy::case_sensitive_file_extension_comparisons)]
pub fn is_runevox_v8_w8_tensor(name: &str, dims: &[u64]) -> bool {
    if dims.len() != 2 {
        return false;
    }
    if !dims[0].is_multiple_of(8) || !dims[1].is_multiple_of(8) {
        return false;
    }
    if name.starts_with("planner.") {
        return name == "planner.dur_fc1"
            || name.ends_with(".pw1")
            || name.ends_with(".pw2")
            || name.ends_with(".qkv")
            || name.ends_with(".out_proj")
            || name.ends_with(".ff1")
            || name.ends_with(".ff2");
    }
    if name.starts_with("adapter.") {
        return matches!(name, "adapter.h_proj" | "adapter.pw1" | "adapter.pw2");
    }
    if name.starts_with("trunk.") {
        return name == "trunk.in_proj_phone"
            || name.ends_with(".pw1")
            || name.ends_with(".pw2");
    }
    if name.starts_with("head.") {
        return name == "head.up_proj"
            || name == "head.cond_proj"
            || name.ends_with(".pw1")
            || name.ends_with(".pw2");
    }
    false
}

/// Returns the exact 125-tensor specification for a folded `RuneVox` v8 frozen `base.runevox`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn runevox_v8_base_specs() -> Vec<TensorSpec> {
    let mut s = Vec::with_capacity(125);
    s.push(spec("base.fingerprint", &[32]));

    // 1. PhonePlannerV8 (62 tensors — identical layout to v7)
    s.push(spec("planner.emb", &[VOCAB_SIZE, 192]));
    s.push(spec("planner.side_proj", &[192, SIDE_FEAT_DIM]));
    for i in 0..3 {
        s.push(spec(format!("planner.conv.{i}.dw"), &[192, 5]));
        s.push(spec(format!("planner.conv.{i}.pw1"), &[512, 192]));
        s.push(spec(format!("planner.conv.{i}.pw2"), &[192, 512]));
    }
    for i in 0..2 {
        s.push(spec(format!("planner.attn.{i}.qkv"), &[576, 192]));
        s.push(spec(format!("planner.attn.{i}.out_proj"), &[192, 192]));
        s.push(spec(format!("planner.attn.{i}.ff1"), &[512, 192]));
        s.push(spec(format!("planner.attn.{i}.ff2"), &[192, 512]));
    }
    s.push(spec("planner.rope_inv_freq", &[16]));
    s.push(spec("planner.final_norm", &[192]));
    s.push(spec("planner.dur_fc1", &[192, 192]));
    s.push(spec("planner.dur_proj", &[MAX_DURATION, 192]));
    s.push(spec("planner.phrase_fc1", &[96, 2 * 192 + 4]));
    s.push(spec("planner.phrase_fc2", &[7, 96]));
    s.push(spec("planner.v_fc1", &[192, 192 + 2]));
    s.push(spec("planner.v_proj_w", &[3, 192]));
    s.push(spec("planner.v_proj_b", &[3]));
    s.push(spec("planner.eos_emb", &[192]));

    // ProsodyFlowHead (OT-CFM)
    s.push(spec("planner.flow.cond_proj", &[128, 192 + 1 + 2]));
    s.push(spec("planner.flow.y_in_w", &[128, 4]));
    s.push(spec("planner.flow.y_in_b", &[128]));
    s.push(spec("planner.flow.t_mlp_0_w", &[128, 34]));
    s.push(spec("planner.flow.t_mlp_0_b", &[128]));
    s.push(spec("planner.flow.t_mlp_2_w", &[128, 128]));
    s.push(spec("planner.flow.t_mlp_2_b", &[128]));
    s.push(spec("planner.flow.t_freqs", &[16]));
    for i in 0..3 {
        s.push(spec(format!("planner.flow.conv.{i}.norm"), &[128]));
        s.push(spec(format!("planner.flow.conv.{i}.dw"), &[128, 5]));
        s.push(spec(format!("planner.flow.conv.{i}.pw1"), &[256, 128]));
        s.push(spec(format!("planner.flow.conv.{i}.pw2"), &[128, 256]));
        s.push(spec(format!("planner.flow.conv.{i}.ada_w"), &[384, 128]));
        s.push(spec(format!("planner.flow.conv.{i}.ada_b"), &[384]));
    }
    s.push(spec("planner.flow.attn.ada_w", &[256, 128]));
    s.push(spec("planner.flow.attn.ada_b", &[256]));
    s.push(spec("planner.flow.attn.qkv", &[384, 128]));
    s.push(spec("planner.flow.attn.out_proj", &[128, 128]));
    s.push(spec("planner.flow.attn.ff1", &[256, 128]));
    s.push(spec("planner.flow.attn.ff2", &[128, 256]));
    s.push(spec("planner.flow.out_proj_w", &[4, 128]));
    s.push(spec("planner.flow.out_proj_b", &[4]));

    // 2. AcousticPhoneAdapterV8 (12 tensors)
    s.push(spec("adapter.h_proj", &[192, 192]));
    s.push(spec("adapter.emb_proj", &[VOCAB_SIZE, 192]));
    s.push(spec("adapter.side_proj", &[192, SIDE_FEAT_DIM]));
    s.push(spec("adapter.pw1", &[384, 192]));
    s.push(spec("adapter.pw2", &[192, 384]));
    for i in 0..3 {
        s.push(spec(format!("adapter.pass.{i}.dw"), &[192, 5]));
        s.push(spec(format!("adapter.pass.{i}.gate"), &[192]));
    }
    s.push(spec("adapter.out_norm", &[192]));

    // 3. UnifiedCausalTrunkV8 (26 tensors — exp=448)
    s.push(spec("trunk.in_proj_phone", &[TRUNK_DIM_V8, 192]));
    s.push(spec("trunk.in_proj_frame", &[TRUNK_DIM_V8, 8]));
    for i in 0..8 {
        s.push(spec(format!("trunk.block.{i}.dw"), &[TRUNK_DIM_V8, 5]));
        s.push(spec(
            format!("trunk.block.{i}.pw1"),
            &[TRUNK_EXP_V8, TRUNK_DIM_V8],
        ));
        s.push(spec(
            format!("trunk.block.{i}.pw2"),
            &[TRUNK_DIM_V8, TRUNK_EXP_V8],
        ));
    }

    // 4. H1024Full513SlimConditioned (24 tensors — 44.1 kHz, c_mid=16, c_exp=24, 65x8 anchors)
    s.push(spec("head.up_proj", &[512, 256]));
    s.push(spec("head.up_dw", &[256, 3]));
    s.push(spec("head.gain_proj_w", &[2 * N_BINS_44K, 256]));
    s.push(spec("head.gain_proj_b", &[2 * N_BINS_44K]));
    s.push(spec("head.cond_proj", &[65 * 8, 256]));
    s.push(spec("head.spec_in_w", &[16, 16]));
    s.push(spec("head.spec_in_b", &[16]));
    s.push(spec("head.freq_pos", &[16, N_BINS_44K]));
    s.push(spec("head.static_rot_h", &[2, 257]));
    for i in 0..3 {
        s.push(spec(format!("head.block.{i}.dw_w"), &[16, 7, 3]));
        s.push(spec(format!("head.block.{i}.dw_b"), &[16]));
        s.push(spec(format!("head.block.{i}.pw1"), &[24, 16]));
        s.push(spec(format!("head.block.{i}.pw2"), &[16, 24]));
    }
    s.push(spec("head.phase_out_w", &[4, 16]));
    s.push(spec("head.phase_out_b", &[4]));

    debug_assert_eq!(s.len(), 125);
    s
}

/// Returns the exact 17-tensor specification for a plug-in `.rvvoice` v1 Tier 1b pack (~29 KB).
#[must_use]
pub fn rvvoice_v1_specs() -> Vec<TensorSpec> {
    vec![
        spec("voice.base_fingerprint", &[32]),
        spec("voice.calib", &[8]),
        spec("voice.dur_bias", &[192]),
        spec("voice.phrase_bias", &[96]),
        spec("voice.v_bias", &[192]),
        spec("voice.flow_g_bias", &[128]),
        spec("voice.ad_in_bias", &[192]),
        spec("voice.ad_out_scale", &[192]),
        spec("voice.ad_out_bias", &[192]),
        spec("voice.tr_in_bias", &[TRUNK_DIM_V8]),
        spec("voice.tr_pw1_scale", &[8, TRUNK_EXP_V8]),
        spec("voice.tr_pw1_bias", &[8, TRUNK_EXP_V8]),
        spec("voice.tr_pw2_scale", &[8, TRUNK_DIM_V8]),
        spec("voice.tr_pw2_bias", &[8, TRUNK_DIM_V8]),
        spec("voice.hd_sub_bias", &[TRUNK_DIM_V8]),
        spec("voice.hd_eq_h", &[N_BINS_44K]),
        spec("voice.hd_eq_n", &[N_BINS_44K]),
    ]
}

/// Maximum allowed absolute value for `.rvvoice` additive bias and EQ controls.
pub const MAX_VOICE_BIAS_ABS: f32 = 32.0;
/// Minimum allowed multiplicative scale for `.rvvoice` `FiLM` controls.
pub const MIN_VOICE_SCALE: f32 = 0.05;
/// Maximum allowed multiplicative scale for `.rvvoice` `FiLM` controls.
pub const MAX_VOICE_SCALE: f32 = 8.0;

/// Reads a required 32-byte `UInt8` SHA-256 fingerprint tensor from a validated archive.
///
/// # Errors
///
/// Returns a schema error if the tensor is missing, malformed, or all-zero.
pub fn read_fingerprint_32(archive: &Archive<'_>, name: &str) -> Result<[u8; 32], SchemaError> {
    let tensor = archive
        .tensor(name)
        .ok_or_else(|| SchemaError::new(format!("missing fingerprint tensor {name}")))?;
    if tensor.data_type() != runevox_model::DataType::UInt8 || tensor.data().len() != 32 {
        return Err(SchemaError::new(format!(
            "invalid fingerprint tensor {name}: dtype={:?} bytes={}",
            tensor.data_type(),
            tensor.data().len()
        )));
    }
    let mut fp = [0_u8; 32];
    fp.copy_from_slice(tensor.data());
    if fp.iter().all(|&b| b == 0) {
        return Err(SchemaError::new(format!(
            "fingerprint tensor {name} must not be all-zero"
        )));
    }
    Ok(fp)
}

fn check_voice_bias_range(name: &str, vals: &[f32]) -> Result<(), SchemaError> {
    if let Some((i, &v)) = vals
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_finite() || v.abs() > MAX_VOICE_BIAS_ABS)
    {
        return Err(SchemaError::new(format!(
            "voice control {name}[{i}]={v} outside finite [-{MAX_VOICE_BIAS_ABS}, {MAX_VOICE_BIAS_ABS}]"
        )));
    }
    Ok(())
}

fn check_voice_scale_range(name: &str, vals: &[f32]) -> Result<(), SchemaError> {
    if let Some((i, &v)) = vals
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_finite() || !(MIN_VOICE_SCALE..=MAX_VOICE_SCALE).contains(v))
    {
        return Err(SchemaError::new(format!(
            "voice scale {name}[{i}]={v} outside finite [{MIN_VOICE_SCALE}, {MAX_VOICE_SCALE}]"
        )));
    }
    Ok(())
}

/// Validated, opaque `.rvvoice` v1 Tier 1b plug-in voice controls (constructible only via [`Self::from_bytes`]).
#[derive(Clone, Debug)]
pub struct VoicePackV8 {
    /// SHA-256 fingerprint of the compatible frozen `base.runevox` checkpoint.
    pub(crate) base_fingerprint: [u8; 32],
    /// `[mu_mean, mu_std, rmed_mean, rmed_std, f0_p005_st, f0_p995_st, post_gain, reserved]`.
    pub(crate) calib: [f32; 8],
    pub(crate) dur_bias: Vec<f32>,
    pub(crate) phrase_bias: Vec<f32>,
    pub(crate) v_bias: Vec<f32>,
    pub(crate) flow_g_bias: Vec<f32>,
    pub(crate) ad_in_bias: Vec<f32>,
    pub(crate) ad_out_scale: Vec<f32>,
    pub(crate) ad_out_bias: Vec<f32>,
    pub(crate) tr_in_bias: Vec<f32>,
    pub(crate) tr_pw1_scale: [Vec<f32>; 8],
    pub(crate) tr_pw1_bias: [Vec<f32>; 8],
    pub(crate) tr_pw2_scale: [Vec<f32>; 8],
    pub(crate) tr_pw2_bias: [Vec<f32>; 8],
    pub(crate) hd_sub_bias: Vec<f32>,
    pub(crate) hd_eq_h: Vec<f32>,
    pub(crate) hd_eq_n: Vec<f32>,
}

impl VoicePackV8 {
    /// Returns the 32-byte SHA-256 fingerprint of the compatible frozen base checkpoint.
    #[must_use]
    pub const fn base_fingerprint(&self) -> &[u8; 32] {
        &self.base_fingerprint
    }

    /// Returns the 8-element prosody calibration array.
    #[must_use]
    pub const fn calib(&self) -> [f32; 8] {
        self.calib
    }
    /// Loads and validates a `.rvvoice` v1 archive from bytes.
    ///
    /// # Errors
    ///
    /// Returns a schema error if the archive fails header/tensor/finiteness validation.
    #[allow(clippy::similar_names)]
    pub fn from_bytes(encoded: &[u8]) -> Result<Self, SchemaError> {
        let archive = Archive::parse(encoded).map_err(|e| SchemaError::new(e.to_string()))?;
        crate::schema::validate_archive(&archive, RVVOICE_V1_SCHEMA_VERSION, &rvvoice_v1_specs())?;
        let rd = |name: &str| read_f32_tensor(&archive, name);
        let base_fingerprint = read_fingerprint_32(&archive, "voice.base_fingerprint")?;
        let calib_v = rd("voice.calib")?;
        let mut calib = [0.0_f32; 8];
        calib.copy_from_slice(&calib_v);
        if !(-48.0..=96.0).contains(&calib[0])
            || !(1e-4..=48.0).contains(&calib[1])
            || !(-20.0..=10.0).contains(&calib[2])
            || !(1e-4..=20.0).contains(&calib[3])
            || !(-48.0..=96.0).contains(&calib[4])
            || !(-48.0..=96.0).contains(&calib[5])
            || calib[4] >= calib[5]
            || !(1e-3..=10.0).contains(&calib[6])
        {
            return Err(SchemaError::new(format!(
                "invalid voice.calib values: {calib:?}"
            )));
        }

        let dur_bias = rd("voice.dur_bias")?;
        let phrase_bias = rd("voice.phrase_bias")?;
        let v_bias = rd("voice.v_bias")?;
        let flow_g_bias = rd("voice.flow_g_bias")?;
        let ad_in_bias = rd("voice.ad_in_bias")?;
        let ad_out_scale = rd("voice.ad_out_scale")?;
        let ad_out_bias = rd("voice.ad_out_bias")?;
        let tr_in_bias = rd("voice.tr_in_bias")?;
        let pw1_s_flat = rd("voice.tr_pw1_scale")?;
        let pw1_b_flat = rd("voice.tr_pw1_bias")?;
        let pw2_s_flat = rd("voice.tr_pw2_scale")?;
        let pw2_b_flat = rd("voice.tr_pw2_bias")?;
        let hd_sub_bias = rd("voice.hd_sub_bias")?;
        let hd_eq_h = rd("voice.hd_eq_h")?;
        let hd_eq_n = rd("voice.hd_eq_n")?;

        check_voice_bias_range("voice.dur_bias", &dur_bias)?;
        check_voice_bias_range("voice.phrase_bias", &phrase_bias)?;
        check_voice_bias_range("voice.v_bias", &v_bias)?;
        check_voice_bias_range("voice.flow_g_bias", &flow_g_bias)?;
        check_voice_bias_range("voice.ad_in_bias", &ad_in_bias)?;
        check_voice_scale_range("voice.ad_out_scale", &ad_out_scale)?;
        check_voice_bias_range("voice.ad_out_bias", &ad_out_bias)?;
        check_voice_bias_range("voice.tr_in_bias", &tr_in_bias)?;
        check_voice_scale_range("voice.tr_pw1_scale", &pw1_s_flat)?;
        check_voice_bias_range("voice.tr_pw1_bias", &pw1_b_flat)?;
        check_voice_scale_range("voice.tr_pw2_scale", &pw2_s_flat)?;
        check_voice_bias_range("voice.tr_pw2_bias", &pw2_b_flat)?;
        check_voice_bias_range("voice.hd_sub_bias", &hd_sub_bias)?;
        check_voice_bias_range("voice.hd_eq_h", &hd_eq_h)?;
        check_voice_bias_range("voice.hd_eq_n", &hd_eq_n)?;

        let split8 = |flat: &[f32], stride: usize| -> [Vec<f32>; 8] {
            core::array::from_fn(|i| flat[i * stride..(i + 1) * stride].to_vec())
        };

        Ok(Self {
            base_fingerprint,
            calib,
            dur_bias,
            phrase_bias,
            v_bias,
            flow_g_bias,
            ad_in_bias,
            ad_out_scale,
            ad_out_bias,
            tr_in_bias,
            tr_pw1_scale: split8(&pw1_s_flat, TRUNK_EXP_V8),
            tr_pw1_bias: split8(&pw1_b_flat, TRUNK_EXP_V8),
            tr_pw2_scale: split8(&pw2_s_flat, TRUNK_DIM_V8),
            tr_pw2_bias: split8(&pw2_b_flat, TRUNK_DIM_V8),
            hd_sub_bias,
            hd_eq_h,
            hd_eq_n,
        })
    }
}
