//! Multi-speaker `BaseModelV8` + opaque zero-MAC `PreparedVoiceV8` plug-ins + streaming `VoiceSessionV8`.

use std::error::Error;
use std::fmt::{self, Debug, Formatter};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use runevox_model::Archive;

use crate::planner::{ContinuityStep, PhrasePlan, PlanNoise, PlanOptions, RequestProsody};
use crate::schema::validate_archive;
use crate::session::{ChunkSchedule, VoiceError};
use crate::v8::head44k::{WaveformHead44k, WaveformHead44kState};
use crate::v8::planner::{PreparedPlannerVoice, Stage2PlannerV8};
use crate::v8::schema::{
    N_BINS_44K, RUNEVOX_V8_SCHEMA_VERSION, TRUNK_DIM_V8, VoicePackV8, read_fingerprint_32,
    runevox_v8_base_specs,
};
use crate::v8::trunk::{PreparedTrunkVoice, TrunkStateV8, UnifiedTrunkV8};

static NEXT_BASE_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Immutable, `Arc`-shareable frozen native `44.1 kHz` multi-speaker `RuneVox` v8 base model.
pub struct BaseModelV8 {
    instance_id: u64,
    fingerprint: [u8; 32],
    planner: Stage2PlannerV8,
    trunk: UnifiedTrunkV8,
    head: WaveformHead44k,
}

impl BaseModelV8 {
    /// Returns a read-only reference to the phone-rate planner and adapter.
    #[must_use]
    pub const fn planner(&self) -> &Stage2PlannerV8 {
        &self.planner
    }

    /// Returns a read-only reference to the causal acoustic trunk.
    #[must_use]
    pub const fn trunk(&self) -> &UnifiedTrunkV8 {
        &self.trunk
    }

    /// Returns a read-only reference to the `44.1 kHz` waveform head.
    #[must_use]
    pub const fn head(&self) -> &WaveformHead44k {
        &self.head
    }
    /// Parses, validates, and packs a frozen `RuneVox` v8 `base.runevox` (`0x5256_0801`) archive.
    ///
    /// # Errors
    ///
    /// Rejects malformed archives, schema mismatches, missing fingerprint, or non-finite weights.
    pub fn from_bytes(model_bytes: &[u8]) -> Result<Arc<Self>, VoiceError> {
        let arch = Archive::parse(model_bytes).map_err(|e| VoiceError::new(e.to_string()))?;
        validate_archive(&arch, RUNEVOX_V8_SCHEMA_VERSION, &runevox_v8_base_specs())
            .map_err(|e| VoiceError::new(e.to_string()))?;
        let fingerprint =
            read_fingerprint_32(&arch, "base.fingerprint").map_err(|e| VoiceError::new(e.to_string()))?;
        let planner =
            Stage2PlannerV8::from_archive(&arch).map_err(|e| VoiceError::new(e.to_string()))?;
        let trunk =
            UnifiedTrunkV8::from_archive(&arch).map_err(|e| VoiceError::new(e.to_string()))?;
        let head =
            WaveformHead44k::from_archive(&arch).map_err(|e| VoiceError::new(e.to_string()))?;
        let instance_id = NEXT_BASE_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(Self {
            instance_id,
            fingerprint,
            planner,
            trunk,
            head,
        }))
    }

    /// Loads `base.runevox` via a caller-supplied loader so the raw archive buffer is dropped
    /// immediately after unpacking, minimizing cold-start peak RAM on Android.
    ///
    /// # Errors
    ///
    /// Returns loader errors or rejects malformed archives, schema mismatches, or non-finite weights.
    pub fn from_loader<E: Error>(
        load_model: impl FnOnce() -> Result<Vec<u8>, E>,
    ) -> Result<Arc<Self>, VoiceError> {
        let bytes = load_model().map_err(|e| VoiceError::new(e.to_string()))?;
        Self::from_bytes(&bytes)
    }

    /// Returns this frozen base model's 32-byte SHA-256 checkpoint fingerprint.
    #[must_use]
    pub const fn fingerprint(&self) -> &[u8; 32] {
        &self.fingerprint
    }

    /// Loads and pre-folds a plug-in `.rvvoice` v1 pack against this frozen base (`< 0.4 ms`,
    /// `0` weight copies, `0` extra hot-path MACs).
    ///
    /// # Errors
    ///
    /// Rejects malformed `.rvvoice` archives, base-fingerprint mismatches, or invalid coefficients.
    pub fn prepare_voice_bytes(&self, rvvoice_bytes: &[u8]) -> Result<Arc<PreparedVoiceV8>, VoiceError> {
        let pack = VoicePackV8::from_bytes(rvvoice_bytes)
            .map_err(|e| VoiceError::new(e.to_string()))?;
        self.prepare_voice(&pack)
    }

    /// Pre-folds an already-decoded [`VoicePackV8`] against this frozen base.
    ///
    /// # Errors
    ///
    /// Rejects voice packs targeting a different base checkpoint or producing non-finite folded values.
    pub fn prepare_voice(&self, pack: &VoicePackV8) -> Result<Arc<PreparedVoiceV8>, VoiceError> {
        if pack.base_fingerprint != self.fingerprint {
            return Err(VoiceError::new(
                "voice pack base fingerprint does not match loaded BaseModelV8",
            ));
        }
        let planner = self.planner.prepare_voice(pack);
        if planner.ad_out_eff_scale.iter().any(|v| !v.is_finite()) {
            return Err(VoiceError::new(
                "folded adapter output scale contains non-finite value",
            ));
        }
        let trunk = self
            .trunk
            .prepare_voice(pack)
            .map_err(|e| VoiceError::new(e.to_string()))?;
        let base_gb = self.head.gain_proj_bias();
        let mut eff_gain_proj_b = vec![0.0_f32; 2 * N_BINS_44K];
        for f in 0..N_BINS_44K {
            let gh = base_gb[f] + pack.hd_eq_h[f];
            let gn = base_gb[N_BINS_44K + f] + pack.hd_eq_n[f];
            if !gh.is_finite() || !gn.is_finite() {
                return Err(VoiceError::new(
                    "folded waveform head gain bias contains non-finite value",
                ));
            }
            eff_gain_proj_b[f] = gh;
            eff_gain_proj_b[N_BINS_44K + f] = gn;
        }
        Ok(Arc::new(PreparedVoiceV8 {
            base_instance_id: self.instance_id,
            planner,
            trunk,
            hd_sub_bias: pack.hd_sub_bias.clone(),
            eff_gain_proj_b,
            post_gain: pack.calib[6],
        }))
    }

    /// Creates a reusable single-thread streaming session bound initially to `voice`.
    ///
    /// # Errors
    ///
    /// Rejects a [`PreparedVoiceV8`] that was prepared against a different [`BaseModelV8`] instance.
    pub fn session(
        self: &Arc<Self>,
        voice: Arc<PreparedVoiceV8>,
        max_chunk: usize,
    ) -> Result<VoiceSessionV8, VoiceError> {
        VoiceSessionV8::new(Arc::clone(self), voice, max_chunk)
    }
}

/// Opaque, `Arc`-shareable pre-folded plug-in voice bound to a specific [`BaseModelV8`] instance,
/// ready for instant `< 0.1 µs` voice switching.
#[derive(Clone)]
pub struct PreparedVoiceV8 {
    base_instance_id: u64,
    pub(crate) planner: PreparedPlannerVoice,
    pub(crate) trunk: PreparedTrunkVoice,
    pub(crate) hd_sub_bias: Vec<f32>,
    pub(crate) eff_gain_proj_b: Vec<f32>,
    pub(crate) post_gain: f32,
}

impl Debug for PreparedVoiceV8 {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedVoiceV8")
            .field("base_instance_id", &self.base_instance_id)
            .field("post_gain", &self.post_gain)
            .field("calib", &self.planner.calib)
            .finish_non_exhaustive()
    }
}

impl PreparedVoiceV8 {
    /// Returns the voice's 8-element prosody calibration array.
    #[must_use]
    pub const fn calib(&self) -> [f32; 8] {
        self.planner.calib
    }

    /// Returns the voice's post-synthesis linear loudness calibration gain (`calib[6]`).
    #[must_use]
    pub const fn post_gain(&self) -> f32 {
        self.post_gain
    }
}

/// Single-thread reusable streaming session for `RuneVox` v8 supporting instant voice switching.
pub struct VoiceSessionV8 {
    base: Arc<BaseModelV8>,
    voice: Arc<PreparedVoiceV8>,
    max_chunk: usize,
    trunk_state: TrunkStateV8,
    head_state: WaveformHead44kState,
    z_chunk_buf: Vec<f32>,
    plan: Option<PhrasePlan>,
    source_seed: u64,
    cursor: usize,
    step_idx: usize,
    flushed: bool,
}

impl VoiceSessionV8 {
    /// Allocates all streaming histories and scratchpads once after verifying `voice` belongs to `base`.
    ///
    /// # Errors
    ///
    /// Returns an error if `voice` was prepared against a different [`BaseModelV8`] instance.
    pub fn new(
        base: Arc<BaseModelV8>,
        voice: Arc<PreparedVoiceV8>,
        max_chunk: usize,
    ) -> Result<Self, VoiceError> {
        if voice.base_instance_id != base.instance_id {
            return Err(VoiceError::new(
                "PreparedVoiceV8 was prepared for a different BaseModelV8 instance",
            ));
        }
        let mc = max_chunk.max(1);
        Ok(Self {
            base,
            voice,
            max_chunk: mc,
            trunk_state: TrunkStateV8::new(mc),
            head_state: WaveformHead44kState::new(mc),
            z_chunk_buf: vec![0.0_f32; mc * TRUNK_DIM_V8],
            plan: None,
            source_seed: 42,
            cursor: 0,
            step_idx: 0,
            flushed: false,
        })
    }

    /// Returns the shared frozen [`BaseModelV8`] backing this session.
    #[must_use]
    pub const fn base(&self) -> &Arc<BaseModelV8> {
        &self.base
    }

    /// Returns the currently attached [`PreparedVoiceV8`].
    #[must_use]
    pub const fn voice(&self) -> &Arc<PreparedVoiceV8> {
        &self.voice
    }

    /// Drops any active phrase plan and resets playback cursors so no prior plan can be consumed
    /// after synthesis exits.
    pub fn clear_plan(&mut self) {
        self.plan = None;
        self.cursor = 0;
        self.step_idx = 0;
        self.flushed = false;
    }

    /// Returns whether the active phrase plan has emitted its final OLA flush tail.
    #[must_use]
    pub const fn is_flushed(&self) -> bool {
        self.flushed
    }

    /// Instantly swaps the active plugged-in voice (`O(1)` `Arc` swap, zero allocations, clears active plan;
    /// streaming histories reset when the next phrase begins).
    ///
    /// # Errors
    ///
    /// Rejects a [`PreparedVoiceV8`] prepared against a different [`BaseModelV8`] instance without
    /// modifying the currently active voice or plan.
    pub fn set_voice(&mut self, voice: Arc<PreparedVoiceV8>) -> Result<(), VoiceError> {
        if voice.base_instance_id != self.base.instance_id {
            return Err(VoiceError::new(
                "cannot attach PreparedVoiceV8 prepared for a different BaseModelV8 instance",
            ));
        }
        self.voice = voice;
        self.clear_plan();
        Ok(())
    }

    /// Plans one phrase for the active voice and resets streaming state.
    ///
    /// # Errors
    ///
    /// Rejects invalid phones, options, or noise values.
    pub fn begin(
        &mut self,
        phones: &[u16],
        opts: PlanOptions,
        noise: PlanNoise,
    ) -> Result<&PhrasePlan, VoiceError> {
        self.begin_internal(phones, opts, noise, None, None)
    }

    /// Plans one phrase with optional request-scoped multi-phrase prosody continuity.
    ///
    /// # Errors
    ///
    /// Rejects invalid phones, options, or noise values.
    pub fn begin_with_continuity(
        &mut self,
        phones: &[u16],
        opts: PlanOptions,
        noise: PlanNoise,
        continuity: Option<(&mut RequestProsody, ContinuityStep)>,
    ) -> Result<&PhrasePlan, VoiceError> {
        self.begin_internal(phones, opts, noise, continuity, None)
    }

    /// Plans one phrase with caller-supplied `ProsodyFlow` initial noise `[N_ac + 1, 4]` for golden parity.
    ///
    /// # Errors
    ///
    /// Rejects invalid phones, options, or noise values.
    pub fn begin_with_flow_noise(
        &mut self,
        phones: &[u16],
        opts: PlanOptions,
        noise: PlanNoise,
        flow_y0: &[f32],
    ) -> Result<&PhrasePlan, VoiceError> {
        self.begin_internal(phones, opts, noise, None, Some(flow_y0))
    }

    fn begin_internal(
        &mut self,
        phones: &[u16],
        opts: PlanOptions,
        noise: PlanNoise,
        continuity: Option<(&mut RequestProsody, ContinuityStep)>,
        flow_y0: Option<&[f32]>,
    ) -> Result<&PhrasePlan, VoiceError> {
        let plan = self.base.planner.plan(
            phones,
            &self.voice.planner,
            opts,
            noise,
            continuity,
            flow_y0,
        )?;
        self.trunk_state.reset();
        self.head_state.reset();
        self.source_seed = noise.source_seed;
        self.cursor = 0;
        self.step_idx = 0;
        self.flushed = false;
        Ok(self.plan.insert(plan))
    }

    /// Streams the next chunk of `44.1 kHz` PCM samples according to `schedule`.
    ///
    /// # Errors
    ///
    /// Returns an error if `begin` has not been called or `schedule` exceeds `max_chunk`.
    pub fn next_chunk(
        &mut self,
        schedule: &ChunkSchedule,
        pcm_out: &mut Vec<f32>,
    ) -> Result<bool, VoiceError> {
        pcm_out.clear();
        let Some(plan) = self.plan.as_ref() else {
            return Err(VoiceError::new("next_chunk called before begin"));
        };
        if self.flushed {
            return Ok(false);
        }
        if self.cursor < plan.num_frames {
            let cs = schedule.size_at(self.step_idx);
            if cs > self.max_chunk {
                return Err(VoiceError::new(format!(
                    "chunk size {cs} exceeds session max_chunk {}",
                    self.max_chunk
                )));
            }
            let take = cs.min(plan.num_frames - self.cursor);
            let z_slice = &mut self.z_chunk_buf[..take * TRUNK_DIM_V8];
            self.base.trunk.stream_chunk(
                plan,
                &self.voice.trunk,
                self.cursor,
                take,
                &mut self.trunk_state,
                z_slice,
            );
            self.base.head.stream_step(
                z_slice,
                &plan.f0_osc_hz[self.cursor..self.cursor + take],
                &plan.v_hard[self.cursor..self.cursor + take],
                self.source_seed,
                &self.voice.hd_sub_bias,
                &self.voice.eff_gain_proj_b,
                &mut self.head_state,
                pcm_out,
            );
            self.cursor += take;
            self.step_idx += 1;
            if self.cursor == plan.num_frames {
                self.base.head.stream_flush(&mut self.head_state, pcm_out);
                self.flushed = true;
            }
            self.finalize_pcm_chunk(pcm_out)?;
            Ok(true)
        } else {
            self.base.head.stream_flush(&mut self.head_state, pcm_out);
            self.flushed = true;
            self.finalize_pcm_chunk(pcm_out)?;
            Ok(true)
        }
    }

    fn finalize_pcm_chunk(&mut self, pcm_out: &mut Vec<f32>) -> Result<(), VoiceError> {
        if (self.voice.post_gain - 1.0).abs() > 1e-6 {
            let g = self.voice.post_gain;
            for s in pcm_out.iter_mut() {
                *s *= g;
            }
        }
        if pcm_out.iter().any(|s| !s.is_finite()) {
            pcm_out.clear();
            self.clear_plan();
            return Err(VoiceError::new("synthesis produced non-finite PCM sample"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{Epilogue, LinearLayer, PackedLinear, PackedLinearI8};
    use crate::v8::schema::{RVVOICE_V1_SCHEMA_VERSION, rvvoice_v1_specs};
    use runevox_model::{DataType, ModelKind, TensorInput, TensorLayout, encode};

    #[test]
    fn voice_pack_rejects_extreme_controls_and_zero_fingerprint() {
        let specs = rvvoice_v1_specs();
        let make_pack = |fp: [u8; 32], flow_bias_val: f32| -> Vec<u8> {
            let mut bufs: Vec<(String, Vec<u64>, DataType, Vec<u8>)> = Vec::new();
            for s in &specs {
                if s.name == "voice.base_fingerprint" {
                    bufs.push((s.name.clone(), s.dims.clone(), DataType::UInt8, fp.to_vec()));
                } else if s.name == "voice.calib" {
                    let c = [18.0_f32, 2.0, -3.2, 0.8, 10.0, 26.0, 1.0, 0.0];
                    let bytes: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
                    bufs.push((s.name.clone(), s.dims.clone(), DataType::Float32, bytes));
                } else {
                    let n: usize = s.dims.iter().map(|&d| usize::try_from(d).unwrap()).product();
                    let val = if s.name.contains("scale") {
                        1.0_f32
                    } else if s.name == "voice.flow_g_bias" {
                        flow_bias_val
                    } else {
                        0.0_f32
                    };
                    let bytes: Vec<u8> = (0..n).flat_map(|_| val.to_le_bytes()).collect();
                    bufs.push((s.name.clone(), s.dims.clone(), DataType::Float32, bytes));
                }
            }
            let inputs: Vec<TensorInput<'_>> = bufs
                .iter()
                .map(|(n, d, dt, b)| TensorInput::new(n, *dt, TensorLayout::RowMajor, d, b))
                .collect();
            encode(ModelKind::InferenceWeights, RVVOICE_V1_SCHEMA_VERSION, &inputs).unwrap()
        };

        // Valid pack loads cleanly.
        assert!(VoicePackV8::from_bytes(&make_pack([0xAB; 32], 0.5)).is_ok());
        // Zero fingerprint rejected.
        assert!(VoicePackV8::from_bytes(&make_pack([0x00; 32], 0.5)).is_err());
        // Extreme finite flow bias rejected before it can overflow prosody.
        assert!(VoicePackV8::from_bytes(&make_pack([0xAB; 32], 1.0e6)).is_err());
    }

    #[test]
    fn forward_with_film_matches_across_fp32_and_i8_backends() {
        let w = vec![0.125_f32; 8 * 8];
        let x = [1.0_f32, -2.0, 0.5, 1.5, -0.5, 2.0, -1.0, 0.25];
        let gamma = [1.2_f32, 0.8, 1.1, 0.9, 1.3, 0.7, 1.0, 1.4];
        let beta = [0.5_f32, -0.5, 0.25, -0.25, 1.0, -1.0, 0.0, 0.75];

        let fp32 = LinearLayer::Fp32(PackedLinear::pack(&w, None, 8, 8));
        let i8l = LinearLayer::I8(PackedLinearI8::pack_from_f32(&w, None, 8, 8));
        let eff: Vec<f32> = i8l
            .i8_scales()
            .unwrap()
            .iter()
            .zip(&gamma)
            .map(|(&s, &g)| s * g)
            .collect();

        let mut out_f32 = [0.0_f32; 8];
        let mut out_i8 = [0.0_f32; 8];
        let mut xq = [0_i8; 8];
        let mut xs = [0.0_f32; 1];
        let mut tmp = [0.0_f32; 8];
        fp32.forward_with_film(&x, 1, &mut out_f32, false, Epilogue::Silu, &mut xq, &mut xs, &gamma, &[], &beta, &mut tmp);
        i8l.forward_with_film(&x, 1, &mut out_i8, false, Epilogue::Silu, &mut xq, &mut xs, &gamma, &eff, &beta, &mut tmp);
        for (a, b) in out_f32.iter().zip(&out_i8) {
            assert!((a - b).abs() < 2e-2, "film mismatch {a} vs {b}");
        }
    }

    #[test]
    fn v8_invalid_begin_with_flow_noise_preserves_active_session_state() {
        let workspace = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let explicit_dir = std::env::var_os("RUNEVOX_V8_TEST_DIR").map(std::path::PathBuf::from);
        let v8_dir = explicit_dir
            .clone()
            .unwrap_or_else(|| workspace.join("data/runevox_v8/android"));
        let base_path = v8_dir.join("base-en-44k.runevox");
        let voice_path = v8_dir.join("voices/hifi_6097.rvvoice");
        if explicit_dir.is_none() && !(base_path.is_file() && voice_path.is_file()) {
            return;
        }
        let base =
            BaseModelV8::from_bytes(&std::fs::read(&base_path).expect("read v8 base")).expect("load base");
        let voice = base
            .prepare_voice_bytes(&std::fs::read(&voice_path).expect("read v8 voice"))
            .expect("prepare voice");
        let phones = [50_u16, 156, 25, 4];
        let opts = PlanOptions::v8_default();
        let noise = PlanNoise::from_seed(42);
        let sched = ChunkSchedule::default_balanced();

        // Reference full stream with zero interruption.
        let mut ref_sess = base.session(Arc::clone(&voice), 32).expect("ref session");
        ref_sess.begin(&phones, opts, noise).expect("ref begin");
        let mut ref_wav = Vec::new();
        let mut buf = Vec::new();
        while ref_sess.next_chunk(&sched, &mut buf).expect("ref chunk") {
            ref_wav.extend_from_slice(&buf);
        }

        // Start a session, emit one chunk, then call begin_with_flow_noise / begin with invalid inputs.
        let mut sess = base.session(voice, 32).expect("session");
        sess.begin(&phones, opts, noise).expect("begin");
        let mut got_wav = Vec::new();
        assert!(sess.next_chunk(&sched, &mut buf).expect("chunk 0"));
        got_wav.extend_from_slice(&buf);

        assert!(sess.begin_with_flow_noise(&phones, opts, noise, &[0.0_f32; 4]).is_err());
        let mut bad_nan = vec![0.0_f32; 16];
        bad_nan[0] = f32::NAN;
        assert!(sess.begin_with_flow_noise(&phones, opts, noise, &bad_nan).is_err());
        assert!(
            sess.begin(
                &phones,
                PlanOptions {
                    flow_steps: usize::MAX,
                    ..opts
                },
                noise
            )
            .is_err()
        );

        // Remaining chunks must continue bit-identically with zero corrupted history.
        while sess.next_chunk(&sched, &mut buf).expect("rest chunks") {
            got_wav.extend_from_slice(&buf);
        }
        assert_eq!(got_wav, ref_wav);
    }
}
