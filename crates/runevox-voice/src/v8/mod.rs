//! Native `44.1 kHz` multi-speaker `RuneVox` v8 runtime (`base.runevox` + plug-in `.rvvoice`).
//!
//! Architecture:
//! - Frozen `base.runevox` (`0x5256_0801`, `~4.87 MB` W8A8+FP16): speaker-free linguistic encoder,
//!   `PhonePlannerV8(ProsodyFlow)`, 3-pass `AcousticPhoneAdapterV8`, strictly-causal `UnifiedTrunkV8`
//!   (`8x 256/448`, `L=1`), and native `44.1 kHz` `H1024Full513Slim` waveform head (`4.65M` MACs/frame).
//! - Plug-in `.rvvoice` v1 (`0x5256_5601`, `~27 KB` FP16/FP32): Tier 1b zero-MAC controls that fold
//!   into the `W8A8` GEMM `(scales, bias)` epilogue and `head.gain_proj_b` once at voice prepare time
//!   (`< 10 µs`, `0` weight copies, `0` extra hot-path MACs).

pub mod head44k;
pub mod planner;
pub mod schema;
pub mod session;
pub mod trunk;

pub use head44k::{FastRfft1024, SourceState44k, WaveformHead44k, WaveformHead44kState};
pub use planner::Stage2PlannerV8;
pub use schema::{
    HOP_SAMPLES_44K, N_BINS_44K, N_FFT_44K, RUNEVOX_V8_SCHEMA_VERSION, RVVOICE_V1_SCHEMA_VERSION,
    SAMPLE_RATE_44K, SUB_HOP_SAMPLES_44K, TRUNK_DIM_V8, TRUNK_EXP_V8, VoicePackV8,
    is_runevox_v8_w8_tensor, runevox_v8_base_specs, rvvoice_v1_specs,
};
pub use session::{BaseModelV8, PreparedVoiceV8, VoiceSessionV8};
#[cfg(feature = "frontend")]
pub use crate::text_synth::VoiceSynthesizerV8;
pub use trunk::{PreparedTrunkVoice, TrunkStateV8, UnifiedTrunkV8};
