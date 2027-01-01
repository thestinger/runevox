//! Native Rust ARM64 NEON + `i8mm`/`dotprod` streaming multi-voice TTS runtime for `RuneVox` v8 (`44.1 kHz`).
//!
//! Executes the split-architecture `RuneVox` v8 pipeline (`PhonePlannerV8` with `ProsodyFlow`
//! OT-CFM and `A = S * L` shared knots, 3-pass looped `AcousticPhoneAdapterV8`, strictly causal
//! `UnifiedTrunkV8` (`L=1`, `8x 256/448`, `W8A8`), and 75%-overlap `H1024Full513Slim` harmonic+noise
//! `44.1 kHz` waveform head) with plug-in `.rvvoice` Tier 1b voice packs, single-thread
//! zero-allocation streaming, and native formant-preserving speed/pitch controls.

#![deny(unsafe_code)]

pub mod kernels;
pub mod planner;
pub mod schema;
pub mod session;
pub mod text_synth;
pub mod v8;
pub mod waveform_head;

#[cfg(test)]
#[path = "../../test_assets.rs"]
mod test_assets;

pub use planner::{
    ContinuityStep, MAX_FLOW_STEPS, MAX_PHONES, PhrasePlan, PlanError, PlanNoise, PlanOptions,
    RequestProsody, extract_phone_side_features,
};
#[cfg(feature = "frontend")]
pub use runevox_runtime::SlashDateOrder;
pub use schema::SchemaError;
pub use session::{ChunkSchedule, VoiceError};
pub use text_synth::StreamTiming;
#[cfg(feature = "frontend")]
pub use text_synth::{TextSynthesizer, VoiceSynthesizerV8, WordMarker};
pub use waveform_head::FastRfft512;
