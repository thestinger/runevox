//! Shared streaming session error and adaptive chunk-schedule types for `RuneVox` v8.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use crate::planner::PlanError;

/// Reports load, validation, or runtime errors from the `RuneVox` v8 voice engine.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VoiceError(String);

impl From<PlanError> for VoiceError {
    fn from(error: PlanError) -> Self {
        Self(error.to_string())
    }
}

impl VoiceError {
    /// Creates a new error message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl Display for VoiceError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for VoiceError {}

/// Adaptive acoustic-frame chunk schedule balancing first-audio latency and steady-state GEMM efficiency.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChunkSchedule {
    /// Initial ramp of frame chunk sizes (e.g. `[2, 4, 8]` or `[3, 8]`).
    pub ramp: Vec<usize>,
    /// Steady-state chunk size used after `ramp` is exhausted.
    pub steady: usize,
}

impl ChunkSchedule {
    /// Default balanced schedule: `[3, 8]` ramp (`768` samples = `17.4 ms` first callback after
    /// `768`-sample OLA prime at `44.1 kHz`, then `4,096` samples = `92.9 ms`), then `16` frames
    /// (`8,192` samples = `185.8 ms`) steady-state. When Sonic is active, the text synthesizer
    /// uses a `[5, 11, 8]` ramp with the same steady-state size for this schedule.
    #[must_use]
    pub fn default_balanced() -> Self {
        Self {
            ramp: vec![3, 8],
            steady: 16,
        }
    }

    /// Ultra-low-latency schedule: `[2, 4, 8]` ramp (`256` samples = `5.8 ms` first callback at
    /// `44.1 kHz`), then `16` frames steady-state.
    #[must_use]
    pub fn low_latency() -> Self {
        Self {
            ramp: vec![2, 4, 8],
            steady: 16,
        }
    }

    /// Maximum single chunk size in this schedule.
    #[must_use]
    pub fn max_chunk(&self) -> usize {
        self.ramp
            .iter()
            .copied()
            .chain(core::iter::once(self.steady))
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// Returns the chunk size for step index `step_idx`.
    #[must_use]
    pub fn size_at(&self, step_idx: usize) -> usize {
        self.ramp
            .get(step_idx)
            .copied()
            .unwrap_or(self.steady)
            .max(1)
    }
}
