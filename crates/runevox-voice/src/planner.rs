//! Shared phone-rate planning types, prosody continuity state, deterministic linguistic side
//! features, shared-knot `A = S * L` prosody rendering, and pacing-hardened duration allocation
//! for `RuneVox` v8.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use crate::schema::{MAX_DURATION, SIDE_FEAT_DIM, VOCAB_SIZE};

/// Maximum phone tokens accepted in a single planner request.
pub const MAX_PHONES: usize = 512;
/// Maximum Euler ODE steps accepted by `ProsodyFlow` (guards against runaway work).
pub const MAX_FLOW_STEPS: usize = 32;
/// Maximum magnitude allowed for whitened caller/continuity noise latents (covers full 53-bit
/// Box-Muller radius `sqrt(-2 * ln(2^-53)) ≈ 8.5717` while preventing `f32` overflow).
const MAX_LATENT_ABS: f32 = 16.0;

/// Reports invalid planner inputs or options.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlanError(String);

impl PlanError {
    /// Creates a new planner validation error.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl Display for PlanError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for PlanError {}

const SPACE_ID: u16 = 16;
pub(crate) const STRESS_PRIMARY_ID: u16 = 156;
pub(crate) const STRESS_SECONDARY_ID: u16 = 157;

const PCLASS_VOWEL: u8 = 3;
const PCLASS_NASAL: u8 = 4;
const PCLASS_SONORANT: u8 = 5;
const PCLASS_VOICED_OBST: u8 = 6;

/// Exact phonological class lookup table matching `research/runevox_v7/features.py` (`PHONE_CLASS_LUT`).
const PHONE_CLASS_LUT: [u8; VOCAB_SIZE] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 6, 7, 6, 3, 7, 6, 7, 3, 5, 7, 5, 4, 4, 3,
    7, 7, 5, 7, 7, 3, 6, 5, 7, 5, 6, 3, 6, 7, 6, 3, 7, 6, 7, 3, 5, 7, 5, 4, 4, 3, 7, 7, 5, 7, 7, 3,
    6, 5, 7, 5, 6, 3, 3, 3, 3, 6, 6, 6, 3, 7, 7, 6, 6, 6, 6, 3, 3, 3, 3, 3, 3, 3, 7, 7, 6, 6, 6, 6,
    6, 7, 7, 5, 7, 3, 3, 6, 5, 7, 5, 5, 5, 4, 7, 5, 4, 4, 4, 4, 3, 3, 7, 7, 3, 3, 7, 5, 5, 5, 5, 5,
    5, 5, 7, 7, 7, 7, 3, 3, 5, 6, 3, 6, 3, 7, 7, 5, 7, 6, 6, 6, 7, 7, 6, 6, 7, 7, 7, 7, 2, 2, 3, 3,
    7, 7, 7, 7, 7, 7, 7, 7, 3, 7, 7, 7, 7, 7, 7, 7, 7, 3, 3, 7,
];

/// Exact punctuation clause-group lookup table matching `research/runevox_v7/features.py` (`PUNCT_GROUP_LUT`).
const PUNCT_GROUP_LUT: [i8; VOCAB_SIZE] = [
    -1, 4, 4, 1, 0, 3, 2, 3, 2, 4, 0, 5, 5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1,
];

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[allow(clippy::cast_precision_loss)]
fn splitmix64_u01(state: &mut u64) -> f64 {
    // Map top 53 bits to (0, 1] for log safety.
    let bits = (splitmix64_next(state) >> 11) + 1;
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[allow(clippy::cast_possible_truncation)]
pub(crate) fn splitmix64_normal_pair(state: &mut u64) -> (f32, f32) {
    let u1 = splitmix64_u01(state);
    let u2 = splitmix64_u01(state);
    let r = libm::sqrt(-2.0 * libm::log(u1));
    let theta = core::f64::consts::TAU * u2;
    ((r * libm::cos(theta)) as f32, (r * libm::sin(theta)) as f32)
}

/// Standard-normal latent draws + excitation seeds consumed by `RuneVox` v8.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanNoise {
    /// Standard-normal draws for the 2D Cholesky phrase baseline `[mu_f0, rmed]`.
    pub base_eps: [f32; 2],
    /// Deterministic `SplitMix64` seed for `ProsodyFlow` initial Gaussian noise `[N_ac + 1, 4]`.
    pub flow_seed: u64,
    /// Deterministic `SplitMix64` counter-noise seed for the waveform head.
    pub source_seed: u64,
}

impl PlanNoise {
    /// Deterministic zero noise (temperature-0 mean plan).
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            base_eps: [0.0; 2],
            flow_seed: 42,
            source_seed: 42,
        }
    }

    /// Generates reproducible standard-normal draws using `SplitMix64` + f64 Box-Muller (`libm`).
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let mut s_base = seed ^ 0x51A7_E301;
        let (e0, e1) = splitmix64_normal_pair(&mut s_base);
        Self {
            base_eps: [e0, e1],
            flow_seed: seed ^ 0x51A7_E309,
            source_seed: seed,
        }
    }
}

/// Minimum native planner speaking-rate multiplier before Sonic absorbs the remainder.
pub const NATIVE_SPEED_MIN: f32 = 0.5;
/// Maximum native planner speaking-rate multiplier before Sonic absorbs the remainder.
pub const NATIVE_SPEED_MAX: f32 = 1.5;
/// Minimum native planner pitch multiplier before Sonic absorbs the remainder.
pub const NATIVE_PITCH_MIN: f32 = 0.70;
/// Maximum native planner pitch multiplier before Sonic absorbs the remainder.
pub const NATIVE_PITCH_MAX: f32 = 1.50;

/// Continuity parameters applied to one continuation phrase in unity-speed / unity-pitch coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuityStep {
    /// Stationary AR(1) correlation coefficients for the 2D whitened phrase baseline
    /// `[mu_f0_st, rmed_log_rms]`, each clamped to `0.0..=0.75`.
    pub base_alpha: [f32; 2],
    /// Convex EMA weight for `ln(rate_lex)` across mid-sentence splits, clamped to `0.0..=0.50`.
    pub rate_lex_beta: f32,
}

/// Request-scoped prosody carry state held on the stack for a single `synthesize` request.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RequestProsody {
    has_prev: bool,
    e_base: [f32; 2],
    log_rate_lex: f32,
}

impl RequestProsody {
    /// Creates an empty request-scoped prosody state (first phrase runs bit-identically to standalone).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            has_prev: false,
            e_base: [0.0; 2],
            log_rate_lex: 0.0,
        }
    }

    /// Advances the stationary AR(1) baseline latent and convex `ln(rate_lex)` EMA in unity coordinates.
    ///
    /// Non-finite inputs or coefficients are sanitized to `0.0` so invalid caller values can never
    /// poison subsequent phrases.
    #[must_use]
    pub fn step(
        &mut self,
        raw_base_eps: [f32; 2],
        raw_log_rate_lex: f32,
        step: ContinuityStep,
    ) -> ([f32; 2], f32) {
        let rate_log_bound = libm::logf(1.25);
        let clean_eps = [
            if raw_base_eps[0].is_finite() {
                raw_base_eps[0].clamp(-MAX_LATENT_ABS, MAX_LATENT_ABS)
            } else {
                0.0
            },
            if raw_base_eps[1].is_finite() {
                raw_base_eps[1].clamp(-MAX_LATENT_ABS, MAX_LATENT_ABS)
            } else {
                0.0
            },
        ];
        let clean_lr = if raw_log_rate_lex.is_finite() {
            raw_log_rate_lex.clamp(-rate_log_bound, rate_log_bound)
        } else {
            0.0
        };
        let (e_cur, lr_cur) = if self.has_prev {
            let mut e_next = [0.0_f32; 2];
            for d in 0..2 {
                let a = if step.base_alpha[d].is_finite() {
                    step.base_alpha[d].clamp(0.0, 0.75)
                } else {
                    0.0
                };
                let prev = if self.e_base[d].is_finite() {
                    self.e_base[d].clamp(-MAX_LATENT_ABS, MAX_LATENT_ABS)
                } else {
                    0.0
                };
                let innov = libm::sqrtf((1.0 - a * a).max(0.0));
                e_next[d] = a
                    .mul_add(prev, innov * clean_eps[d])
                    .clamp(-MAX_LATENT_ABS, MAX_LATENT_ABS);
            }
            let b = if step.rate_lex_beta.is_finite() {
                step.rate_lex_beta.clamp(0.0, 0.50)
            } else {
                0.0
            };
            let prev_lr = if self.log_rate_lex.is_finite() {
                self.log_rate_lex.clamp(-rate_log_bound, rate_log_bound)
            } else {
                0.0
            };
            let lr_next = b
                .mul_add(prev_lr, (1.0 - b) * clean_lr)
                .clamp(-rate_log_bound, rate_log_bound);
            (e_next, lr_next)
        } else {
            (clean_eps, clean_lr)
        };
        self.has_prev = true;
        self.e_base = e_cur;
        self.log_rate_lex = lr_cur;
        (e_cur, lr_cur)
    }
}

/// Prosody sampling, ODE solver, duration-rate, and native pitch options for `PhonePlannerV8`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanOptions {
    /// Phrase-level 2D baseline `[mu_f0, rmed]` temperature (qualified default: `0.0`).
    pub base_temp: f32,
    /// `ProsodyFlow` initial noise temperature (qualified v8 default: `0.70`).
    pub prosody_temp: f32,
    /// Number of Euler ODE integration steps (qualified v8 default: `4`).
    pub flow_steps: usize,
    /// Native planner speaking-rate multiplier (`1.0` = natural speed; clamped to `0.5..=1.5`).
    pub speed: f32,
    /// Native planner pitch multiplier (`1.0` = natural pitch; clamped to `0.70..=1.50`).
    pub pitch: f32,
}

impl PlanOptions {
    /// Qualified defaults for native `44.1 kHz` multi-speaker `RuneVox` v8 (`prosody_temp = 0.70`,
    /// `4` Euler `ProsodyFlow` steps).
    #[must_use]
    pub const fn v8_default() -> Self {
        Self {
            base_temp: 0.0,
            prosody_temp: 0.70,
            flow_steps: 4,
            speed: 1.0,
            pitch: 1.0,
        }
    }
}

impl Default for PlanOptions {
    fn default() -> Self {
        Self::v8_default()
    }
}

/// Complete deterministic phrase plan consumed incrementally by the causal acoustic generator.
#[derive(Clone, Debug)]
pub struct PhrasePlan {
    /// Number of input phones `P`.
    pub num_phones: usize,
    /// Total utterance length `T` in acoustic frames (`sum(durations)`).
    pub num_frames: usize,
    /// Unscaled (`speed = 1.0`) total utterance length in acoustic frames.
    pub base_num_frames: usize,
    /// Unscaled duration of the final separator, or zero when the last phone is lexical.
    pub base_final_separator_frames: usize,
    /// Realized native duration-scaling speedup (`base_num_frames / num_frames`).
    pub effective_speed: f32,
    /// Integer frame durations per phone (`[P]`, each in `1..=64`).
    pub durations: Vec<usize>,
    /// Expected continuous duration per phone (`[P]`, parity tap).
    pub exp_dur: Vec<f32>,
    /// Pre-projected phone acoustic features (`[P, 256]`, `in_proj_phone @ h_ac`).
    pub phone_proj: Vec<f32>,
    /// Hard frame voicing mask (`[T]`, `0.0` or `1.0`).
    pub v_hard: Vec<f32>,
    /// Unity-pitch frame F0 in continuous clamped physical semitones relative to 55 Hz (`[T]`,
    /// while `f0_std` is masked to `0.0` where unvoiced).
    pub f0_st: Vec<f32>,
    /// Unity-pitch standardized frame F0 fed into the trunk (`[T]`, `0.0` where unvoiced).
    pub f0_std: Vec<f32>,
    /// Pitch-scaled oscillator F0 in Hz fed into `WaveformHead44k` (`[T]`, formant-preserving).
    pub f0_osc_hz: Vec<f32>,
    /// Standardized frame log-RMS fed into the trunk (`[T]`).
    pub rms: Vec<f32>,
    /// Frame-to-phone lookup index (`[T]`).
    pub phone_idx: Vec<usize>,
    /// 5 deterministic frame timing features (`[T, 5]`).
    pub timing: Vec<f32>,
    /// 22 deterministic phone-level side features (`[P, 22]`).
    pub side_feats: Vec<f32>,
    /// Planner output hidden states (`[P, 192]`, for parity inspection).
    pub h_phone: Vec<f32>,
    /// Unit-RMSNormed adapter output hidden states (`[P, 192]`, prior to folded `adapter.out_norm.weight`).
    pub h_ac: Vec<f32>,
}

fn is_punct_id(pid: u16) -> bool {
    (1..=15).contains(&pid)
}

/// Vowels, nasals, liquids and glides.
#[cfg(feature = "frontend")]
pub(crate) fn is_sonorant(pid: u16) -> bool {
    matches!(
        PHONE_CLASS_LUT[(pid as usize).min(VOCAB_SIZE - 1)],
        PCLASS_VOWEL | PCLASS_NASAL | PCLASS_SONORANT
    )
}

/// Computes the 22 deterministic linguistic/prosodic side features per phone (`[P, 22]` FP32).
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::too_many_lines)]
pub fn extract_phone_side_features(phones: &[u16]) -> Vec<f32> {
    let p_len = phones.len();
    let mut feats = vec![0.0_f32; p_len * SIDE_FEAT_DIM];
    if p_len == 0 {
        return feats;
    }
    let inv_log257 = 1.0 / libm::log1p(256.0);
    let inv_log33 = 1.0 / libm::log1p(32.0);
    let inv_log65 = 1.0 / libm::log1p(64.0);

    for i in 0..p_len {
        feats[i * SIDE_FEAT_DIM] = (i as f32 + 0.5) / (p_len as f32);
    }

    // Extract lexical word spans (contiguous non-separator tokens).
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    for (i, &pid) in phones.iter().enumerate() {
        let is_sep = pid == SPACE_ID || is_punct_id(pid) || pid == 0;
        if is_sep {
            if let Some(s) = start.take() {
                spans.push((s, i));
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        spans.push((s, p_len));
    }

    for &(s, e) in &spans {
        let wlen = (e - s) as f64;
        let wlen_feat = (libm::log1p(wlen) * inv_log33) as f32;
        for i in s..e {
            feats[i * SIDE_FEAT_DIM + 1] = ((i - s) as f32 + 0.5) / (wlen as f32);
            feats[i * SIDE_FEAT_DIM + 9] = wlen_feat;
        }
        feats[(e - 1) * SIDE_FEAT_DIM + 8] = 1.0;
    }

    let mut last_punct: isize = -1;
    for (i, &pid) in phones.iter().enumerate() {
        #[allow(clippy::cast_possible_wrap)]
        let dist = (i as isize - last_punct) as f64;
        feats[i * SIDE_FEAT_DIM + 2] = (libm::log1p(dist) * inv_log257) as f32;
        if is_punct_id(pid) {
            #[allow(clippy::cast_possible_wrap)]
            {
                last_punct = i as isize;
            }
        }
    }

    #[allow(clippy::cast_possible_wrap)]
    let mut next_punct: isize = p_len as isize;
    for i in (0..p_len).rev() {
        let pid = phones[i];
        #[allow(clippy::cast_possible_wrap)]
        let dist = (next_punct - i as isize) as f64;
        feats[i * SIDE_FEAT_DIM + 3] = (libm::log1p(dist) * inv_log257) as f32;
        if is_punct_id(pid) {
            #[allow(clippy::cast_possible_wrap)]
            {
                next_punct = i as isize;
            }
        }
    }

    for (i, &pid) in phones.iter().enumerate() {
        feats[i * SIDE_FEAT_DIM + 4] = if pid == SPACE_ID { 1.0 } else { 0.0 };
        feats[i * SIDE_FEAT_DIM + 5] = if is_punct_id(pid) { 1.0 } else { 0.0 };
        if i > 0 {
            feats[i * SIDE_FEAT_DIM + 6] = if phones[i - 1] == STRESS_PRIMARY_ID {
                1.0
            } else {
                0.0
            };
            feats[i * SIDE_FEAT_DIM + 7] = if phones[i - 1] == STRESS_SECONDARY_ID {
                1.0
            } else {
                0.0
            };
        }
    }

    // Features 13..=18: following clause-ending punctuation class broadcast backwards.
    let mut cur_pgrp: usize = 5;
    for i in (0..p_len).rev() {
        let pid = (phones[i] as usize).min(VOCAB_SIZE - 1);
        let pg = PUNCT_GROUP_LUT[pid];
        if pg >= 0 {
            cur_pgrp = pg.cast_unsigned() as usize;
        }
        feats[i * SIDE_FEAT_DIM + 13 + cur_pgrp] = 1.0;
    }

    // Features 10..=12, 19, 20: word index, words since/to punct, primary stress in word, syllable pos.
    let n_words = spans.len();
    if n_words > 0 {
        let mut punct_before = vec![false; n_words];
        for w in 1..n_words {
            let prev_e = spans[w - 1].1;
            let cur_s = spans[w].0;
            if phones[prev_e..cur_s]
                .iter()
                .any(|&p| PUNCT_GROUP_LUT[(p as usize).min(VOCAB_SIZE - 1)] >= 0)
            {
                punct_before[w] = true;
            }
        }
        let mut words_since = vec![0usize; n_words];
        let mut c = 0usize;
        for w in 0..n_words {
            if w == 0 || punct_before[w] {
                c = 0;
            } else {
                c += 1;
            }
            words_since[w] = c;
        }
        let mut words_to = vec![0usize; n_words];
        c = 0;
        for w in (0..n_words).rev() {
            if w + 1 == n_words || punct_before[w + 1] {
                c = 0;
            } else {
                c += 1;
            }
            words_to[w] = c;
        }
        for (w, &(s, e)) in spans.iter().enumerate() {
            let w_pos = (w as f32 + 0.5) / (n_words as f32);
            let ws = (libm::log1p(words_since[w] as f64) * inv_log65) as f32;
            let wt = (libm::log1p(words_to[w] as f64) * inv_log65) as f32;
            let has_pri = phones[s..e].contains(&STRESS_PRIMARY_ID);

            let mut cur_syl = 0usize;
            let mut prev_vowel = false;
            let mut syl_idx = Vec::with_capacity(e - s);
            for &pid in &phones[s..e] {
                let pc = PHONE_CLASS_LUT[(pid as usize).min(VOCAB_SIZE - 1)];
                let cur_vowel = pc == PCLASS_VOWEL;
                if cur_vowel && !prev_vowel {
                    cur_syl += 1;
                }
                prev_vowel = cur_vowel;
                syl_idx.push(cur_syl.max(1) as f32);
            }
            let n_syl = cur_syl.max(1) as f32;
            for (j, i) in (s..e).enumerate() {
                let base = i * SIDE_FEAT_DIM;
                feats[base + 10] = w_pos;
                feats[base + 11] = ws;
                feats[base + 12] = wt;
                if has_pri {
                    feats[base + 19] = 1.0;
                }
                feats[base + 20] = (syl_idx[j] - 0.5) / n_syl;
            }
        }
    }

    // Feature 21: pitch-bearing indicator.
    for (i, &pid) in phones.iter().enumerate() {
        let pc = PHONE_CLASS_LUT[(pid as usize).min(VOCAB_SIZE - 1)];
        feats[i * SIDE_FEAT_DIM + 21] = match pc {
            PCLASS_VOWEL | PCLASS_NASAL | PCLASS_SONORANT => 1.0,
            PCLASS_VOICED_OBST => 0.5,
            _ => 0.0,
        };
    }
    feats
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn build_acoustic_knot_spans(
    phones: &[u16],
    durations: &[usize],
) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>) {
    let ac_idx: Vec<usize> = phones
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| (p != STRESS_PRIMARY_ID && p != STRESS_SECONDARY_ID).then_some(i))
        .collect();
    let total_t: usize = durations.iter().sum();
    if ac_idx.is_empty() {
        return (vec![0], vec![total_t], vec![0.0], vec![total_t as f64]);
    }
    let n = ac_idx.len();
    let mut span_d = vec![0usize; n];
    let mut ac_pos = 0usize;
    for (i, &d) in durations.iter().enumerate() {
        while ac_pos + 1 < n && ac_idx[ac_pos] < i {
            ac_pos += 1;
        }
        span_d[ac_pos] += d;
    }
    let mut starts = Vec::with_capacity(n);
    let mut ends = Vec::with_capacity(n);
    let mut acc = 0usize;
    for &sd in &span_d {
        starts.push(acc as f64);
        acc += sd;
        ends.push(acc as f64);
    }
    (ac_idx, span_d, starts, ends)
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub(crate) fn render_shared_knots(knots: &[f32], starts: &[f64], ends: &[f64], num_frames: usize) -> Vec<f32> {
    if num_frames == 0 {
        return Vec::new();
    }
    let n = starts.len();
    let k_len = 2 * n + 1;
    debug_assert_eq!(knots.len(), k_len);
    let mut taus = vec![0.0_f64; k_len];
    for i in 0..n {
        taus[2 * i] = starts[i];
        taus[2 * i + 1] = f64::midpoint(starts[i], ends[i]);
    }
    taus[2 * n] = ends[n - 1];

    // Exact match to `np.interp(arange(T) + 0.5, taus, knots)` in f64.
    let mut y = vec![0.0_f64; num_frames];
    let mut seg = 0usize;
    for (t, slot) in y.iter_mut().enumerate() {
        let x = t as f64 + 0.5;
        if x <= taus[0] {
            *slot = f64::from(knots[0]);
        } else if x >= taus[k_len - 1] {
            *slot = f64::from(knots[k_len - 1]);
        } else {
            while seg + 1 < k_len && taus[seg + 1] < x {
                seg += 1;
            }
            let x0 = taus[seg];
            let x1 = taus[seg + 1];
            let denom = (x1 - x0).max(1e-9);
            let alpha = ((x - x0) / denom).clamp(0.0, 1.0);
            let y0 = f64::from(knots[seg]);
            let y1 = f64::from(knots[seg + 1]);
            *slot = y0 + alpha * (y1 - y0);
        }
    }

    if num_frames < 3 {
        return y.into_iter().map(|v| v as f32).collect();
    }
    // Binomial [1, 4, 6, 4, 1] / 16 with edge replication.
    let mut out = vec![0.0_f32; num_frames];
    for (t, slot) in out.iter_mut().enumerate() {
        let get = |idx: isize| -> f64 {
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
            let clamped = idx.clamp(0, (num_frames - 1) as isize) as usize;
            y[clamped]
        };
        #[allow(clippy::cast_possible_wrap)]
        let ti = t as isize;
        let s = (get(ti - 2)
            + 4.0 * get(ti - 1)
            + 6.0 * get(ti)
            + 4.0 * get(ti + 1)
            + get(ti + 2))
            / 16.0;
        *slot = s as f32;
    }
    out
}

pub(crate) fn interpolate_and_morph_voicing(
    v_knots: &[f32],
    n_ac: usize,
    ac_frame_idx: &[usize],
    ac_timing: &[f32],
    num_frames: usize,
) -> Vec<f32> {
    let mut v_cont = vec![[0.0_f32; 3]; n_ac];
    for i in 0..n_ac {
        let l_i = v_knots[i * 3];
        let m_i = v_knots[i * 3 + 1];
        let r_i = v_knots[i * 3 + 2];
        let left = if i == 0 {
            l_i
        } else {
            f32::midpoint(v_knots[(i - 1) * 3 + 2], l_i)
        };
        let right = if i + 1 == n_ac {
            r_i
        } else {
            f32::midpoint(r_i, v_knots[(i + 1) * 3])
        };
        v_cont[i] = [left, m_i, right];
    }

    let mut v_bool = vec![false; num_frames];
    for t in 0..num_frames {
        let p = ac_frame_idx[t];
        let u = ac_timing[t * 5];
        let [k0, k1, k2] = v_cont[p];
        let logit = if u <= 0.5 {
            let alpha = (2.0 * u).clamp(0.0, 1.0);
            (1.0 - alpha) * k0 + alpha * k1
        } else {
            let alpha = (2.0 * (u - 0.5)).clamp(0.0, 1.0);
            (1.0 - alpha) * k1 + alpha * k2
        };
        v_bool[t] = logit > 0.0;
    }

    // Unified morphology M(min_voiced_run=2, max_uv_gap=2):
    // 1. Drop isolated voiced runs < 2 frames.
    let mut i = 0usize;
    while i < num_frames {
        if v_bool[i] {
            let mut j = i;
            while j < num_frames && v_bool[j] {
                j += 1;
            }
            if j - i < 2 {
                v_bool[i..j].fill(false);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    // 2. Fill interior unvoiced gaps of 1..=2 frames flanked by voiced runs.
    i = 0;
    while i < num_frames {
        if v_bool[i] {
            i += 1;
        } else {
            let mut j = i;
            while j < num_frames && !v_bool[j] {
                j += 1;
            }
            if (1..=2).contains(&(j - i)) && i > 0 && j < num_frames && v_bool[i - 1] && v_bool[j] {
                v_bool[i..j].fill(true);
            }
            i = j;
        }
    }

    v_bool
        .into_iter()
        .map(|b| if b { 1.0 } else { 0.0 })
        .collect()
}

/// Deterministic capped proportional allocation with f64 largest-remainder tie-break by index.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn allocate_group_extras(weights: &[f64], total_extra: usize, cap: usize) -> Vec<usize> {
    let k_len = weights.len();
    let mut out = vec![0usize; k_len];
    if k_len == 0 || total_extra == 0 {
        return out;
    }
    let mut rem = total_extra.min(k_len * cap);
    let w: Vec<f64> = weights.iter().map(|&v| v.max(1e-4)).collect();
    let mut active = vec![true; k_len];

    while rem > 0 && active.iter().any(|&a| a) {
        let idx: Vec<usize> = (0..k_len).filter(|&i| active[i]).collect();
        let w_sum: f64 = idx.iter().map(|&i| w[i]).sum();
        let raw: Vec<f64> = idx.iter().map(|&i| (rem as f64) * (w[i] / w_sum)).collect();
        let mut any_over = false;
        for (j, &ti) in idx.iter().enumerate() {
            let headroom = (cap - out[ti]) as f64;
            if raw[j] >= headroom - 1e-12 {
                any_over = true;
            }
        }
        if any_over {
            let mut added_sum = 0usize;
            for (j, &ti) in idx.iter().enumerate() {
                let headroom = (cap - out[ti]) as f64;
                if raw[j] >= headroom - 1e-12 {
                    added_sum += cap - out[ti];
                    out[ti] = cap;
                    active[ti] = false;
                }
            }
            rem -= added_sum;
            continue;
        }
        let mut fl_sum = 0usize;
        let mut fracs: Vec<(f64, usize)> = Vec::with_capacity(idx.len());
        for (j, &ti) in idx.iter().enumerate() {
            let fl = raw[j].floor() as usize;
            out[ti] += fl;
            fl_sum += fl;
            fracs.push((raw[j] - (fl as f64), ti));
        }
        let mut left = rem - fl_sum;
        if left > 0 {
            fracs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for &(_, ti) in &fracs {
                if left == 0 {
                    break;
                }
                if out[ti] < cap {
                    out[ti] += 1;
                    left -= 1;
                }
            }
        }
        rem = 0;
    }
    out
}

/// Deterministic additive + bounded-rate group extra-frame allocator matching Python `round()` (ties-to-even).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub(crate) fn allocate_group_bounded_durations(
    exp_dur: &[f32],
    is_stress: &[bool],
    is_sep: &[bool],
    e_lex_raw: f64,
    e_sep_raw: f64,
) -> Vec<usize> {
    let p_len = exp_dur.len();
    let mut out = vec![1usize; p_len];
    let cap = MAX_DURATION - 1;

    let lex_idx: Vec<usize> = (0..p_len)
        .filter(|&i| !is_stress[i] && !is_sep[i])
        .collect();
    let sep_idx: Vec<usize> = (0..p_len).filter(|&i| !is_stress[i] && is_sep[i]).collect();

    if !lex_idx.is_empty() {
        let max_e = (cap * lex_idx.len()) as f64;
        let e_lex = e_lex_raw.round_ties_even().clamp(0.0, max_e) as usize;
        if e_lex > 0 {
            let w: Vec<f64> = lex_idx
                .iter()
                .map(|&i| (f64::from(exp_dur[i]) - 1.0).max(1e-4))
                .collect();
            let extras = allocate_group_extras(&w, e_lex, cap);
            for (&ti, ex) in lex_idx.iter().zip(extras) {
                out[ti] += ex;
            }
        }
    }
    if !sep_idx.is_empty() {
        let max_e = (cap * sep_idx.len()) as f64;
        let e_sep = e_sep_raw.round_ties_even().clamp(0.0, max_e) as usize;
        if e_sep > 0 {
            let w: Vec<f64> = sep_idx
                .iter()
                .map(|&i| (f64::from(exp_dur[i]) - 1.0).max(1e-4))
                .collect();
            let extras = allocate_group_extras(&w, e_sep, cap);
            for (&ti, ex) in sep_idx.iter().zip(extras) {
                out[ti] += ex;
            }
        }
    }
    out
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub(crate) fn build_frame_expansion_indices(durations: &[usize], num_frames: usize) -> (Vec<usize>, Vec<f32>) {
    let mut phone_idx = Vec::with_capacity(num_frames);
    let mut timing = vec![0.0_f32; num_frames * 5];
    let inv_log64 = 1.0_f64 / libm::log(MAX_DURATION as f64);
    let mut cursor = 0usize;
    for (p, &d) in durations.iter().enumerate() {
        let d_f = d as f32;
        let log_d = (libm::log(d as f64) * inv_log64) as f32;
        for j in 0..d {
            phone_idx.push(p);
            let u = (j as f32 + 0.5) / d_f;
            let row = &mut timing[(cursor + j) * 5..(cursor + j + 1) * 5];
            row[0] = u;
            row[1] = log_d;
            row[2] = if j == 0 { 1.0 } else { 0.0 };
            row[3] = if j + 1 == d { 1.0 } else { 0.0 };
            row[4] = 4.0 * u * (1.0 - u);
        }
        cursor += d;
    }
    (phone_idx, timing)
}

/// Scales predicted fluent and pause-separator extra-frame budgets for native speech rate (`0.5..=1.5`).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub(crate) fn compute_scaled_budgets(
    p_len: usize,
    n_lex: usize,
    n_sep: usize,
    e_lex_pred: f64,
    e_sep_pred: f64,
    speed: f32,
) -> (f64, f64, usize) {
    if !speed.is_finite() || (speed - 1.0).abs() <= 1e-4 {
        return (e_lex_pred, e_sep_pred, 0);
    }
    let cap = (MAX_DURATION - 1) as f64;
    let native_speed = f64::from(speed.clamp(NATIVE_SPEED_MIN, NATIVE_SPEED_MAX));
    let max_lex = cap * (n_lex as f64);
    let max_sep = cap * (n_sep as f64);
    let base_e_lex_int = e_lex_pred.round_ties_even().clamp(0.0, max_lex) as usize;
    let base_e_sep_int = e_sep_pred.round_ties_even().clamp(0.0, max_sep) as usize;
    let base_total_int = p_len + base_e_lex_int + base_e_sep_int;
    let n_stress = p_len.saturating_sub(n_lex + n_sep);
    let base_lex_tot = (n_lex as f64) + e_lex_pred;
    let base_sep_tot = (n_sep as f64) + e_sep_pred;
    let base_var = base_lex_tot + base_sep_tot;
    let target_total = (base_total_int as f64) / native_speed;
    let target_var = (target_total - (n_stress as f64)).max((n_lex + n_sep) as f64);
    let scale = if base_var > 0.0 {
        target_var / base_var
    } else {
        1.0
    };
    let (scaled_e_lex, scaled_e_sep) = if native_speed > 1.0 && n_sep > 0 && base_sep_tot > 0.0 {
        let sep_scale = scale * libm::sqrt(scale);
        let min_sep_tot = (target_var - ((n_lex as f64) + max_lex)).max(n_sep as f64);
        let max_sep_tot = (target_var - (n_lex as f64)).min((n_sep as f64) + max_sep);
        let target_sep_tot =
            (base_sep_tot * sep_scale).clamp(min_sep_tot, max_sep_tot.max(min_sep_tot));
        let e_sep = (target_sep_tot - (n_sep as f64)).clamp(0.0, max_sep);
        let rem_lex_tot = (target_var - (n_sep as f64 + e_sep)).max(n_lex as f64);
        let e_lex = (rem_lex_tot - (n_lex as f64)).clamp(0.0, max_lex);
        (e_lex, e_sep)
    } else {
        let e_lex = (base_lex_tot * scale - (n_lex as f64)).clamp(0.0, max_lex);
        let e_sep = (base_sep_tot * scale - (n_sep as f64)).clamp(0.0, max_sep);
        (e_lex, e_sep)
    };
    (scaled_e_lex, scaled_e_sep, base_total_int)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn native_speed_budget_scaling_is_monotonic_bounded_and_exact_at_1x() {
        let p_len = 28;
        let is_stress: Vec<bool> = (0..p_len).map(|i| i < 4).collect();
        let is_sep: Vec<bool> = (0..p_len).map(|i| i >= 24).collect();
        let exp_dur: Vec<f32> = (0..p_len).map(|i| if i < 4 { 1.0 } else { 4.0 }).collect();

        let one_x = compute_scaled_budgets(p_len, 20, 4, 60.0, 12.0, 1.0);
        assert_eq!(one_x, (60.0, 12.0, 0));
        let nan_x = compute_scaled_budgets(p_len, 20, 4, 60.0, 12.0, f32::NAN);
        assert_eq!(nan_x, (60.0, 12.0, 0));

        let (sep_only_lex, sep_only_sep, sep_only_base) =
            compute_scaled_budgets(4, 0, 4, 0.0, 36.0, 2.0);
        assert_eq!(sep_only_base, 40);
        assert!(sep_only_lex.abs() < 1e-12);
        assert!((sep_only_sep - (40.0 / 1.5 - 4.0)).abs() < 1e-6);

        let mut prev_frames = usize::MAX;
        for (speed, expected_ratio) in [
            (0.5_f32, 0.5_f32),
            (0.75, 0.75),
            (1.0, 1.0),
            (1.5, 1.5),
            (1.55, 1.5),
            (2.0, 1.5),
            (6.0, 1.5),
        ] {
            let (el, es, base) = compute_scaled_budgets(p_len, 20, 4, 60.0, 12.0, speed);
            let durs = allocate_group_bounded_durations(&exp_dur, &is_stress, &is_sep, el, es);
            let total: usize = durs.iter().sum();
            let base_f = if base == 0 { total } else { base };
            let eff = (base_f as f32) / (total as f32);
            assert!((eff - expected_ratio).abs() < 0.03);
            assert!(total <= prev_frames);
            prev_frames = total;
            for (i, &d) in durs.iter().enumerate() {
                assert!((1..=MAX_DURATION).contains(&d));
                if is_stress[i] {
                    assert_eq!(d, 1);
                }
            }
        }
    }

    #[test]
    fn request_prosody_is_bit_exact_on_phrase_zero_and_stationary_over_200_steps() {
        const SEEDS: u64 = 256;
        let step = ContinuityStep {
            base_alpha: [0.55, 0.75],
            rate_lex_beta: 0.30,
        };
        let first_noise = PlanNoise::from_seed(42);
        let mut carry = RequestProsody::new();
        let (e0, lr0) = carry.step(first_noise.base_eps, 0.12, step);
        assert_eq!(e0, first_noise.base_eps);
        assert_eq!(lr0.to_bits(), 0.12_f32.to_bits());

        let mut early_sq = [0.0_f64; 2];
        let mut late_sq = [0.0_f64; 2];
        let mut late_sum = [0.0_f64; 2];
        let bound = libm::logf(1.25);
        for seed in 0_u64..SEEDS {
            let mut st = RequestProsody::new();
            for k in 0_u64..200 {
                let n = PlanNoise::from_seed(seed * 10_000 + k * 97 + 1);
                let raw_lr = if k % 2 == 0 { bound } else { -bound };
                let (e, lr) = st.step(n.base_eps, raw_lr, step);
                assert!(lr.abs() <= bound + 1e-6);
                for d in 0..2 {
                    assert!(e[d].is_finite());
                    if k < 20 {
                        early_sq[d] += f64::from(e[d]) * f64::from(e[d]);
                    } else if k >= 180 {
                        late_sq[d] += f64::from(e[d]) * f64::from(e[d]);
                        late_sum[d] += f64::from(e[d]);
                    }
                }
            }
        }
        let n_win = f64::from(256 * 20);
        for d in 0..2 {
            let var_early = early_sq[d] / n_win;
            let var_late = late_sq[d] / n_win;
            let mean_late = late_sum[d] / n_win;
            assert!((var_early - 1.0).abs() < 0.12 && (var_late - 1.0).abs() < 0.12);
            assert!(mean_late.abs() < 0.12);
        }

        let mut nan_state = RequestProsody::new();
        let (e_init, lr_init) = nan_state.step([1.0, -0.5], 0.1, step);
        assert!(e_init.iter().all(|v| v.is_finite()) && lr_init.is_finite());
        let bad_step = ContinuityStep {
            base_alpha: [f32::NAN, f32::INFINITY],
            rate_lex_beta: f32::NAN,
        };
        let (e_bad, lr_bad) = nan_state.step([0.3, f32::NAN], f32::NAN, bad_step);
        assert!(e_bad.iter().all(|v| v.is_finite()) && lr_bad.is_finite());
        let (e_next, lr_next) = nan_state.step([0.2, 0.2], 0.05, step);
        assert!(e_next.iter().all(|v| v.is_finite()) && lr_next.is_finite());
    }

    #[test]
    fn shared_knot_renderer_invariants() {
        // Constant knot contour renders identically with zero boundary artifacts.
        let phones = [50_u16, 156, 25, 16, 61, 4];
        let durs = [4usize, 1, 8, 3, 5, 6];
        let (ac_idx, span_d, starts, ends) = build_acoustic_knot_spans(&phones, &durs);
        assert_eq!(ac_idx, vec![0, 2, 3, 4, 5]);
        assert_eq!(span_d, vec![4, 9, 3, 5, 6]); // stress frame absorbed into following vowel!
        let k_const = vec![22.5_f32; 2 * ac_idx.len() + 1];
        let y = render_shared_knots(&k_const, &starts, &ends, durs.iter().sum());
        assert_eq!(y.len(), 27);
        assert!(y.iter().all(|&v| (v - 22.5).abs() < 1e-5));
    }

    #[test]
    fn request_prosody_clamps_extreme_finite_inputs_without_overflow() {
        // RequestProsody::step must never overflow on finite inputs near f32::MAX.
        let step = ContinuityStep {
            base_alpha: [0.75, 0.75],
            rate_lex_beta: 0.50,
        };
        let mut st = RequestProsody::new();
        let (e1, lr1) = st.step([f32::MAX, -f32::MAX], f32::MAX, step);
        let (e2, lr2) = st.step([f32::MAX, -f32::MAX], f32::MAX, step);
        assert!(e1.iter().all(|v| v.is_finite() && v.abs() <= MAX_LATENT_ABS));
        assert!(e2.iter().all(|v| v.is_finite() && v.abs() <= MAX_LATENT_ABS));
        assert!(lr1.is_finite() && lr2.is_finite());
    }
}
