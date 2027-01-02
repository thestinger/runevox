//! Rate-aware streaming text-to-speech orchestration for multi-speaker `RuneVox` v8 (`44.1 kHz`).

#[cfg(feature = "frontend")]
use std::collections::VecDeque;
#[cfg(feature = "frontend")]
use std::error::Error;
#[cfg(feature = "frontend")]
use std::ops::Range;
#[cfg(feature = "frontend")]
use std::sync::Arc;
#[cfg(feature = "frontend")]
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(feature = "frontend")]
use runevox_runtime::{
    EnglishFrontend, G2pCache, MAX_CONTINUATION_PHRASE_UTF16, MAX_FIRST_PHRASE_UTF16,
    MarkdownLinkMap, PhoneTokenizer, PhraseBoundary, PhraseSpan, SlashDateOrder, SonicProcessor,
    WordByteAnchor, sentence_spans, strip_markdown_links_mapped, take_next_phrase_piece,
};

#[cfg(feature = "frontend")]
use crate::planner::{
    ContinuityStep, MAX_PHONES, PhrasePlan, PlanNoise, PlanOptions, RequestProsody,
    STRESS_PRIMARY_ID, STRESS_SECONDARY_ID, is_sonorant,
};
#[cfg(feature = "frontend")]
use crate::schema::VOCAB_SIZE;
#[cfg(feature = "frontend")]
use crate::session::{ChunkSchedule, VoiceError};
use crate::v8::schema::{HOP_SAMPLES_44K, SAMPLE_RATE_44K, SUB_HOP_SAMPLES_44K};
#[cfg(feature = "frontend")]
use crate::v8::{BaseModelV8, PreparedVoiceV8, VoiceSessionV8};

#[cfg(feature = "frontend")]
const PAUSE_SILENCE_CHUNK: [f32; 4096] = [0.0_f32; 4096];
/// Root-mean-square amplitude threshold (`-44.4 dBFS`) below which a sub-hop (`5.8 ms`) block
/// counts as trailing silence when crediting natural phrase tails before pause insertion.
#[cfg(any(feature = "frontend", test))]
const QUIET_RMS_SQ_THRESH: f64 = 0.006 * 0.006;

/// Sample-domain timing descriptor for one streaming synthesis backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamTiming {
    /// Output PCM sample rate in Hz (`44_100` for `RuneVox` v8).
    pub sample_rate_hz: usize,
    /// Output PCM samples per acoustic frame (`512` for `RuneVox` v8).
    pub hop_samples: usize,
    /// Output PCM samples per waveform sub-hop (`256` for `RuneVox` v8).
    pub sub_hop_samples: usize,
}

impl StreamTiming {
    /// Native `44,100 Hz` descriptor for multi-speaker `RuneVox` v8.
    pub const V8: Self = Self {
        sample_rate_hz: SAMPLE_RATE_44K,
        hop_samples: HOP_SAMPLES_44K,
        sub_hop_samples: SUB_HOP_SAMPLES_44K,
    };

    /// Final 3-subframe 75%-overlap OLA flush tail (`768` samples at `44.1 kHz`).
    #[must_use]
    pub const fn ola_flush_samples(self) -> usize {
        3 * self.sub_hop_samples
    }

    /// Quiet-tail energy evaluation block (`5.8 ms`: `256` samples at `44.1 kHz`).
    #[must_use]
    pub const fn quiet_block_samples(self) -> usize {
        self.sub_hop_samples
    }

    /// Maximum half-cosine pause taper length (`2.9 ms`: `128` samples at `44.1 kHz`).
    #[must_use]
    pub const fn taper_max_samples(self) -> usize {
        self.sub_hop_samples / 2
    }

    /// Pause silence chunk size (`~92.9 ms`: `4096` samples at `44.1 kHz`).
    #[must_use]
    pub const fn pause_chunk_samples(self) -> usize {
        self.hop_samples * 8
    }

    /// Worst-case PCM float samples emitted by one chunk of `max_frames` plus EOS OLA flush.
    #[must_use]
    pub const fn max_chunk_samples(self, max_frames: usize) -> usize {
        max_frames
            .saturating_mul(self.hop_samples)
            .saturating_add(self.ola_flush_samples())
    }
}

/// Word/token playback progress marker emitted alongside the PCM chunk covering `frame`.
#[cfg(feature = "frontend")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WordMarker {
    /// 0-based mono PCM frame index relative to the start of the utterance.
    pub frame: u64,
    /// Inclusive UTF-8 byte offset in the original `text` passed to `synthesize_with_markers`.
    pub byte_start: usize,
    /// Exclusive UTF-8 byte offset in the original `text` passed to `synthesize_with_markers`.
    pub byte_end: usize,
}

/// Internal streaming backend contract implemented by [`VoiceSessionV8`].
#[cfg(feature = "frontend")]
pub(crate) trait StreamingSession {
    fn timing(&self) -> StreamTiming;

    fn begin_with_continuity(
        &mut self,
        phones: &[u16],
        opts: PlanOptions,
        noise: PlanNoise,
        continuity: Option<(&mut RequestProsody, ContinuityStep)>,
    ) -> Result<&PhrasePlan, VoiceError>;

    fn next_chunk(
        &mut self,
        schedule: &ChunkSchedule,
        pcm_out: &mut Vec<f32>,
    ) -> Result<bool, VoiceError>;

    fn clear_plan(&mut self);

    fn is_flushed(&self) -> bool;
}

#[cfg(feature = "frontend")]
impl StreamingSession for VoiceSessionV8 {
    fn timing(&self) -> StreamTiming {
        StreamTiming::V8
    }

    fn begin_with_continuity(
        &mut self,
        phones: &[u16],
        opts: PlanOptions,
        noise: PlanNoise,
        continuity: Option<(&mut RequestProsody, ContinuityStep)>,
    ) -> Result<&PhrasePlan, VoiceError> {
        Self::begin_with_continuity(self, phones, opts, noise, continuity)
    }

    fn next_chunk(
        &mut self,
        schedule: &ChunkSchedule,
        pcm_out: &mut Vec<f32>,
    ) -> Result<bool, VoiceError> {
        Self::next_chunk(self, schedule, pcm_out)
    }

    fn clear_plan(&mut self) {
        Self::clear_plan(self);
    }

    fn is_flushed(&self) -> bool {
        Self::is_flushed(self)
    }
}

// Tolerate native frame rounding, but honor even small requested speedups
// above the cap. A short plan can already be faster than the requested rate.
#[cfg(feature = "frontend")]
fn residual_sonic_speed(requested: f32, effective: f32) -> Option<f32> {
    let residual = (requested / effective.max(1e-3)).clamp(0.05, 12.0);
    let above_cap = requested > crate::planner::NATIVE_SPEED_MAX && residual > 1.0;
    (above_cap || (residual - 1.0).abs() >= 0.04).then_some(residual)
}

/// Complete English text-to-speech synthesizer generic over a streaming voice session backend
/// ([`VoiceSessionV8`] for `44.1 kHz` `RuneVox` v8).
#[cfg(feature = "frontend")]
#[allow(private_bounds)]
pub struct TextSynthesizer<S: StreamingSession> {
    pub(crate) frontend: EnglishFrontend,
    pub(crate) tokenizer: PhoneTokenizer,
    session: S,
    schedule: ChunkSchedule,
    sonic_schedule: Option<ChunkSchedule>,
    sonic: SonicProcessor,
    pcm_buf: Vec<f32>,
    timing: StreamTiming,
}

/// Complete `44,100 Hz` multi-speaker English TTS synthesizer for `RuneVox` v8 (`base.runevox` + `.rvvoice`).
#[cfg(feature = "frontend")]
pub type VoiceSynthesizerV8 = TextSynthesizer<VoiceSessionV8>;

#[cfg(feature = "frontend")]
#[allow(private_bounds)]
impl<S: StreamingSession> TextSynthesizer<S> {
    fn from_session(
        frontend: EnglishFrontend,
        session: S,
        schedule: ChunkSchedule,
    ) -> Result<Self, VoiceError> {
        let timing = session.timing();
        let sonic = SonicProcessor::with_sample_rate(timing.sample_rate_hz)
            .map_err(|e| VoiceError::new(e.to_string()))?;
        // At 44.1 kHz the first three frames leave only 768 samples after OLA,
        // short of Sonic's 1,356-sample window. Five frames yield 1,792.
        // Keep custom schedules intact and allocate the alternate ramp just once.
        let sonic_schedule =
            (schedule == ChunkSchedule::default_balanced()).then(|| ChunkSchedule {
                ramp: vec![5, 11, 8],
                steady: schedule.steady,
            });
        let cap = timing.max_chunk_samples(schedule.max_chunk()) + timing.sub_hop_samples;
        Ok(Self {
            frontend,
            tokenizer: PhoneTokenizer::new(),
            session,
            schedule,
            sonic_schedule,
            sonic,
            pcm_buf: Vec::with_capacity(cap),
            timing,
        })
    }

    /// Returns the native output PCM sample rate in Hz (`44_100` for `RuneVox` v8).
    #[must_use]
    pub const fn sample_rate_hz(&self) -> usize {
        self.timing.sample_rate_hz
    }

    /// Returns the immutable sample-domain timing descriptor for this synthesizer.
    #[must_use]
    pub const fn timing(&self) -> StreamTiming {
        self.timing
    }

    /// Sets the frontend's preference for ambiguous slash dates (month first by default).
    pub const fn set_slash_date_order(&mut self, order: SlashDateOrder) {
        self.frontend.set_slash_date_order(order);
    }

    /// Phonemizes one phrase into native 179-symbol phone IDs using a request-local `G2pCache`.
    ///
    /// # Errors
    ///
    /// Returns frontend phonemization errors or out-of-range ID errors.
    pub fn text_to_phone_ids(&mut self, phrase: &str) -> Result<Vec<u16>, VoiceError> {
        let mut g2p_cache = G2pCache::new();
        Self::encode_phrase_ids(&mut self.frontend, self.tokenizer, phrase, &mut g2p_cache)
            .map(|(ids, _)| ids)
    }

    /// Streams mono native-rate FP32 PCM chunks for `text`, respecting `speed`, `pitch`, and `cancelled`.
    ///
    /// Speech rates inside `0.5..=1.5` and pitches inside `0.70..=1.50` are applied natively
    /// (two-contour formant-preserving pitch separation: unity pitch into trunk, scaled pitch into
    /// harmonic oscillator). `SonicProcessor` handles residual speed/pitch and large duration errors.
    ///
    /// # Errors
    ///
    /// Returns frontend, synthesis, Sonic, or callback errors.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize(
        &mut self,
        text: &str,
        speed: f32,
        pitch: f32,
        plan_seed: u64,
        opts: PlanOptions,
        cancelled: &AtomicBool,
        mut emit: impl FnMut(&[f32]) -> Result<bool, Box<dyn Error>>,
    ) -> Result<usize, VoiceError> {
        self.synthesize_internal(
            text,
            speed,
            pitch,
            plan_seed,
            opts,
            cancelled,
            false,
            |audio, _| emit(audio),
        )
    }

    /// Streams mono native-rate FP32 PCM chunks for `text` alongside monotone [`WordMarker`]
    /// batches whose `frame` positions fall within each emitted chunk (producing bit-identical
    /// PCM to [`Self::synthesize`]).
    ///
    /// # Errors
    ///
    /// Returns frontend, synthesis, Sonic, or callback errors.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_with_markers(
        &mut self,
        text: &str,
        speed: f32,
        pitch: f32,
        plan_seed: u64,
        opts: PlanOptions,
        cancelled: &AtomicBool,
        emit: impl FnMut(&[f32], &[WordMarker]) -> Result<bool, Box<dyn Error>>,
    ) -> Result<usize, VoiceError> {
        self.synthesize_internal(text, speed, pitch, plan_seed, opts, cancelled, true, emit)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn synthesize_internal(
        &mut self,
        text: &str,
        speed: f32,
        pitch: f32,
        plan_seed: u64,
        opts: PlanOptions,
        cancelled: &AtomicBool,
        track_markers: bool,
        mut emit: impl FnMut(&[f32], &[WordMarker]) -> Result<bool, Box<dyn Error>>,
    ) -> Result<usize, VoiceError> {
        if !speed.is_finite() || !pitch.is_finite() || speed <= 0.0 || pitch <= 0.0 {
            return Err(VoiceError::new(
                "speed and pitch must be finite and positive",
            ));
        }
        let req_speed = speed.clamp(0.1, 6.0);
        let req_pitch = pitch.clamp(0.25, 4.0);
        let mut phrase_opts = opts;
        phrase_opts.speed = req_speed.clamp(
            crate::planner::NATIVE_SPEED_MIN,
            crate::planner::NATIVE_SPEED_MAX,
        );
        phrase_opts.pitch = req_pitch.clamp(
            crate::planner::NATIVE_PITCH_MIN,
            crate::planner::NATIVE_PITCH_MAX,
        );
        let residual_pitch = (req_pitch / phrase_opts.pitch).clamp(0.25, 4.0);

        let timing = self.timing;
        let mut g2p_cache = G2pCache::new();
        let mut prosody = RequestProsody::new();
        let mut quiet_tail = QuietTailTracker::with_block_samples(timing.quiet_block_samples());
        let mut pauses = Vec::new();
        let mut pending_boundary: Option<PhraseBoundary> = None;
        let mut emitted_any_phrase = false;
        let mut samples = 0usize;
        let mut last_marker_frame = 0_u64;
        let mut last_marker_span: Option<(usize, usize)> = None;
        let mut chunk_markers: Vec<WordMarker> = Vec::new();

        // Drop any cached PhrasePlan on normal return, error, callback stop, cancellation, or
        // panic so request-specific plans never outlive `synthesize` (output isolation is exact).
        let Self {
            frontend,
            session,
            schedule,
            sonic_schedule,
            sonic,
            pcm_buf,
            ..
        } = self;
        let session = SessionPlanGuard(session);
        let mut span_idx = 0_u64;

        let (stripped_text, link_map) = strip_markdown_links_mapped(text);
        let stripped_base_ptr = stripped_text.as_ptr() as usize;
        let sentences = sentence_spans(&stripped_text);
        let single_sentence = sentences.len() == 1;
        for sentence in sentences {
            if cancelled.load(Ordering::Relaxed) {
                return Ok(samples);
            }
            let mut rem = sentence.text;
            while !rem.is_empty() {
                if cancelled.load(Ordering::Relaxed) {
                    return Ok(samples);
                }
                let limit_utf16 = if emitted_any_phrase {
                    MAX_CONTINUATION_PHRASE_UTF16
                } else {
                    MAX_FIRST_PHRASE_UTF16
                };
                let mut accepted_anchors: Vec<PhoneAnchor> = Vec::new();
                let Some((span, next_rem, mut ids)) = next_checked_phrase_piece(
                    rem,
                    limit_utf16,
                    sentence.boundary_after,
                    &mut |phrase| {
                        // Source anchors also determine plan boundaries. Both streaming APIs
                        // must make the same cuts, even when the caller discards markers.
                        let phrase_stripped_offset = phrase.as_ptr() as usize - stripped_base_ptr;
                        debug_assert!(phrase_stripped_offset + phrase.len() <= stripped_text.len());
                        let (ids, anchors, hit) = Self::encode_phrase_ids_aligned(
                            frontend,
                            phrase,
                            &mut g2p_cache,
                            phrase_stripped_offset,
                            &link_map,
                            single_sentence && phrase.len() == sentence.text.len(),
                        )?;
                        accepted_anchors = anchors;
                        Ok::<_, VoiceError>((ids, hit))
                    },
                )?
                else {
                    break;
                };
                rem = next_rem;
                if ids.is_empty() {
                    if emitted_any_phrase {
                        pending_boundary =
                            Some(pending_boundary.map_or(span.boundary_after, |prev| {
                                prev.stronger(span.boundary_after)
                            }));
                    }
                    continue;
                }
                let mut chunk_ranges = split_phone_chunk_ranges(
                    &ids,
                    &accepted_anchors,
                    span.text,
                    !emitted_any_phrase,
                );
                let implied_period = span.boundary_after == PhraseBoundary::End
                    && append_implied_period(&mut ids, &mut chunk_ranges);
                let last_sub = chunk_ranges.len().saturating_sub(1);
                let current_span_idx = span_idx;
                span_idx = span_idx.wrapping_add(1);
                for (sub_idx, range) in chunk_ranges.into_iter().enumerate() {
                    let chunk_ids = &ids[range.clone()];
                    if cancelled.load(Ordering::Relaxed) {
                        return Ok(samples);
                    }
                    let prev_boundary = pending_boundary.take();
                    if emitted_any_phrase && let Some(bnd) = prev_boundary {
                        let target = target_pause_samples_for(bnd, req_speed, timing);
                        let deficit = target.saturating_sub(quiet_tail.trailing_quiet_samples());
                        if deficit > 0
                            && !emit_pause_silence_for(
                                deficit,
                                quiet_tail.last_sample(),
                                timing,
                                cancelled,
                                &mut samples,
                                &mut |pause_audio| emit(pause_audio, &[]),
                            )?
                        {
                            return Ok(samples);
                        }
                    }
                    if cancelled.load(Ordering::Relaxed) {
                        return Ok(samples);
                    }
                    quiet_tail.reset();

                    let phrase_mix = current_span_idx
                        .wrapping_mul(0x9e37)
                        .wrapping_add((sub_idx as u64).wrapping_mul(0x517c));
                    let noise = PlanNoise::from_seed(plan_seed.wrapping_add(phrase_mix));
                    let step = continuity_step_for(
                        prev_boundary.unwrap_or(PhraseBoundary::End),
                        chunk_ids,
                    );
                    let mut native_samples = 0;
                    let (effective_speed, mut pending_markers, mut tail) = {
                        let plan = session.0.begin_with_continuity(
                            chunk_ids,
                            phrase_opts,
                            noise,
                            Some((&mut prosody, step)),
                        )?;
                        PauseFade::collect(
                            chunk_ids,
                            &plan.durations,
                            &plan.v_hard,
                            timing,
                            &mut pauses,
                        );
                        let pending = if track_markers {
                            build_pending_markers(
                                &accepted_anchors,
                                range.clone(),
                                &plan.durations,
                                timing.hop_samples,
                                &mut last_marker_span,
                            )
                        } else {
                            VecDeque::new()
                        };
                        let (eff, tail) = if implied_period && sub_idx == last_sub {
                            // The planner shortens pauses more than speech at high rates.
                            // A discarded pause must not count towards the native speedup.
                            let spoken = plan.num_frames - plan.durations[plan.num_phones - 1];
                            let base_spoken =
                                plan.base_num_frames - plan.base_final_separator_frames;
                            #[allow(clippy::cast_precision_loss)]
                            let eff = base_spoken as f32 / spoken as f32;
                            (eff, Some(PeriodTail::new(spoken * timing.hop_samples)))
                        } else {
                            (plan.effective_speed, None)
                        };
                        (eff, pending, tail)
                    };
                    if cancelled.load(Ordering::Relaxed) {
                        return Ok(samples);
                    }

                    let sonic_speed = residual_sonic_speed(req_speed, effective_speed);
                    let need_pitch = (residual_pitch - 1.0).abs() >= 0.001;
                    let controls = if sonic_speed.is_some() || need_pitch {
                        let sonic_pitch = if need_pitch { residual_pitch } else { 1.0 };
                        sonic
                            .configure(sonic_speed.unwrap_or(1.0), sonic_pitch)
                            .map_err(|e| VoiceError::new(e.to_string()))?
                    } else {
                        false
                    };

                    let subchunk_start_sample = samples as u64;
                    let sonic_marker_table: Vec<PendingMarker> = if controls && track_markers {
                        let table: Vec<PendingMarker> = pending_markers.drain(..).collect();
                        for (idx, m) in table.iter().enumerate() {
                            if let Ok(tag) = u32::try_from(idx) {
                                sonic.queue_marker(m.native_sample, tag);
                            }
                        }
                        table
                    } else {
                        Vec::new()
                    };
                    let mut sonic_ready: Vec<(u64, u32)> = Vec::new();

                    let active_schedule: &ChunkSchedule = if controls {
                        sonic_schedule.as_ref().unwrap_or(schedule)
                    } else {
                        schedule
                    };
                    while !cancelled.load(Ordering::Relaxed)
                        && session.0.next_chunk(active_schedule, pcm_buf)?
                    {
                        if cancelled.load(Ordering::Relaxed) {
                            return Ok(samples);
                        }
                        PauseFade::apply(&pauses, timing, native_samples, pcm_buf);
                        native_samples += pcm_buf.len();
                        // Trim at the native sample boundary. Sonic then maps all real
                        // word markers through exactly the samples it receives.
                        if let Some(tail) = &mut tail {
                            tail.process(pcm_buf, session.0.is_flushed());
                            if pcm_buf.is_empty() {
                                continue;
                            }
                        }
                        let output = if controls {
                            sonic.queue_input(pcm_buf);
                            if track_markers {
                                sonic.drain_ready_markers(&mut sonic_ready);
                            }
                            sonic.take_output()
                        } else {
                            &pcm_buf[..]
                        };
                        if !output.is_empty() {
                            chunk_markers.clear();
                            let chunk_start = samples as u64;
                            let chunk_end = chunk_start + output.len() as u64;
                            if track_markers {
                                if controls {
                                    drain_sonic_ready_markers(
                                        &sonic_marker_table,
                                        &mut sonic_ready,
                                        subchunk_start_sample,
                                        chunk_start,
                                        chunk_end,
                                        &mut last_marker_frame,
                                        &mut chunk_markers,
                                    );
                                } else if !pending_markers.is_empty() {
                                    drain_native_markers(
                                        &mut pending_markers,
                                        subchunk_start_sample,
                                        chunk_start,
                                        chunk_end,
                                        session.0.is_flushed(),
                                        &mut last_marker_frame,
                                        &mut chunk_markers,
                                    );
                                }
                            }
                            quiet_tail.push(output);
                            let keep_going = emit(output, &chunk_markers)
                                .map_err(|e| VoiceError::new(e.to_string()))?;
                            samples += output.len();
                            if !keep_going {
                                return Ok(samples);
                            }
                        }
                    }
                    if controls && !cancelled.load(Ordering::Relaxed) {
                        sonic.queue_end_of_stream();
                        if track_markers {
                            sonic.drain_ready_markers(&mut sonic_ready);
                        }
                        let output = sonic.take_output();
                        if !output.is_empty() {
                            chunk_markers.clear();
                            if track_markers {
                                let chunk_start = samples as u64;
                                let chunk_end = chunk_start + output.len() as u64;
                                drain_sonic_ready_markers(
                                    &sonic_marker_table,
                                    &mut sonic_ready,
                                    subchunk_start_sample,
                                    chunk_start,
                                    chunk_end,
                                    &mut last_marker_frame,
                                    &mut chunk_markers,
                                );
                            }
                            quiet_tail.push(output);
                            let keep_going = emit(output, &chunk_markers)
                                .map_err(|e| VoiceError::new(e.to_string()))?;
                            samples += output.len();
                            if !keep_going {
                                return Ok(samples);
                            }
                        } else if track_markers && samples > 0 && !sonic_ready.is_empty() {
                            chunk_markers.clear();
                            let frame = (samples as u64 - 1).max(last_marker_frame);
                            last_marker_frame = frame;
                            for (_, tag) in sonic_ready.drain(..) {
                                if let Some(m) = sonic_marker_table.get(tag as usize) {
                                    chunk_markers.push(WordMarker {
                                        frame,
                                        byte_start: m.byte_start,
                                        byte_end: m.byte_end,
                                    });
                                }
                            }
                            let keep_going = emit(&[], &chunk_markers)
                                .map_err(|e| VoiceError::new(e.to_string()))?;
                            if !keep_going {
                                return Ok(samples);
                            }
                        }
                    }
                    emitted_any_phrase = true;
                    pending_boundary = Some(if sub_idx < last_sub {
                        PhraseBoundary::Forced
                    } else {
                        span.boundary_after
                    });
                }
            }
        }
        Ok(samples)
    }

    pub(crate) fn encode_phrase_ids(
        frontend: &mut EnglishFrontend,
        tokenizer: PhoneTokenizer,
        phrase: &str,
        g2p_cache: &mut G2pCache,
    ) -> Result<(Vec<u16>, bool), VoiceError> {
        let outcome = frontend
            .phonemize_checked_with_cache(phrase, g2p_cache)
            .map_err(|e| VoiceError::new(e.to_string()))?;
        let raw_ids = tokenizer.encode(&outcome.phonemes);
        let mut ids = Vec::with_capacity(raw_ids.len());
        let max_id = i64::try_from(VOCAB_SIZE).unwrap_or(i64::MAX);
        for id in raw_ids {
            if id > 0 && id < max_id {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                ids.push(id as u16);
            }
        }
        Ok((ids, outcome.hit_limit))
    }

    #[allow(clippy::type_complexity)]
    fn encode_phrase_ids_aligned(
        frontend: &mut EnglishFrontend,
        phrase: &str,
        g2p_cache: &mut G2pCache,
        phrase_stripped_offset: usize,
        link_map: &MarkdownLinkMap,
        whole_utterance: bool,
    ) -> Result<(Vec<u16>, Vec<PhoneAnchor>, bool), VoiceError> {
        let outcome = frontend
            .phonemize_aligned_piece(
                phrase,
                g2p_cache,
                Some((link_map, phrase_stripped_offset)),
                whole_utterance,
            )
            .map_err(|e| VoiceError::new(e.to_string()))?;
        let (ids, phone_anchors) =
            encode_phonemes_with_anchors(&outcome.phonemes, &outcome.anchors);
        Ok((ids, phone_anchors, outcome.hit_limit))
    }
}

#[cfg(feature = "frontend")]
impl VoiceSynthesizerV8 {
    /// Loads lexicon, G2P, frozen `44.1 kHz` `base.runevox`, and initial `.rvvoice` pack from memory.
    ///
    /// # Errors
    ///
    /// Rejects malformed frontend assets, base archives, or incompatible voice packs.
    pub fn from_bytes(
        lexicon: &[u8],
        g2p: &[u8],
        base_bytes: &[u8],
        initial_voice_bytes: &[u8],
        schedule: ChunkSchedule,
    ) -> Result<Self, VoiceError> {
        let frontend = EnglishFrontend::from_lexicon_bytes(lexicon, g2p)
            .map_err(|e| VoiceError::new(e.to_string()))?;
        let base = BaseModelV8::from_bytes(base_bytes)?;
        let initial_voice = base.prepare_voice_bytes(initial_voice_bytes)?;
        Self::from_parts(frontend, &base, initial_voice, schedule)
    }

    /// Loads lexicon, G2P, `base.runevox`, and initial `.rvvoice` pack sequentially so each raw
    /// buffer is dropped immediately after unpacking, minimizing cold-start peak RAM on Android.
    ///
    /// # Errors
    ///
    /// Returns loader errors or rejects malformed assets or incompatible voice packs.
    pub fn from_loaders<E: Error>(
        load_lexicon: impl FnOnce() -> Result<Vec<u8>, E>,
        load_g2p: impl FnOnce() -> Result<Vec<u8>, E>,
        load_base: impl FnOnce() -> Result<Vec<u8>, E>,
        load_initial_voice: impl FnOnce() -> Result<Vec<u8>, E>,
        schedule: ChunkSchedule,
    ) -> Result<Self, VoiceError> {
        let frontend = EnglishFrontend::from_loaders(load_lexicon, load_g2p)
            .map_err(|e| VoiceError::new(e.to_string()))?;
        let base = BaseModelV8::from_loader(load_base)?;
        let initial_voice_bytes = load_initial_voice().map_err(|e| VoiceError::new(e.to_string()))?;
        let initial_voice = base.prepare_voice_bytes(&initial_voice_bytes)?;
        drop(initial_voice_bytes);
        Self::from_parts(frontend, &base, initial_voice, schedule)
    }

    /// Constructs a v8 synthesizer from pre-loaded components.
    ///
    /// # Errors
    ///
    /// Rejects an initial [`PreparedVoiceV8`] prepared against a different [`BaseModelV8`] instance.
    pub fn from_parts(
        frontend: EnglishFrontend,
        base: &Arc<BaseModelV8>,
        initial_voice: Arc<PreparedVoiceV8>,
        schedule: ChunkSchedule,
    ) -> Result<Self, VoiceError> {
        let session = base.session(initial_voice, schedule.max_chunk())?;
        Self::from_session(frontend, session, schedule)
    }

    /// Returns the shared frozen [`BaseModelV8`] backing this synthesizer.
    #[must_use]
    pub const fn base(&self) -> &Arc<BaseModelV8> {
        self.session.base()
    }

    /// Returns the currently attached [`PreparedVoiceV8`].
    #[must_use]
    pub const fn voice(&self) -> &Arc<PreparedVoiceV8> {
        self.session.voice()
    }

    /// Pre-folds a plug-in `.rvvoice` pack against this synthesizer's frozen base (`< 0.1 ms`).
    ///
    /// # Errors
    ///
    /// Rejects malformed `.rvvoice` packs or base-fingerprint mismatches.
    pub fn prepare_voice_bytes(&self, rvvoice_bytes: &[u8]) -> Result<Arc<PreparedVoiceV8>, VoiceError> {
        self.session.base().prepare_voice_bytes(rvvoice_bytes)
    }

    /// Instantly swaps the active plugged-in voice (`O(1)` `Arc` swap, zero allocations).
    ///
    /// # Errors
    ///
    /// Rejects a [`PreparedVoiceV8`] prepared against a different [`BaseModelV8`] instance without
    /// modifying the currently active voice.
    pub fn set_voice(&mut self, voice: Arc<PreparedVoiceV8>) -> Result<(), VoiceError> {
        self.session.set_voice(voice)
    }
}

#[cfg(feature = "frontend")]
#[derive(Clone, Copy, Debug)]
struct PhoneAnchor {
    phone_idx: usize,
    orig_start: usize,
    orig_end: usize,
}

#[cfg(feature = "frontend")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PendingMarker {
    pub(crate) native_sample: u64,
    pub(crate) byte_start: usize,
    pub(crate) byte_end: usize,
}

#[cfg(feature = "frontend")]
fn encode_phonemes_with_anchors(
    phonemes: &str,
    anchors: &[WordByteAnchor],
) -> (Vec<u16>, Vec<PhoneAnchor>) {
    let mut ids = Vec::with_capacity(phonemes.len());
    let mut out_anchors = Vec::with_capacity(anchors.len());
    let max_id = i64::try_from(VOCAB_SIZE).unwrap_or(i64::MAX);
    let mut next_anchor = 0_usize;

    for (byte_idx, ch) in phonemes.char_indices() {
        let Some(id) = PhoneTokenizer::symbol_id(ch) else {
            continue;
        };
        if id <= 0 || id >= max_id {
            continue;
        }
        let phone_idx = ids.len();
        while next_anchor < anchors.len() && anchors[next_anchor].phoneme_byte <= byte_idx {
            let a = anchors[next_anchor];
            next_anchor += 1;
            if a.byte_start < a.byte_end {
                out_anchors.push(PhoneAnchor {
                    phone_idx,
                    orig_start: a.byte_start,
                    orig_end: a.byte_end,
                });
            }
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        ids.push(id as u16);
    }
    (ids, out_anchors)
}

#[cfg(feature = "frontend")]
fn build_pending_markers(
    anchors: &[PhoneAnchor],
    sub_range: Range<usize>,
    durations: &[usize],
    hop_samples: usize,
    last_marker_span: &mut Option<(usize, usize)>,
) -> VecDeque<PendingMarker> {
    let mut prefix_frames = Vec::with_capacity(durations.len());
    let mut acc = 0_usize;
    for &d in durations {
        prefix_frames.push(acc);
        acc += d;
    }
    let mut out = VecDeque::new();
    for a in anchors {
        if a.phone_idx < sub_range.start || a.phone_idx >= sub_range.end {
            continue;
        }
        let span = (a.orig_start, a.orig_end);
        if *last_marker_span == Some(span) {
            continue;
        }
        if last_marker_span.is_some_and(|(prev_s, _)| a.orig_start < prev_s) {
            continue;
        }
        let local_idx = a.phone_idx - sub_range.start;
        if let Some(&start_frame) = prefix_frames.get(local_idx) {
            out.push_back(PendingMarker {
                native_sample: (start_frame * hop_samples) as u64,
                byte_start: a.orig_start,
                byte_end: a.orig_end,
            });
            *last_marker_span = Some(span);
        }
    }
    out
}

#[cfg(feature = "frontend")]
fn drain_native_markers(
    pending: &mut VecDeque<PendingMarker>,
    subchunk_start_sample: u64,
    chunk_start: u64,
    chunk_end: u64,
    is_last_chunk: bool,
    last_emitted_frame: &mut u64,
    out: &mut Vec<WordMarker>,
) {
    let max_frame = chunk_end.saturating_sub(1);
    while let Some(&front) = pending.front() {
        let est = subchunk_start_sample.saturating_add(front.native_sample);
        if !is_last_chunk && est >= chunk_end {
            break;
        }
        pending.pop_front();
        let frame = est.max(*last_emitted_frame).clamp(chunk_start, max_frame);
        *last_emitted_frame = frame;
        out.push(WordMarker {
            frame,
            byte_start: front.byte_start,
            byte_end: front.byte_end,
        });
    }
}

#[cfg(feature = "frontend")]
pub(crate) fn drain_sonic_ready_markers(
    table: &[PendingMarker],
    ready: &mut Vec<(u64, u32)>,
    subchunk_start_sample: u64,
    chunk_start: u64,
    chunk_end: u64,
    last_emitted_frame: &mut u64,
    out: &mut Vec<WordMarker>,
) {
    let max_frame = chunk_end.saturating_sub(1);
    for (local_out, tag) in ready.drain(..) {
        let Some(&m) = table.get(tag as usize) else {
            continue;
        };
        let est = subchunk_start_sample.saturating_add(local_out);
        let frame = est.max(*last_emitted_frame).clamp(chunk_start, max_frame);
        *last_emitted_frame = frame;
        out.push(WordMarker {
            frame,
            byte_start: m.byte_start,
            byte_end: m.byte_end,
        });
    }
}

/// RAII guard that drops a session's active plan whenever `synthesize` exits.
#[cfg(feature = "frontend")]
struct SessionPlanGuard<'a, S: StreamingSession>(&'a mut S);

#[cfg(feature = "frontend")]
impl<S: StreamingSession> Drop for SessionPlanGuard<'_, S> {
    fn drop(&mut self) {
        self.0.clear_plan();
    }
}

/// Takes the next phrase piece from `rem` up to `limit_utf16` and encodes it via `encode`.
#[cfg(feature = "frontend")]
#[allow(clippy::type_complexity)]
pub(crate) fn next_checked_phrase_piece<'a, E>(
    rem: &'a str,
    limit_utf16: usize,
    outgoing_boundary: PhraseBoundary,
    encode: &mut impl FnMut(&str) -> Result<(Vec<u16>, bool), E>,
) -> Result<Option<(PhraseSpan<'a>, &'a str, Vec<u16>)>, E> {
    const MIN_RETRY_UTF16: usize = 4;
    let Some((mut span, mut next_rem)) =
        take_next_phrase_piece(rem, limit_utf16, outgoing_boundary)
    else {
        return Ok(None);
    };
    let (mut ids, mut hit_limit) = encode(span.text)?;
    let mut span_utf16 = span.text.encode_utf16().count();
    while hit_limit && span_utf16 > MIN_RETRY_UTF16 {
        let retry_limit = if span_utf16 > MAX_FIRST_PHRASE_UTF16 {
            MAX_FIRST_PHRASE_UTF16
        } else {
            (span_utf16 / 2).max(MIN_RETRY_UTF16)
        };
        let Some((fallback_span, fallback_rem)) =
            take_next_phrase_piece(rem, retry_limit, outgoing_boundary)
        else {
            break;
        };
        if fallback_span.text.len() >= span.text.len() {
            break;
        }
        span = fallback_span;
        next_rem = fallback_rem;
        span_utf16 = span.text.encode_utf16().count();
        let (fallback_ids, fallback_hit) = encode(span.text)?;
        ids = fallback_ids;
        hit_limit = fallback_hit;
    }
    Ok(Some((span, next_rem, ids)))
}

/// Chunk-schedule-invariant tracker of trailing quiet PCM samples at the end of a phrase.
///
/// Evaluates energy over aligned `5.8 ms` sub-hop blocks (`128` samples at 22.05 kHz, `256` at
/// 44.1 kHz) so single-sample zero crossings, unvoiced fricatives, chunk boundaries, and Sonic
/// residual speeds are handled accurately.
#[cfg(any(feature = "frontend", test))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct QuietTailTracker {
    block_samples: usize,
    block_sq_sum: f64,
    block_fill: usize,
    trailing_quiet_blocks: usize,
    last_sample: f32,
}

#[cfg(any(feature = "frontend", test))]
impl QuietTailTracker {
    pub(crate) const fn with_block_samples(block_samples: usize) -> Self {
        Self {
            block_samples: if block_samples == 0 { 1 } else { block_samples },
            block_sq_sum: 0.0,
            block_fill: 0,
            trailing_quiet_blocks: 0,
            last_sample: 0.0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.block_sq_sum = 0.0;
        self.block_fill = 0;
        self.trailing_quiet_blocks = 0;
        self.last_sample = 0.0;
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn push(&mut self, samples: &[f32]) {
        let block_energy_thresh = QUIET_RMS_SQ_THRESH * (self.block_samples as f64);
        if let Some(&last) = samples.last() {
            self.last_sample = if last.is_finite() { last } else { 0.0 };
        }
        for &s in samples {
            let v = f64::from(s);
            self.block_sq_sum += v * v;
            self.block_fill += 1;
            if self.block_fill == self.block_samples {
                if self.block_sq_sum <= block_energy_thresh {
                    self.trailing_quiet_blocks += 1;
                } else {
                    self.trailing_quiet_blocks = 0;
                }
                self.block_sq_sum = 0.0;
                self.block_fill = 0;
            }
        }
    }

    #[cfg(feature = "frontend")]
    pub(crate) const fn last_sample(&self) -> f32 {
        self.last_sample
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn trailing_quiet_samples(&self) -> usize {
        if self.block_fill == 0 {
            return self.trailing_quiet_blocks * self.block_samples;
        }
        let partial_quiet = self.block_sq_sum <= QUIET_RMS_SQ_THRESH * (self.block_fill as f64);
        if partial_quiet {
            self.trailing_quiet_blocks * self.block_samples + self.block_fill
        } else {
            0
        }
    }
}

/// Returns whether a phone-ID sequence ends with expressive `!` (`5`) or `?` (`6`) punctuation
/// (ignoring trailing spaces or closing quote tokens).
#[cfg(any(feature = "frontend", test))]
pub(crate) fn is_expressive_phrase(chunk_ids: &[u16]) -> bool {
    const EXCLAMATION_ID: u16 = 5;
    const QUESTION_ID: u16 = 6;
    for &id in chunk_ids.iter().rev() {
        if matches!(id, 11 | 13 | 15 | 16) {
            continue;
        }
        return matches!(id, EXCLAMATION_ID | QUESTION_ID);
    }
    false
}

/// Returns boundary-conditioned stationary AR(1) style correlation and mid-sentence lexical rate
/// continuity parameters.
#[cfg(feature = "frontend")]
pub(crate) fn continuity_step_for(
    prev_boundary: PhraseBoundary,
    chunk_ids: &[u16],
) -> ContinuityStep {
    let (mut base_alpha, rate_lex_beta) = match prev_boundary {
        PhraseBoundary::Forced => ([0.55_f32, 0.75], 0.30_f32),
        PhraseBoundary::Clause => ([0.50_f32, 0.70], 0.15_f32),
        PhraseBoundary::Newline => ([0.42_f32, 0.50], 0.0_f32),
        PhraseBoundary::Sentence => ([0.42_f32, 0.49], 0.0_f32),
        PhraseBoundary::Paragraph => ([0.15_f32, 0.25], 0.0_f32),
        PhraseBoundary::End => ([0.0_f32; 2], 0.0_f32),
    };
    if is_expressive_phrase(chunk_ids) {
        base_alpha[0] *= 0.5;
    }
    ContinuityStep {
        base_alpha,
        rate_lex_beta,
    }
}

/// Computes the target total quiet gap in output samples for a boundary at `req_speed`.
#[cfg(feature = "frontend")]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub(crate) fn target_pause_samples_for(
    boundary: PhraseBoundary,
    req_speed: f32,
    timing: StreamTiming,
) -> usize {
    let base_ms: f32 = match boundary {
        PhraseBoundary::Forced | PhraseBoundary::End => 0.0,
        PhraseBoundary::Clause => 180.0,
        PhraseBoundary::Newline => 220.0,
        PhraseBoundary::Sentence => 320.0,
        PhraseBoundary::Paragraph => 480.0,
    };
    if base_ms <= 0.0 {
        return 0;
    }
    let sp = req_speed.clamp(0.1, 6.0);
    let scaled_ms = if sp <= 1.0 {
        (base_ms / sp).min(800.0)
    } else {
        base_ms / (sp * libm::sqrtf(sp))
    };
    ((f64::from(scaled_ms) * 0.001) * (timing.sample_rate_hz as f64)).round() as usize
}

/// Emits `deficit` silence samples in bounded cancellable blocks with a `<= 2.9 ms` half-cosine
/// taper from `prev_sample` to zero.
#[cfg(feature = "frontend")]
#[allow(clippy::cast_precision_loss)]
pub(crate) fn emit_pause_silence_for(
    mut deficit: usize,
    prev_sample: f32,
    timing: StreamTiming,
    cancelled: &AtomicBool,
    samples: &mut usize,
    emit: &mut impl FnMut(&[f32]) -> Result<bool, Box<dyn Error>>,
) -> Result<bool, VoiceError> {
    const MAX_TAPER_BUF: usize = 128;
    let ramp_max = timing.taper_max_samples().min(MAX_TAPER_BUF);
    let pause_chunk = timing.pause_chunk_samples().min(PAUSE_SILENCE_CHUNK.len());
    if prev_sample.is_finite() && prev_sample.abs() > 1e-4 && deficit > 0 && ramp_max > 0 {
        if cancelled.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let ramp_len = deficit.min(ramp_max);
        let mut ramp = [0.0_f32; MAX_TAPER_BUF];
        let denom = if deficit < ramp_max {
            (ramp_len + 1) as f32
        } else {
            ramp_len as f32
        };
        for (i, dst) in ramp[..ramp_len].iter_mut().enumerate() {
            let t = ((i + 1) as f32) / denom;
            *dst = prev_sample * 0.5 * (1.0 + libm::cosf(core::f32::consts::PI * t));
        }
        let keep_going =
            emit(&ramp[..ramp_len]).map_err(|e| VoiceError::new(e.to_string()))?;
        *samples += ramp_len;
        deficit -= ramp_len;
        if !keep_going || cancelled.load(Ordering::Relaxed) {
            return Ok(false);
        }
    }
    while deficit > 0 {
        if cancelled.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let take = deficit.min(pause_chunk);
        let keep_going = emit(&PAUSE_SILENCE_CHUNK[..take])
            .map_err(|e| VoiceError::new(e.to_string()))?;
        *samples += take;
        deficit -= take;
        if !keep_going || cancelled.load(Ordering::Relaxed) {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(any(feature = "frontend", test))]
const SPACE_ID: u16 = 16;

/// Give the planner a sentence ending for bare labels without creating a
/// source token or changing the chunk boundaries of ordinary utterances.
#[cfg(feature = "frontend")]
fn append_implied_period(ids: &mut Vec<u16>, ranges: &mut Vec<Range<usize>>) -> bool {
    const PERIOD_ID: u16 = 4;
    let Some(last) = ranges.last_mut() else {
        return false;
    };
    // The symbols up to and including space are punctuation. Skip closing quotes.
    if ids
        .iter()
        .rev()
        .find(|&&id| !matches!(id, 11 | 13 | 15 | SPACE_ID))
        .is_none_or(|&id| id <= SPACE_ID)
    {
        return false;
    }
    if last.len() == MAX_PHONES {
        // Avoid a separate one-phone plan for the period at the hard ceiling.
        let cut = last.start + bounded_phone_chunk_len(&ids[last.clone()], MAX_PHONES / 2);
        last.end = cut;
        ranges.push(cut..ids.len() + 1);
    } else {
        last.end += 1;
    }
    ids.push(PERIOD_ID);
    true
}

/// The model can breathe during a punctuation pause. Fade the rendered samples
/// so the punctuation still shapes the surrounding speech and its timing.
#[cfg(feature = "frontend")]
struct PauseFade {
    start: usize,
    /// Reopen for the next word, unless this pause ends the plan.
    end: Option<usize>,
    sonorant: bool,
}

#[cfg(feature = "frontend")]
impl PauseFade {
    fn collect(
        phones: &[u16],
        durations: &[usize],
        voiced: &[f32],
        timing: StreamTiming,
        out: &mut Vec<Self>,
    ) {
        out.clear();
        let (mut i, mut frame) = (0, 0);
        let mut previous = None;
        while i < phones.len() {
            let id = phones[i];
            if !(1..=SPACE_ID).contains(&id) {
                if !matches!(id, STRESS_PRIMARY_ID | STRESS_SECONDARY_ID) {
                    previous = Some((id, durations[i]));
                }
                frame += durations[i];
                i += 1;
                continue;
            }

            // Quotes and spaces can share a pause, but never trigger one alone.
            let first = frame;
            let mut pause = false;
            while i < phones.len() && (1..=SPACE_ID).contains(&phones[i]) {
                pause |= phones[i] <= 10;
                frame += durations[i];
                i += 1;
            }
            let last = previous.take();
            if !pause {
                continue;
            }

            // Voicing can spill into either edge of the pause.
            let mask = &voiced[first..frame];
            let tail = mask.iter().take_while(|&&v| v > 0.5).count();
            if tail == mask.len() {
                continue;
            }
            let lead = mask.iter().rev().take_while(|&&v| v > 0.5).count();
            let sonorant = last.is_none_or(|(phone, _)| is_sonorant(phone));
            // A final sonorant can devoice early, leaving an exhale on the
            // phone itself. Protect at least the first half of the phone.
            let mut start = first + tail;
            if sonorant
                && tail == 0
                && let Some((_, duration)) = last
            {
                let limit = 5.min(duration / 2);
                start -= voiced[first - limit..first]
                    .iter()
                    .rev()
                    .take_while(|&&v| v <= 0.5)
                    .count();
            }
            out.push(Self {
                start: start * timing.hop_samples,
                end: (i < phones.len()).then_some((frame - lead) * timing.hop_samples),
                sonorant,
            });
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn apply(pauses: &[Self], timing: StreamTiming, first_sample: usize, pcm: &mut [f32]) {
        let samples_per_ms = timing.sample_rate_hz as f32 / 1_000.0;
        let stop = first_sample + pcm.len();
        for p in pauses {
            if p.start >= stop {
                break;
            }
            // Obstruents need time for their release, even at fast native rates.
            let (hold, fade) = if p.sonorant {
                (0.0, 60.0)
            } else {
                (46.0, 82.0)
            };
            for t in p.start.max(first_sample)..p.end.unwrap_or(stop).min(stop) {
                let mut phase = ((t - p.start) as f32 / samples_per_ms - hold) / fade;
                if let Some(end) = p.end {
                    // Open over 25 ms and leave the last 20 ms untouched.
                    // Use the higher gain where the two ramps overlap.
                    phase = phase.min(((end - t) as f32 / samples_per_ms - 20.0) / 25.0);
                }
                if phase > 0.0 {
                    pcm[t - first_sample] *= if phase >= 1.0 {
                        0.0
                    } else {
                        0.5 + 0.5 * libm::cosf(core::f32::consts::PI * phase)
                    };
                }
            }
        }
    }
}

/// Keep the audible release that can spill into the implied period. Only
/// quiet sub-hops inside this single phone can be withheld across callbacks.
#[cfg(feature = "frontend")]
struct PeriodTail {
    before_period: usize,
    quiet: Vec<f32>,
}

#[cfg(feature = "frontend")]
impl PeriodTail {
    fn new(before_period: usize) -> Self {
        Self {
            before_period,
            quiet: Vec::new(),
        }
    }

    #[allow(clippy::cast_precision_loss)] // Sub-hop and taper lengths are bounded by 256.
    fn process(&mut self, pcm: &mut Vec<f32>, finished: bool) {
        const RMS: f64 = 0.001_259; // −58 dBFS
        let skip = self.before_period.min(pcm.len());
        self.before_period -= skip;
        if skip == pcm.len() {
            return;
        }
        // Both the OLA output and the period boundary are sub-hop aligned.
        // Use a lower threshold than pause accounting to preserve quiet fricatives.
        let mut keep = pcm.len();
        for block in pcm[skip..].rchunks_exact(SUB_HOP_SAMPLES_44K) {
            let energy: f64 = block.iter().map(|&x| f64::from(x).powi(2)).sum();
            if energy >= RMS * RMS * block.len() as f64 {
                break;
            }
            keep -= block.len();
        }
        if keep > skip && !self.quiet.is_empty() {
            debug_assert_eq!(skip, 0);
            keep += self.quiet.len();
            pcm.splice(..0, self.quiet.drain(..));
        }
        self.quiet.extend_from_slice(&pcm[keep..]);
        pcm.truncate(keep);
        if finished && !self.quiet.is_empty() {
            // Fade within the discarded silence, leaving all audible frames intact.
            let n = StreamTiming::V8.taper_max_samples();
            pcm.extend(
                self.quiet
                    .iter()
                    .take(n)
                    .enumerate()
                    .map(|(i, &x)| x * (1.0 - (i + 1) as f32 / n as f32)),
            );
        }
    }
}

/// Hard planner limit, including for one indivisible source token.
#[cfg(any(feature = "frontend", test))]
fn bounded_phone_chunk_len(ids: &[u16], limit: usize) -> usize {
    if ids.len() <= limit {
        return ids.len();
    }
    ids[..limit]
        .iter()
        .rposition(|&p| p == SPACE_ID)
        .map_or(limit, |pos| pos + 1)
}

/// Numbers can expand to many more phones than the UTF-16 phrase budget suggests.
/// Start audio with a shorter plan, then keep more context in subsequent plans.
#[cfg(feature = "frontend")]
fn split_phone_chunk_ranges(
    ids: &[u16],
    anchors: &[PhoneAnchor],
    text: &str,
    first: bool,
) -> Vec<Range<usize>> {
    const FIRST_THRESHOLD: usize = 192;
    const CONTINUATION_THRESHOLD: usize = 288;
    const MIN_SOFT_CHUNK: usize = 48;

    // Ordinary continuation phrases can reach 360 UTF-16 units. Require at least
    // the expansion ratio that would trigger a cut in a full first phrase.
    let expanded = first
        || (ids.len() > CONTINUATION_THRESHOLD
            && ids.len() * MAX_FIRST_PHRASE_UTF16 > text.encode_utf16().count() * FIRST_THRESHOLD);
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < ids.len() {
        let (threshold, target) = if first && start == 0 {
            (FIRST_THRESHOLD, 128)
        } else {
            (CONTINUATION_THRESHOLD, 224)
        };
        let remaining = &ids[start..];
        let cut = if expanded && remaining.len() > threshold {
            let too_short = |cut: usize| (cut - start).min(ids.len() - cut) < MIN_SOFT_CHUNK;
            // An internal space in "one hundred dollars" isn't a source word break.
            // Keep the separator on the left and the next marker on the right.
            anchors
                .windows(2)
                .take_while(|pair| pair[1].phone_idx <= start + MAX_PHONES)
                .filter_map(|pair| {
                    let cut = pair[1].phone_idx;
                    (cut > start
                        && ids[cut - 1] == SPACE_ID
                        && pair[0].orig_end <= pair[1].orig_start)
                        .then_some(cut)
                })
                // A short label like "Hash" can finish playing before the next
                // plan is ready. Only isolate it if no longer cut fits the limit.
                .min_by_key(|&cut| (too_short(cut), cut.abs_diff(start + target)))
                .filter(|&cut| remaining.len() > MAX_PHONES || !too_short(cut))
        } else {
            None
        };
        let end = cut.unwrap_or_else(|| start + bounded_phone_chunk_len(remaining, MAX_PHONES));
        ranges.push(start..end);
        start = end;
    }
    ranges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "frontend")]
    #[test]
    fn sonic_preserves_small_speedups_above_the_native_cap() {
        assert_eq!(residual_sonic_speed(1.5, 1.48), None);
        assert_eq!(residual_sonic_speed(1.55, 1.56), None);
        for requested in [1.51, 1.55, 1.6, 2.0, 3.0, 6.0] {
            let residual = residual_sonic_speed(requested, 1.5).expect("speedup");
            assert!((residual * 1.5 - requested).abs() < 1e-6);
        }
        assert!(residual_sonic_speed(1.5, 1.4).is_some());
        assert!(residual_sonic_speed(0.4, 0.5).is_some());
    }

    #[test]
    fn stream_timing_v8_constants_match_44k_geometry() {
        assert_eq!(StreamTiming::V8.sample_rate_hz, 44_100);
        assert_eq!(StreamTiming::V8.hop_samples, 512);
        assert_eq!(StreamTiming::V8.sub_hop_samples, 256);
        assert_eq!(StreamTiming::V8.ola_flush_samples(), 768);
        assert_eq!(StreamTiming::V8.quiet_block_samples(), 256);
        assert_eq!(StreamTiming::V8.taper_max_samples(), 128);
        assert_eq!(StreamTiming::V8.pause_chunk_samples(), 4096);
        assert_eq!(StreamTiming::V8.max_chunk_samples(16), 8960);
    }

    #[test]
    fn phone_chunk_splitting_respects_word_boundaries_and_limit() {
        assert_eq!(bounded_phone_chunk_len(&[50, 156, 25, 4], 512), 4);
        assert_eq!(
            bounded_phone_chunk_len(&[50, 51, 52, 16, 60, 61, 62, 63], 6),
            4
        );
        assert_eq!(bounded_phone_chunk_len(&[50; 11], 4), 4);
    }

    #[cfg(feature = "frontend")]
    #[test]
    fn pause_fades_require_punctuation_and_cover_the_whole_separator_run() {
        let timing = StreamTiming::V8;
        let mut pauses = Vec::new();
        for id in 1..=SPACE_ID {
            // Spaces and quotes around a mark belong to the same pause.
            let ids = [58, 11, SPACE_ID, id, 15, SPACE_ID, 43];
            PauseFade::collect(&ids, &[4; 7], &[0.0; 28], timing, &mut pauses);
            if id <= 10 {
                assert_eq!(pauses.len(), 1);
                assert_eq!(pauses[0].start, 4 * timing.hop_samples);
                assert_eq!(pauses[0].end, Some(24 * timing.hop_samples));
            } else {
                assert!(pauses.is_empty());
            }
        }
        for id in 11..=SPACE_ID {
            PauseFade::collect(&[58, id, 43], &[4; 3], &[0.0; 12], timing, &mut pauses);
            assert!(pauses.is_empty());
        }
    }

    #[cfg(feature = "frontend")]
    #[test]
    fn pause_fades_protect_voicing_and_bound_early_devoicing() {
        let timing = StreamTiming::V8;
        let mut pauses = Vec::new();
        let ids = [56, 1, 43]; // /n/ ; /a/
        let mut voiced = [1.0; 44];
        PauseFade::collect(&ids, &[12, 24, 8], &voiced, timing, &mut pauses);
        assert!(pauses.is_empty());
        voiced[15..34].fill(0.0);
        PauseFade::collect(&ids, &[12, 24, 8], &voiced, timing, &mut pauses);
        assert_eq!(pauses[0].start, 15 * timing.hop_samples);
        assert_eq!(pauses[0].end, Some(34 * timing.hop_samples));

        // Stop at the voicing edge, five frames or half the last phone.
        for (duration, unvoiced, early) in [(12, 2, 2), (12, 8, 5), (7, 7, 3)] {
            let mut mask = vec![0.0; duration + 20];
            mask[..duration - unvoiced].fill(1.0);
            PauseFade::collect(&[56, 4], &[duration, 20], &mask, timing, &mut pauses);
            assert_eq!(pauses[0].start, (duration - early) * timing.hop_samples);
        }
        for stress in [STRESS_PRIMARY_ID, STRESS_SECONDARY_ID] {
            PauseFade::collect(
                &[56, stress, 4],
                &[8, 1, 20],
                &[0.0; 29],
                timing,
                &mut pauses,
            );
            assert_eq!(pauses[0].start, 5 * timing.hop_samples);
            assert!(pauses[0].sonorant);
        }
    }

    #[cfg(feature = "frontend")]
    #[test]
    fn pause_fades_preserve_releases_across_arbitrary_callback_splits() {
        // One sample per millisecond makes the hold and fade boundaries exact.
        let timing = StreamTiming {
            sample_rate_hz: 1_000,
            hop_samples: 10,
            sub_hop_samples: 5,
        };
        let mut pauses = Vec::new();
        // Leading pause, /p/ release, short pause, /n/ and final pause.
        let ids = [1, 58, 9, 58, 3, 56, 4];
        let durations = [20, 6, 20, 6, 2, 8, 20];
        let mut mask = [0.0; 82];
        mask[54..62].fill(1.0);
        PauseFade::collect(&ids, &durations, &mask, timing, &mut pauses);
        let mut full = [1.0; 820];
        PauseFade::apply(&pauses, timing, 0, &mut full);
        assert!((full[30] - 0.5).abs() < 1e-6);
        assert_eq!(full[60..=155], [0.0; 96]);
        assert_eq!(full[180..=306], [1.0; 127]);
        assert!((full[347] - 0.5).abs() < 1e-6);
        assert_eq!(full[388..=415], [0.0; 28]);
        assert_eq!(full[440..=620], [1.0; 181]);
        assert_eq!(full[680..], [0.0; 140]);
        for size in [1, 17, 83, 211, 501] {
            let mut split = [1.0; 820];
            for (i, chunk) in split.chunks_mut(size).enumerate() {
                PauseFade::apply(&pauses, timing, i * size, chunk);
            }
            assert_eq!(split, full);
        }
    }

    #[cfg(feature = "frontend")]
    #[test]
    fn implied_period_belongs_to_the_last_plan_and_respects_the_phone_limit() {
        for count in [
            1,
            MAX_PHONES - 1,
            MAX_PHONES,
            MAX_PHONES + 1,
            2 * MAX_PHONES,
        ] {
            let mut ids = vec![50; count];
            let mut ranges = split_phone_chunk_ranges(&ids, &[], "word", true);
            assert!(append_implied_period(&mut ids, &mut ranges));
            assert_eq!(ids[count], 4);
            assert!(ranges.iter().cloned().flatten().eq(0..=count));
            assert!(ranges.iter().all(|r| (1..=MAX_PHONES).contains(&r.len())));
            assert!(ranges.last().unwrap().len() > 1);
            assert!(!append_implied_period(&mut ids, &mut ranges));
        }
        for mut ids in [
            vec![],
            vec![50, 4],
            vec![50, 5, 11],
            vec![50, 6, 15, SPACE_ID],
        ] {
            let mut ranges = split_phone_chunk_ranges(&ids, &[], "word.", true);
            let original = ids.clone();
            assert!(!append_implied_period(&mut ids, &mut ranges));
            assert_eq!(ids, original);
        }
    }

    #[cfg(feature = "frontend")]
    #[test]
    fn implied_period_trims_only_trailing_quiet_blocks_across_callbacks() {
        const N: usize = SUB_HOP_SAMPLES_44K;
        // Two quiet lexical blocks, one quiet block before a soft release, then silence.
        let samples = [0.0, 0.0005, 0.001, 0.0013, 0.001, 0.0, 0.0]
            .into_iter()
            .flat_map(|s| [s; N])
            .collect::<Vec<_>>();
        for chunk_size in [N, 2 * N, 3 * N, samples.len()] {
            let mut tail = PeriodTail::new(2 * N);
            let mut output = Vec::new();
            let mut chunks = samples.chunks(chunk_size).peekable();
            while let Some(chunk) = chunks.next() {
                let mut pcm = chunk.to_vec();
                tail.process(&mut pcm, chunks.peek().is_none());
                output.extend(pcm);
            }
            assert_eq!(&output[..4 * N], &samples[..4 * N]);
            assert_eq!(output.len(), 4 * N + StreamTiming::V8.taper_max_samples());
            assert!(output[4 * N..].windows(2).all(|w| w[0] > w[1]));
            assert_eq!(output.last(), Some(&0.0));
        }
        let mut tail = PeriodTail::new(0);
        let mut release = samples[..4 * N].to_vec();
        tail.process(&mut release, true);
        assert_eq!(release, samples[..4 * N]);
    }

    #[cfg(feature = "frontend")]
    #[test]
    fn dense_plans_keep_source_words_and_ordinary_prose_intact() {
        let mut ids = [50; 600];
        let anchors = [(0, 0), (96, 6), (128, 6), (129, 12), (320, 18), (540, 24)].map(
            |(phone_idx, orig_start)| PhoneAnchor {
                phone_idx,
                orig_start,
                orig_end: orig_start + 5,
            },
        );
        // 128 overlaps the previous source word and 129 has no preceding space.
        for cut in [96, 128, 320, 540] {
            ids[cut - 1] = SPACE_ID;
        }
        let split = |len, text: &str, first| {
            let valid = anchors.partition_point(|a| a.phone_idx < len);
            split_phone_chunk_ranges(&ids[..len], &anchors[..valid], text, first)
        };
        let dense = "$1.23 ".repeat(6);
        assert_eq!(split(192, &dense, true).len(), 1);
        assert_eq!(split(193, &dense, true), [0..96, 96..193]);
        assert_eq!(split(600, &dense, true), [0..96, 96..320, 320..600]);
        assert_eq!(split(288, &dense, false).len(), 1);
        assert_eq!(split(289, &dense, false), [0..96, 96..289]);
        assert_eq!(split(328, &"word ".repeat(70), false).len(), 1);
        assert_eq!(
            split_phone_chunk_ranges(&ids, &[], "1234", true),
            [0..320, 320..600]
        );
        assert_eq!(
            split_phone_chunk_ranges(&[50; 1100], &[], "1234", true),
            [0..512, 512..1024, 1024..1100]
        );
    }

    #[cfg(feature = "frontend")]
    #[test]
    fn keep_short_labels_with_long_values_unless_the_planner_limit_requires_a_cut() {
        let mut ids = [50; 568];
        ids[4] = SPACE_ID;
        ids[286] = SPACE_ID;
        let anchors = [0, 5, 287].map(|phone_idx| PhoneAnchor {
            phone_idx,
            orig_start: phone_idx,
            orig_end: phone_idx + 1,
        });
        assert_eq!(
            split_phone_chunk_ranges(&ids[..293], &anchors, "Hash ... end", true).len(),
            1
        );
        assert_eq!(
            split_phone_chunk_ranges(&ids[..514], &anchors[..2], "Hash ...", true),
            [0..5, 5..514]
        );
        // With two long values the later boundary fits, even though the
        // label is closer to the target and the input exceeds MAX_PHONES.
        assert_eq!(
            split_phone_chunk_ranges(&ids, &anchors, "Hash ... ...", true),
            [0..287, 287..568]
        );
    }

    #[test]
    fn quiet_tail_tracker_44k_is_chunk_schedule_invariant_and_ignores_fricatives() {
        let mut pcm = Vec::new();
        pcm.extend((0..1024).map(|i| if i % 2 == 0 { 0.05_f32 } else { -0.05_f32 }));
        pcm.extend((0..840).map(|i| if i % 2 == 0 { 0.001_f32 } else { -0.001_f32 }));

        let mut full = QuietTailTracker::with_block_samples(StreamTiming::V8.quiet_block_samples());
        full.push(&pcm);
        assert_eq!(full.trailing_quiet_samples(), 840);

        let mut chunked =
            QuietTailTracker::with_block_samples(StreamTiming::V8.quiet_block_samples());
        for chunk in pcm.chunks(137) {
            chunked.push(chunk);
        }
        assert_eq!(chunked.trailing_quiet_samples(), 840);

        chunked.push(&[0.02_f32; 32]);
        assert_eq!(chunked.trailing_quiet_samples(), 0);
        chunked.reset();
        assert_eq!(chunked.trailing_quiet_samples(), 0);
    }

    #[test]
    fn expressive_phrase_detection_handles_trailing_quotes_and_spaces() {
        assert!(is_expressive_phrase(&[50, 6])); // ?
        assert!(is_expressive_phrase(&[50, 5, 11, 16])); // !"
        assert!(!is_expressive_phrase(&[50, 4])); // .
        assert!(!is_expressive_phrase(&[50, 3, 16])); // ,
    }

    #[cfg(feature = "frontend")]
    #[test]
    fn pause_targets_taper_cancellation_and_markers_at_44k() {
        assert_eq!(
            target_pause_samples_for(PhraseBoundary::Forced, 1.0, StreamTiming::V8),
            0
        );
        assert_eq!(
            target_pause_samples_for(PhraseBoundary::End, 1.0, StreamTiming::V8),
            0
        );
        let clause = target_pause_samples_for(PhraseBoundary::Clause, 1.0, StreamTiming::V8);
        let newline = target_pause_samples_for(PhraseBoundary::Newline, 1.0, StreamTiming::V8);
        let sent = target_pause_samples_for(PhraseBoundary::Sentence, 1.0, StreamTiming::V8);
        let para = target_pause_samples_for(PhraseBoundary::Paragraph, 1.0, StreamTiming::V8);
        assert!(clause < newline && newline < sent && sent < para);

        // Slower speech increases pauses (capped at 800 ms); faster speech compresses cleanly.
        let slow_para = target_pause_samples_for(PhraseBoundary::Paragraph, 0.5, StreamTiming::V8);
        assert_eq!(slow_para, 35_280); // 0.800 s * 44,100 Hz
        let fast_sent = target_pause_samples_for(PhraseBoundary::Sentence, 2.5, StreamTiming::V8);
        assert!(fast_sent < sent / 3 && fast_sent > 2_000);

        // Questions halve pitch/span carry while keeping loudness carry steady.
        let decl = continuity_step_for(PhraseBoundary::Sentence, &[50, 4]);
        let quest = continuity_step_for(PhraseBoundary::Sentence, &[50, 6]);
        assert!((quest.base_alpha[0] - decl.base_alpha[0] * 0.5).abs() < 1e-6);
        assert!((quest.base_alpha[1] - decl.base_alpha[1]).abs() < 1e-6);

        // Short and long pause deficits taper smoothly without snapping sample 0 to 0.0.
        for deficit in [1_usize, 16, 128, 5000] {
            let cancel = AtomicBool::new(false);
            let mut count = 0usize;
            let mut emitted = Vec::new();
            let ok = emit_pause_silence_for(
                deficit,
                0.05_f32,
                StreamTiming::V8,
                &cancel,
                &mut count,
                &mut |c| {
                    emitted.extend_from_slice(c);
                    Ok(true)
                },
            )
            .expect("pause emit");
            assert!(ok);
            assert_eq!(count, deficit);
            assert_eq!(emitted.len(), deficit);
            assert!(emitted[0] > 0.01 && emitted[0] < 0.05);
            if deficit >= 128 {
                assert!(emitted[127].abs() < 1e-6);
                assert!(emitted[128..].iter().all(|&s| s == 0.0));
            }
        }

        // Cancellation set inside the final pause block must return Ok(false) immediately.
        let cancel_on_last = AtomicBool::new(false);
        let mut emitted_samples = 0usize;
        let keep_going = emit_pause_silence_for(
            100,
            0.0_f32,
            StreamTiming::V8,
            &cancel_on_last,
            &mut emitted_samples,
            &mut |_| {
                cancel_on_last.store(true, Ordering::Relaxed);
                Ok(true)
            },
        )
        .expect("emit pause cancel");
        assert!(
            !keep_going,
            "cancellation on final pause block must stop before next phrase"
        );
        assert_eq!(emitted_samples, 100);

        // Hop=512 marker sample positions.
        let anchors = vec![
            PhoneAnchor {
                phone_idx: 0,
                orig_start: 0,
                orig_end: 5,
            },
            PhoneAnchor {
                phone_idx: 2,
                orig_start: 6,
                orig_end: 11,
            },
        ];
        let durations = [4_usize, 7, 5];
        let mut last8 = None;
        let m8 = build_pending_markers(
            &anchors,
            0..3,
            &durations,
            StreamTiming::V8.hop_samples,
            &mut last8,
        );
        assert_eq!(m8.len(), 2);
        assert_eq!(m8[0].native_sample, 0);
        assert_eq!(m8[1].native_sample, 11 * 512);
    }

    #[cfg(feature = "frontend")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn next_checked_phrase_piece_handles_g2p_budget_halving_and_opening_widen() {
        let zorbavs = std::iter::repeat_n("Zorbav", 20)
            .collect::<Vec<_>>()
            .join(" ");
        let mut rem = zorbavs.as_str();
        let mut total_words = 0usize;
        while let Some((span, next_rem, _)) = next_checked_phrase_piece::<()>(
            rem,
            MAX_CONTINUATION_PHRASE_UTF16,
            PhraseBoundary::End,
            &mut |s| {
                let words = s.split_whitespace().count();
                Ok((vec![50; words.max(1)], words > 16))
            },
        )
        .expect("ok")
        {
            let words = span.text.split_whitespace().count();
            assert!(
                words <= 16,
                "piece still exceeded 16-word G2P budget: {words}"
            );
            total_words += words;
            rem = next_rem;
        }
        assert_eq!(total_words, 20);

        let warn_tail = format!("{}finished", "⚠".repeat(150));
        let mut wrem = warn_tail.as_str();
        let mut pieces = Vec::new();
        while let Some((span, next_rem, _)) = next_checked_phrase_piece::<()>(
            wrem,
            MAX_CONTINUATION_PHRASE_UTF16,
            PhraseBoundary::End,
            &mut |s| {
                let hit = s.split_whitespace().any(|tok| tok.len() > 128);
                Ok((vec![50], hit))
            },
        )
        .expect("ok")
        {
            assert!(
                span.text.split_whitespace().all(|tok| tok.len() <= 128),
                "piece still exceeded 128B chunk cap: {} bytes",
                span.text.len()
            );
            pieces.push(span.text);
            wrem = next_rem;
        }
        assert!(pieces.last().is_some_and(|p| p.ends_with("finished")));

        let open_349 = std::iter::repeat_n("word", 70)
            .collect::<Vec<_>>()
            .join(" ");
        let text = format!("---\n{open_349}");
        let mut emitted_any = false;
        let mut spoken_lens = Vec::new();
        for sent in sentence_spans(&text) {
            let mut srem = sent.text;
            while !srem.is_empty() {
                let cap = if emitted_any {
                    MAX_CONTINUATION_PHRASE_UTF16
                } else {
                    MAX_FIRST_PHRASE_UTF16
                };
                let Some((span, next_rem, ids)) =
                    next_checked_phrase_piece::<()>(srem, cap, sent.boundary_after, &mut |s| {
                        let audible = s.chars().any(char::is_alphabetic);
                        Ok((if audible { vec![50] } else { Vec::new() }, false))
                    })
                    .expect("ok")
                else {
                    break;
                };
                srem = next_rem;
                if !ids.is_empty() {
                    emitted_any = true;
                    spoken_lens.push(span.text.encode_utf16().count());
                }
            }
        }
        assert_eq!(
            spoken_lens.len(),
            2,
            "expected 2 pieces (149 + 199), got {spoken_lens:?}"
        );
        assert!(spoken_lens[0] <= MAX_FIRST_PHRASE_UTF16);
        assert!(
            spoken_lens[1] > MAX_FIRST_PHRASE_UTF16
                && spoken_lens[1] <= MAX_CONTINUATION_PHRASE_UTF16
        );

        let sym_tail = format!("{}go", "≤≥".repeat(7));
        let mut sym_rem = sym_tail.as_str();
        let mut sym_pieces = Vec::new();
        while let Some((span, next_rem, _)) = next_checked_phrase_piece::<()>(
            sym_rem,
            MAX_FIRST_PHRASE_UTF16,
            PhraseBoundary::End,
            &mut |s| {
                let hit = s.chars().filter(|&c| matches!(c, '≤' | '≥')).count() * 5 > 64;
                Ok((vec![50], hit))
            },
        )
        .expect("ok")
        {
            sym_pieces.push(span.text);
            sym_rem = next_rem;
        }
        assert!(sym_pieces.last().is_some_and(|p| p.ends_with("go")));
    }

    #[cfg(feature = "frontend")]
    #[test]
    fn strip_markdown_links_prevents_url_leaks_and_dense_label_drops() {
        use runevox_runtime::strip_markdown_links;

        let wrapped_sym = format!("[{}go](https://example.com)", "≤≥".repeat(7));
        let wrapped_stripped = strip_markdown_links(&wrapped_sym);
        let mut wsym_rem = wrapped_stripped.as_ref();
        let mut wsym_pieces = Vec::new();
        while let Some((span, next_rem, _)) = next_checked_phrase_piece::<()>(
            wsym_rem,
            MAX_FIRST_PHRASE_UTF16,
            PhraseBoundary::End,
            &mut |s| {
                let hit = s.chars().filter(|&c| matches!(c, '≤' | '≥')).count() * 5 > 64;
                Ok((vec![50], hit))
            },
        )
        .expect("ok")
        {
            wsym_pieces.push(span.text);
            wsym_rem = next_rem;
        }
        assert!(wsym_pieces.last().is_some_and(|p| p.ends_with("go")));

        for url_pad in [52_usize, 150_usize] {
            let md_link = format!("[Open](https://example.org/{})", "a".repeat(url_pad));
            let link_oov = format!(
                "{md_link} {}",
                std::iter::repeat_n("zav", 17).collect::<Vec<_>>().join(" ")
            );
            let stripped = strip_markdown_links(&link_oov);
            let mut lrem = stripped.as_ref();
            let mut emitted_zavs = 0_usize;
            while let Some((span, next_rem, _)) = next_checked_phrase_piece::<()>(
                lrem,
                MAX_CONTINUATION_PHRASE_UTF16,
                PhraseBoundary::End,
                &mut |s| {
                    let zavs = s.split_whitespace().filter(|&w| w == "zav").count();
                    Ok((vec![50], zavs > 16))
                },
            )
            .expect("ok")
            {
                assert!(!span.text.contains("example.org"));
                let zavs = span.text.split_whitespace().filter(|&w| w == "zav").count();
                assert!(zavs <= 16);
                emitted_zavs += zavs;
                lrem = next_rem;
            }
            assert_eq!(emitted_zavs, 17);
        }

        let ready_stripped = strip_markdown_links("[Ready?](https://example.org) Continue.");
        let ready_spans = sentence_spans(&ready_stripped);
        assert_eq!(ready_spans.len(), 2);
        assert_eq!(ready_spans[0].text, "Ready?");
        assert_eq!(ready_spans[0].boundary_after, PhraseBoundary::Sentence);
        assert_eq!(ready_spans[1].text, "Continue.");
        assert_eq!(ready_spans[1].boundary_after, PhraseBoundary::End);
        assert_eq!(
            strip_markdown_links("See [version][](https://example.org)(draft).").as_ref(),
            "See [version](draft)."
        );
    }

    #[cfg(feature = "frontend")]
    #[test]
    fn sonic_marker_drain_never_defers_past_first_audible_block() {
        let cases = [
            (
                0.1_f32 / crate::planner::NATIVE_SPEED_MIN,
                0.25_f32 / crate::planner::NATIVE_PITCH_MIN,
            ),
            (2.4_f32, 1.0_f32),
        ];

        let onset_in = 6_144_usize;
        let total_in = 16_384_usize;
        let mut signal = vec![0.0_f32; total_in];
        for (i, s) in signal[onset_in..].iter_mut().enumerate() {
            let phase = f32::from(u16::try_from(i).expect("small test index")) * 0.11;
            *s = phase.sin() * 0.5;
        }

        for (sonic_speed, sonic_pitch) in cases {
            let run_with_chunk = |chunk_size: usize| -> (u64, u64, u64, u64) {
                let mut sonic = SonicProcessor::with_sample_rate(StreamTiming::V8.sample_rate_hz)
                    .expect("sonic 44k");
                assert!(
                    sonic
                        .configure(sonic_speed, sonic_pitch)
                        .expect("configure sonic")
                );
                let table = [PendingMarker {
                    native_sample: onset_in as u64,
                    byte_start: 0,
                    byte_end: 4,
                }];
                sonic.queue_marker(onset_in as u64, 0);
                let mut ready = Vec::new();
                let mut total_out = 0_u64;
                let mut last_emitted = 0_u64;
                let mut first_nonzero_frame: Option<u64> = None;
                let mut marker_frame: Option<u64> = None;
                let mut marker_block_end: Option<u64> = None;
                let mut first_nonzero_block_end: Option<u64> = None;

                for chunk in signal.chunks(chunk_size) {
                    sonic.queue_input(chunk);
                    if sonic.has_output() {
                        sonic.drain_ready_markers(&mut ready);
                        let out = sonic.take_output();
                        let chunk_start = total_out;
                        let chunk_end = total_out + out.len() as u64;
                        if first_nonzero_frame.is_none()
                            && let Some(pos) = out.iter().position(|&v| v.abs() > 1e-6)
                        {
                            first_nonzero_frame = Some(chunk_start + pos as u64);
                            first_nonzero_block_end = Some(chunk_end);
                        }
                        let mut ms = Vec::new();
                        drain_sonic_ready_markers(
                            &table,
                            &mut ready,
                            0,
                            chunk_start,
                            chunk_end,
                            &mut last_emitted,
                            &mut ms,
                        );
                        if let Some(m) = ms.first() {
                            marker_frame = Some(m.frame);
                            marker_block_end = Some(chunk_end);
                        }
                        total_out = chunk_end;
                    }
                }
                (
                    first_nonzero_frame.expect("expected audible onset"),
                    first_nonzero_block_end.expect("expected audible block"),
                    marker_frame.expect("marker should have drained before EOS"),
                    marker_block_end.expect("expected marker block"),
                )
            };

            let (nz1024, nz_end1024, mf1024, m_end1024) = run_with_chunk(1024);
            let (nz256, nz_end256, mf256, m_end256) = run_with_chunk(256);
            assert!(
                m_end1024 <= nz_end1024 && mf1024 <= nz1024,
                "1024-chunk marker late for ({sonic_speed}, {sonic_pitch}): mf={mf1024} vs nz={nz1024} (blocks {m_end1024} vs {nz_end1024})"
            );
            assert!(
                m_end256 <= nz_end256 && mf256 <= nz256,
                "256-chunk marker late for ({sonic_speed}, {sonic_pitch}): mf={mf256} vs nz={nz256} (blocks {m_end256} vs {nz_end256})"
            );
            assert_eq!(
                mf1024, mf256,
                "marker frame must be identical across input chunk sizes for ({sonic_speed}, {sonic_pitch})"
            );
        }
    }

    #[cfg(feature = "frontend")]
    fn load_frontend(assets: &crate::test_assets::V8Assets) -> EnglishFrontend {
        let lex = std::fs::read(&assets.lexicon).expect("read lexicon");
        let g2p = std::fs::read(&assets.g2p).expect("read g2p");
        EnglishFrontend::from_lexicon_bytes(&lex, &g2p).expect("load frontend")
    }

    #[cfg(feature = "frontend")]
    fn check_marked_audio(
        synth: &mut VoiceSynthesizerV8,
        text: &str,
        speed: u16,
        case: &str,
    ) -> usize {
        let mut pcm = Vec::new();
        let mut markers = Vec::new();
        let frames = synth
            .synthesize_with_markers(
                text,
                f32::from(speed),
                1.0,
                42,
                PlanOptions::v8_default(),
                &AtomicBool::new(false),
                |chunk, words| {
                    pcm.extend_from_slice(chunk);
                    markers.extend_from_slice(words);
                    Ok(true)
                },
            )
            .unwrap_or_else(|e| panic!("{case}: {e}"));
        assert_eq!(frames, pcm.len(), "{case}");
        assert!(
            pcm.iter().all(|s| s.is_finite() && s.abs() < 1.0),
            "{case}: non-finite or clipped audio"
        );
        let energy: f64 = pcm.iter().map(|&s| f64::from(s).powi(2)).sum();
        let count = u32::try_from(frames).expect("short prompt");
        assert!(
            energy > QUIET_RMS_SQ_THRESH * f64::from(count),
            "{case}: silent"
        );

        assert!(markers.is_sorted_by_key(|m| m.frame), "{case}: {markers:?}");
        assert!(
            markers.iter().all(|m| m.frame < frames as u64),
            "{case}: {markers:?} outside {frames} frames"
        );
        let words: Vec<_> = markers
            .iter()
            .map(|m| {
                text.get(m.byte_start..m.byte_end)
                    .unwrap_or_else(|| panic!("{case}: invalid marker {m:?}"))
            })
            .collect();
        assert_eq!(words, text.split_whitespace().collect::<Vec<_>>(), "{case}");
        frames
    }

    #[cfg(feature = "frontend")]
    #[test]
    #[ignore = "requires RUNEVOX_V8_TEST_DIR (see README)"]
    fn v8_release_voices_audio_durations_and_word_markers() {
        let assets = crate::test_assets::v8_assets();
        let (base, voice) = crate::v8::session::tests::load_base_and_voice(&assets);
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let per_thread = assets.voices.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for packs in assets.voices.chunks(per_thread) {
                let mut synth = VoiceSynthesizerV8::from_parts(
                    load_frontend(&assets),
                    &base,
                    Arc::clone(&voice),
                    ChunkSchedule::default_balanced(),
                )
                .expect("build v8 synth");
                scope.spawn(move || {
                    for pack in packs {
                        check_release_voice(&mut synth, pack);
                    }
                });
            }
        });
    }

    #[cfg(feature = "frontend")]
    fn check_release_voice(synth: &mut VoiceSynthesizerV8, pack: &std::path::Path) {
        let name = pack.display();
        let bytes = std::fs::read(pack).expect("read voice");
        let voice = synth
            .prepare_voice_bytes(&bytes)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        synth.set_voice(voice).expect("switch voice");

        // Broad bounds for normal speech in milliseconds, independent of the native speed cap.
        for (text, duration_ms) in [
            ("Settings", 300..=1_300),
            ("Your battery is running low.", 900..=3_000),
            (
                "The download is complete. Tap here to open the file.",
                2_000..=5_500,
            ),
        ] {
            let mut normal = 0;
            let mut previous = usize::MAX;
            for speed in [1_u16, 2, 3, 6] {
                let case = format!("{name}, {text:?}, {speed}x");
                let frames = check_marked_audio(synth, text, speed, &case);
                if speed == 1 {
                    normal = frames;
                    let ms = frames * 1_000 / SAMPLE_RATE_44K;
                    assert!(duration_ms.contains(&ms), "{case}: {ms} ms");
                }
                // Leave room for rounding, pause top-ups and Sonic's pitch-period granularity.
                let scaled = frames * usize::from(speed);
                assert!(
                    frames < previous && scaled.abs_diff(normal) <= normal / 5,
                    "{case}: {frames} frames vs {normal} at 1x"
                );
                previous = frames;
            }
        }
    }

    #[cfg(feature = "frontend")]
    #[test]
    #[ignore = "requires RUNEVOX_V8_TEST_DIR (see README)"]
    #[allow(clippy::too_many_lines)]
    fn v8_end_to_end_request_isolation_single_phrase_parity_and_schedule_invariance() {
        let assets = crate::test_assets::v8_assets();
        let (base, voice) = crate::v8::session::tests::load_base_and_voice(&assets);
        let make_synth = |schedule: ChunkSchedule| -> VoiceSynthesizerV8 {
            let frontend = load_frontend(&assets);
            VoiceSynthesizerV8::from_parts(frontend, &base, Arc::clone(&voice), schedule)
                .expect("build v8 synth")
        };
        let mut synth_a = make_synth(ChunkSchedule::default_balanced());
        let mut synth_b = make_synth(ChunkSchedule::default_balanced());
        let mut synth_low = make_synth(ChunkSchedule::low_latency());

        let cancel = AtomicBool::new(false);
        let opts = PlanOptions::v8_default();
        let sentinel = "Settings… blue.";
        let multi = "First sentence ends here. Second sentence follows cleanly!\n\nThird paragraph starts fresh? Yes, indeed.";

        // 1. Compare against the raw session before and after fading the full buffer.
        // This voice breathes in the ellipsis and carries /u/ into the period.
        let mut single_pcm = Vec::new();
        synth_a
            .synthesize(sentinel, 1.0, 1.0, 42, opts, &cancel, |c| {
                single_pcm.extend_from_slice(c);
                Ok(true)
            })
            .expect("synth single");
        let ids = synth_a.text_to_phone_ids(sentinel).expect("phonemize");
        let mut raw_sess = base
            .session(
                Arc::clone(&voice),
                ChunkSchedule::default_balanced().max_chunk(),
            )
            .expect("raw session");
        let plan = raw_sess
            .begin(&ids, opts, PlanNoise::from_seed(42))
            .expect("begin");
        let mut pauses = Vec::new();
        PauseFade::collect(
            &ids,
            &plan.durations,
            &plan.v_hard,
            StreamTiming::V8,
            &mut pauses,
        );
        let before = |i: usize| plan.durations[..i].iter().sum::<usize>();
        let pause = before(ids.iter().position(|&id| id == 4).unwrap());
        let blue = before(ids.iter().position(|&id| id == SPACE_ID).unwrap() + 1);
        let period = before(ids.len() - 1);
        let spill = plan.v_hard[period..]
            .iter()
            .take_while(|&&v| v > 0.5)
            .count();
        assert!(spill > 0);
        let mut raw_pcm = Vec::new();
        let mut buf = Vec::new();
        while raw_sess
            .next_chunk(&ChunkSchedule::default_balanced(), &mut buf)
            .expect("chunk")
        {
            raw_pcm.extend_from_slice(&buf);
        }
        assert_eq!(single_pcm.len(), raw_pcm.len());
        let hop = StreamTiming::V8.hop_samples;
        // Protect the /z/ release and the next word through its voiced tail.
        let release = (pause + 3) * hop;
        assert_eq!(single_pcm[..release], raw_pcm[..release]);
        let vowel = blue * hop..(period + spill) * hop;
        assert_eq!(single_pcm[vowel.clone()], raw_pcm[vowel]);
        let middle = (pause + 12) * hop..(blue - 4) * hop;
        assert!(raw_pcm[middle.clone()].iter().any(|x| x.abs() > 0.001));
        assert!(single_pcm[middle].iter().all(|&x| x == 0.0));
        assert!(
            single_pcm[(period + spill + 6) * hop..]
                .iter()
                .all(|&x| x == 0.0)
        );
        PauseFade::apply(&pauses, StreamTiming::V8, 0, &mut raw_pcm);
        for (i, (&a, &b)) in single_pcm.iter().zip(raw_pcm.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "single-phrase bit mismatch at sample {i}: {a} vs {b}"
            );
        }

        // 2. Request-scoped isolation across full run, early callback stop, cancel, and error.
        let mut multi_bal = Vec::new();
        synth_a
            .synthesize(multi, 1.0, 1.0, 77, opts, &cancel, |c| {
                multi_bal.extend_from_slice(c);
                Ok(true)
            })
            .expect("synth multi");
        let mut seen = 0usize;
        synth_a
            .synthesize(multi, 1.0, 1.0, 99, opts, &cancel, |c| {
                seen += c.len();
                Ok(seen < 8192)
            })
            .expect("callback stop");
        // An oversized second chunk would fail if cancellation from the first
        // callback still let the synthesizer run another inference step.
        synth_a.schedule.ramp[1] = usize::MAX;
        let cancel_mid = AtomicBool::new(false);
        let partial = synth_a
            .synthesize(multi, 1.0, 1.0, 101, opts, &cancel_mid, |_| {
                assert!(
                    !cancel_mid.swap(true, Ordering::Relaxed),
                    "audio after cancel"
                );
                Ok(true)
            })
            .expect("cancel mid");
        assert!(cancel_mid.load(Ordering::Relaxed));
        synth_a.schedule = ChunkSchedule::default_balanced();
        assert!(partial > 0 && partial < multi_bal.len());
        assert!(
            synth_a
                .synthesize(multi, -1.0, 1.0, 102, opts, &cancel, |_| Ok(true))
                .is_err()
        );
        let mut after_a = Vec::new();
        synth_a
            .synthesize(sentinel, 1.0, 1.0, 42, opts, &cancel, |c| {
                after_a.extend_from_slice(c);
                Ok(true)
            })
            .expect("after_a");
        let mut fresh_b = Vec::new();
        synth_b
            .synthesize(sentinel, 1.0, 1.0, 42, opts, &cancel, |c| {
                fresh_b.extend_from_slice(c);
                Ok(true)
            })
            .expect("fresh_b");
        assert_eq!(after_a.len(), single_pcm.len());
        assert_eq!(after_a.len(), fresh_b.len());
        for (i, (&a, &b)) in after_a.iter().zip(fresh_b.iter()).enumerate() {
            assert_eq!(a.to_bits(), single_pcm[i].to_bits(), "after cancel at {i}");
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "request leakage at sample {i}: {a} vs {b}"
            );
        }

        // 3. Multi-sentence chunk-schedule parity (`default_balanced` vs `low_latency` <= 5e-6).
        let mut multi_low = Vec::new();
        synth_low
            .synthesize(multi, 1.0, 1.0, 77, opts, &cancel, |c| {
                multi_low.extend_from_slice(c);
                Ok(true)
            })
            .expect("synth multi low");
        assert_eq!(
            multi_bal.len(),
            multi_low.len(),
            "multi-sentence schedule length mismatch: {} vs {}",
            multi_bal.len(),
            multi_low.len()
        );
        let max_err = multi_bal
            .iter()
            .zip(multi_low.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= 5e-6,
            "multi-sentence schedule parity exceeded 5e-6: {max_err}"
        );

        // 4. Speed & pitch control composition (native + Sonic residual) stays finite & monotonic.
        let mut prev_len = usize::MAX;
        for &(sp, pi) in &[
            (0.5_f32, 0.85_f32),
            (1.0, 1.0),
            (1.5, 1.0),
            (1.55, 1.0),
            (1.6, 1.25),
            (2.5, 1.0),
            (3.5, 1.0),
        ] {
            let mut out = Vec::new();
            synth_a
                .synthesize(multi, sp, pi, 42, opts, &cancel, |c| {
                    out.extend_from_slice(c);
                    Ok(true)
                })
                .expect("control matrix");
            assert!(out.len() > 2000, "unexpectedly short output at speed={sp}");
            assert!(out.iter().all(|v| v.is_finite()));
            assert!(
                out.len() < prev_len,
                "duration did not shrink monotonically at speed={sp}: {} >= {prev_len}",
                out.len()
            );
            prev_len = out.len();
        }

        // 5. Silent opening span (`---\n`) must NOT bypass the 150 UTF-16 first-audio cap.
        let long_350 = format!(
            "{} {}",
            "alpha beta gamma delta epsilon".repeat(5),
            "omega theta sigma lambda kappa".repeat(5)
        );
        let prefixed_silent = format!("---\n{long_350}");
        let mut first_with_prefix = Vec::new();
        synth_a
            .synthesize(&prefixed_silent, 1.0, 1.0, 42, opts, &cancel, |c| {
                first_with_prefix.extend_from_slice(c);
                Ok(false)
            })
            .expect("silent prefix");
        let mut first_plain = Vec::new();
        synth_b
            .synthesize(&long_350, 1.0, 1.0, 42, opts, &cancel, |c| {
                first_plain.extend_from_slice(c);
                Ok(false)
            })
            .expect("plain long");
        assert_eq!(
            first_with_prefix.len(),
            first_plain.len(),
            "silent opening span bypassed first-audio cap"
        );
        for (i, (&a, &b)) in first_with_prefix.iter().zip(first_plain.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "silent prefix mismatch at {i}");
        }

        // 6. Frontend limit-signal fallback covers all three per-call budgets.
        let warn_tail = format!("Ready.\n{}finished", "⚠".repeat(150));
        let warn_only = format!("Ready.\n{}", "⚠".repeat(150));
        let n_warn_tail = synth_a
            .synthesize(&warn_tail, 1.0, 1.0, 42, opts, &cancel, |_| Ok(true))
            .expect("warn_tail");
        let n_warn_only = synth_a
            .synthesize(&warn_only, 1.0, 1.0, 42, opts, &cancel, |_| Ok(true))
            .expect("warn_only");
        assert!(
            n_warn_tail > n_warn_only + 8_000,
            "trailing `finished` was dropped after 150x `⚠` ({n_warn_tail} vs {n_warn_only})"
        );

        let oov_names = [
            "Zorblaxton",
            "Quixorberg",
            "Veltrixton",
            "Bramfordia",
            "Krelvinson",
            "Daxilonius",
            "Fornaxwell",
            "Glimvorian",
            "Hextraline",
            "Jovarikson",
            "Kandorvian",
            "Lumivexian",
            "Mordakston",
            "Nyxoravell",
            "Orvianholm",
            "Praxelmont",
            "Quorimvale",
            "Ralvornia",
            "Sylphixton",
            "Tralokford",
            "Ulvrenhall",
            "Vexorndale",
        ];
        let oov_line = oov_names.join(" ");
        assert!(
            oov_line.encode_utf16().count() > MAX_FIRST_PHRASE_UTF16
                && oov_line.encode_utf16().count() <= MAX_CONTINUATION_PHRASE_UTF16
        );
        let mut g2p_cache = G2pCache::new();
        let (_, hit_g2p) = VoiceSynthesizerV8::encode_phrase_ids(
            &mut synth_a.frontend,
            synth_a.tokenizer,
            &oov_line,
            &mut g2p_cache,
        )
        .expect("oov_line");
        assert!(hit_g2p, "22 OOV names in one span must report hit_limit");
        let (p1, rem1) =
            take_next_phrase_piece(&oov_line, MAX_FIRST_PHRASE_UTF16, PhraseBoundary::End)
                .expect("split oov p1");
        let (_, hit_p1) = VoiceSynthesizerV8::encode_phrase_ids(
            &mut synth_a.frontend,
            synth_a.tokenizer,
            p1.text,
            &mut g2p_cache,
        )
        .expect("oov p1");
        let (_, hit_p2) = VoiceSynthesizerV8::encode_phrase_ids(
            &mut synth_a.frontend,
            synth_a.tokenizer,
            rem1.trim(),
            &mut g2p_cache,
        )
        .expect("oov p2");
        assert!(
            !hit_p1 && !hit_p2,
            "resplit 150-unit pieces must preserve G2P for all 22 names"
        );

        let emoji_group = "❗❕".repeat(16);
        let dense_body = std::iter::repeat_n(emoji_group.as_str(), 10)
            .collect::<Vec<_>>()
            .join(" ");
        let dense_continuation = format!("{dense_body} finished");
        let (_, hit_dense) = VoiceSynthesizerV8::encode_phrase_ids(
            &mut synth_a.frontend,
            synth_a.tokenizer,
            &dense_continuation,
            &mut g2p_cache,
        )
        .expect("phonemize dense continuation");
        assert!(hit_dense, "dense emoji continuation must report hit_limit");
        let mut drem = dense_continuation.as_str();
        let mut last_piece = "";
        while let Some((sp, nxt)) =
            take_next_phrase_piece(drem, MAX_FIRST_PHRASE_UTF16, PhraseBoundary::End)
        {
            last_piece = sp.text;
            drem = nxt;
        }
        let (last_ids, last_hit) = VoiceSynthesizerV8::encode_phrase_ids(
            &mut synth_a.frontend,
            synth_a.tokenizer,
            last_piece,
            &mut g2p_cache,
        )
        .expect("phonemize last resplit piece");
        assert!(
            !last_hit,
            "final resplit piece must fit below all frontend caps"
        );
        let finished_ids = synth_a.text_to_phone_ids("finished").expect("finished ids");
        assert!(
            last_ids.ends_with(&finished_ids),
            "trailing word `finished` must survive resplit in final chunk"
        );

        // 7. End-to-end markdown-link regressions.
        let synth_text = |s: &mut VoiceSynthesizerV8, t: &str| -> Vec<f32> {
            let mut out = Vec::new();
            s.synthesize(t, 1.0, 1.0, 42, opts, &cancel, |c| {
                out.extend_from_slice(c);
                Ok(true)
            })
            .expect("synth regression");
            out
        };
        let dense_label_with_go = format!("[{}go](https://example.com)", "≤≥".repeat(7));
        let dense_label_no_go = format!("[{}](https://example.com)", "≤≥".repeat(7));
        let unwrapped_with_go = format!("{}go", "≤≥".repeat(7));
        let pcm_wrapped_go = synth_text(&mut synth_a, &dense_label_with_go);
        let pcm_unwrapped_go = synth_text(&mut synth_a, &unwrapped_with_go);
        let pcm_wrapped_no_go = synth_text(&mut synth_a, &dense_label_no_go);
        assert_eq!(pcm_wrapped_go, pcm_unwrapped_go);
        assert_ne!(pcm_wrapped_go, pcm_wrapped_no_go);

        let long_link = format!("[Open](https://example.org/{})", "a".repeat(150));
        let zav17 = std::iter::repeat_n("zav", 17).collect::<Vec<_>>().join(" ");
        let link_cont = format!("Ready.\n{long_link} {zav17}");
        let plain_cont = format!("Ready.\nOpen {zav17}");
        assert_eq!(
            synth_text(&mut synth_a, &link_cont),
            synth_text(&mut synth_a, &plain_cont)
        );

        let adj_link = "See [version][](https://example.org)(draft).";
        let pcm_adj = synth_text(&mut synth_a, adj_link);
        let pcm_ver_only = synth_text(&mut synth_a, "See version.");
        let pcm_ver_draft = synth_text(&mut synth_a, "See version (draft).");
        assert_ne!(pcm_adj, pcm_ver_only);
        assert_eq!(pcm_adj, pcm_ver_draft);
        assert_eq!(
            synth_text(&mut synth_a, "[Ready?](https://example.org) Continue."),
            synth_text(&mut synth_a, "Ready? Continue.")
        );

        // 8. Word-range markers: bit-exact PCM parity vs `synthesize`, exact original substrings,
        //    monotonic frames within emitted chunks across native speed/pitch and Sonic extremes.
        let prices = concat!(
            "$1,234.56 $2,345.67 $3,456.78 $4,567.89 ",
            "$5,678.90 $6,789.01 $7,890.12 $8,901.23"
        );
        let marker_cases = [
            (prices, 3.0_f32, 1.0_f32),
            (
                "Open [Help](https://example.org/a(b)c). Hello,world! 🔔cafe\u{0301} on Nov. 24, 2026 at 9:42 AM. Ready?",
                1.0_f32,
                1.0_f32,
            ),
            (
                "First sentence ends here.\n\nSecond paragraph follows!",
                1.37_f32,
                1.25_f32,
            ),
            (
                "Sonic fast speed test with two sentences. Done!",
                3.0_f32,
                1.0_f32,
            ),
            ("Slow Sonic test.", 0.25_f32, 1.0_f32),
            ("Hi there.", 0.1_f32, 0.25_f32),
        ];
        for (prompt, sp, pi) in marker_cases {
            let mut ref_pcm = Vec::new();
            synth_a
                .synthesize(prompt, sp, pi, 42, opts, &cancel, |c| {
                    ref_pcm.extend_from_slice(c);
                    Ok(true)
                })
                .expect("ref synth");
            let mut marked_pcm = Vec::new();
            let mut all_markers = Vec::new();
            let mut cursor = 0_u64;
            synth_a
                .synthesize_with_markers(prompt, sp, pi, 42, opts, &cancel, |c, ms| {
                    let end = cursor + c.len() as u64;
                    for &m in ms {
                        if !c.is_empty() {
                            assert!(
                                m.frame >= cursor && m.frame < end,
                                "marker frame {} outside chunk [{cursor}, {end})",
                                m.frame
                            );
                        }
                        all_markers.push(m);
                    }
                    marked_pcm.extend_from_slice(c);
                    cursor = end;
                    Ok(true)
                })
                .expect("marked synth");
            assert_eq!(
                marked_pcm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_pcm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "synthesize_with_markers must be bit-exact vs synthesize ({prompt}, sp={sp}, pi={pi})"
            );
            assert_ne!(all_markers, [] as [WordMarker; 0]);
            let mut prev_frame = 0_u64;
            let mut prev_start = 0_usize;
            for (idx, m) in all_markers.iter().enumerate() {
                assert!(m.frame < marked_pcm.len() as u64);
                assert!(m.byte_start < m.byte_end && m.byte_end <= prompt.len());
                assert!(prompt.is_char_boundary(m.byte_start));
                assert!(prompt.is_char_boundary(m.byte_end));
                let slice = &prompt[m.byte_start..m.byte_end];
                assert_ne!(slice.trim(), "");
                if idx > 0 {
                    assert!(m.frame >= prev_frame, "non-monotonic frame: {all_markers:?}");
                    assert!(
                        m.byte_start >= prev_start,
                        "non-monotonic byte_start: {all_markers:?}"
                    );
                }
                prev_frame = m.frame;
                prev_start = m.byte_start;
            }
            if prompt == prices {
                assert!(
                    all_markers
                        .iter()
                        .map(|m| &prompt[m.byte_start..m.byte_end])
                        .eq(prices.split_whitespace())
                );
            }
            if prompt.contains("Nov. 24, 2026") {
                let toks: Vec<&str> = all_markers
                    .iter()
                    .map(|m| &prompt[m.byte_start..m.byte_end])
                    .collect();
                assert!(toks.contains(&"Open"), "expected Open in {toks:?}");
                assert!(toks.contains(&"Help"), "expected Help in {toks:?}");
                assert!(
                    toks.iter()
                        .all(|t| !t.contains("example.org") && !t.contains("](")),
                    "markdown URL seam leaked into markers: {toks:?}"
                );
                assert!(toks.contains(&"Hello"), "expected Hello in {toks:?}");
                assert!(toks.contains(&"world"), "expected world in {toks:?}");
                assert!(toks.contains(&"🔔"), "expected bell emoji in {toks:?}");
                assert!(
                    toks.contains(&"cafe\u{0301}"),
                    "expected cafe+combining acute in {toks:?}"
                );
                assert!(toks.contains(&"Nov."), "expected Nov. in {toks:?}");
                assert!(toks.contains(&"9:42"), "expected 9:42 in {toks:?}");
                assert!(toks.contains(&"AM."), "expected AM. in {toks:?}");
                assert!(toks.contains(&"Ready?"), "expected Ready? in {toks:?}");
            }
        }

        // 9. Markdown seam + Sonic chunk-schedule invariance regressions.
        let adj_utf8 = "[é](https://a.example)[a](https://b.example)";
        let (adj_utf8_stripped, adj_utf8_map) = strip_markdown_links_mapped(adj_utf8);
        assert_eq!(adj_utf8_stripped.as_ref(), "é a");
        let (gap_s, gap_e) = adj_utf8_map.map_byte_range(2, 3);
        assert!(gap_s == gap_e && adj_utf8.is_char_boundary(gap_s));
        let (empty_s, empty_e) = adj_utf8_map.map_byte_range(2, 2);
        assert!(empty_s == empty_e && adj_utf8.is_char_boundary(empty_s));
        let zw_links = format!(
            "[help](https://a.example){}[center](https://b.example)",
            "[\u{200B}](https://z.example)".repeat(256)
        );
        let (zw_stripped, _) = strip_markdown_links_mapped(&zw_links);
        assert!(zw_stripped.ends_with(" center"));

        let seam_cases: [(&str, &[&str]); 14] = [
            ("Press [OK](https://example.org)!!!", &["Press", "OK"]),
            ("Press [OK](https://a.example)\u{200B}!!!", &["Press", "OK"]),
            ("9:42 [AM](https://a.example)!!!", &["9:42", "AM"]),
            (
                "[Help](https://a.example)[Center](https://b.example)",
                &["Help", "Center"],
            ),
            (
                "[help](https://a.example)[center](https://b.example)",
                &["help", "center"],
            ),
            (
                "[help](https://a.example)\u{200B}[center](https://b.example)",
                &["help", "center"],
            ),
            (
                "[help](https://a.example)\u{200E}[center](https://b.example)",
                &["help", "center"],
            ),
            (
                "[help](https://a.example)\u{0301}[center](https://b.example)",
                &["help", "center"],
            ),
            (
                "[help](https://a.example)\u{0085}[center](https://b.example)",
                &["help", "center"],
            ),
            (
                "[help](https://a.example)\u{007F}[center](https://b.example)",
                &["help", "center"],
            ),
            (
                "[25](https://a.example)[GB](https://b.example)",
                &["25", "GB"],
            ),
            (
                "[25](https://a.example)\u{200B}[GB](https://b.example)",
                &["25", "GB"],
            ),
            (
                "[25](https://a.example)\u{2066}[GB](https://b.example)",
                &["25", "GB"],
            ),
            (
                "[25](https://a.example)\u{0085}[GB](https://b.example)",
                &["25", "GB"],
            ),
        ];
        for (prompt, expected) in seam_cases {
            let mut ref_pcm = Vec::new();
            synth_a
                .synthesize(prompt, 1.0, 1.0, 42, opts, &cancel, |c| {
                    ref_pcm.extend_from_slice(c);
                    Ok(true)
                })
                .expect("seam ref synth");
            let mut marked_pcm = Vec::new();
            let mut toks: Vec<&str> = Vec::new();
            synth_a
                .synthesize_with_markers(prompt, 1.0, 1.0, 42, opts, &cancel, |c, ms| {
                    marked_pcm.extend_from_slice(c);
                    for m in ms {
                        toks.push(&prompt[m.byte_start..m.byte_end]);
                    }
                    Ok(true)
                })
                .expect("seam synth");
            assert_eq!(
                marked_pcm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_pcm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "PCM mismatch for `{prompt}`"
            );
            assert_eq!(toks, expected, "unexpected markers for `{prompt}`");
        }

        // Explicit pauses and implied-period trimming must preserve source
        // markers, both natively and after Sonic re-times the speech.
        for speed in [1.0, 2.0] {
            let render = |s: &mut VoiceSynthesizerV8, prompt: &str, expected: &[&str]| {
                let mut pcm = Vec::new();
                let mut markers = Vec::new();
                s.synthesize_with_markers(prompt, speed, 1.0, 42, opts, &cancel, |c, ms| {
                    let start = pcm.len() as u64;
                    pcm.extend_from_slice(c);
                    assert!(
                        ms.iter()
                            .all(|m| (start..pcm.len() as u64).contains(&m.frame))
                    );
                    markers.extend_from_slice(ms);
                    Ok(true)
                })
                .unwrap();
                assert_eq!(
                    markers
                        .iter()
                        .map(|m| &prompt[m.byte_start..m.byte_end])
                        .collect::<Vec<_>>(),
                    expected
                );
                (pcm, markers)
            };
            for (prompt, expected) in [
                (
                    "Open [App Store](url) now",
                    &["Open", "App", "Store", "now"][..],
                ),
                (sentinel, &["Settings…", "blue."][..]),
            ] {
                let (pcm, markers) = render(&mut synth_a, prompt, expected);
                let (low_pcm, low_markers) = render(&mut synth_low, prompt, expected);
                assert_eq!(markers, low_markers);
                assert_eq!(pcm, low_pcm);
            }
        }

        let sonic_inv_prompt = "Hi, world, this is a test.";
        for (speed, pitch) in [(0.1, 0.25), (1.55, 1.0), (3.0, 1.0), (6.0, 1.0)] {
            let render = |s: &mut VoiceSynthesizerV8| {
                let mut pcm = Vec::new();
                let mut markers = Vec::new();
                s.synthesize_with_markers(
                    sonic_inv_prompt,
                    speed,
                    pitch,
                    42,
                    opts,
                    &cancel,
                    |c, ms| {
                        pcm.extend(c.iter().map(|v| v.to_bits()));
                        markers.extend_from_slice(ms);
                        Ok(true)
                    },
                )
                .expect("Sonic schedule parity");
                (pcm, markers)
            };
            let (bal_pcm, bal_markers) = render(&mut synth_a);
            let (low_pcm, low_markers) = render(&mut synth_low);
            assert_eq!(bal_pcm, low_pcm, "Sonic PCM changed at {speed}x");
            assert_eq!(
                bal_markers, low_markers,
                "Sonic markers changed at {speed}x"
            );
        }
    }
}
