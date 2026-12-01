//! Changes native-rate mono PCM speed and pitch with the accepted Sonic policy.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "the accepted Java Sonic arithmetic requires these exact numeric promotions"
)]

// This file contains RuneVox changes to the AndroidX Media3 Sonic algorithm
// (ported from Java to safe Rust mono-float streaming for 22,050 Hz and 44,100 Hz).
//
// Copyright (C) 2017 The Android Open Source Project
// Copyright (C) 2010 Bill Cox, Sonic Library
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::collections::VecDeque;
use std::error::Error;
use std::fmt::{self, Display, Formatter};

const DEFAULT_SAMPLE_RATE_HZ: usize = 22_050;
const MIN_SAMPLE_RATE_HZ: usize = 8_000;
const MAX_SAMPLE_RATE_HZ: usize = 96_000;
const MINIMUM_PITCH_HZ: usize = 65;
const MAXIMUM_PITCH_HZ: usize = 400;
const AMDF_FREQUENCY_HZ: usize = 4_000;
const CLOSE_THRESHOLD: f32 = 0.0001;
const MINIMUM_SPEEDUP_RATE: f64 = 1.00001_f32 as f64;
const MINIMUM_SLOWDOWN_RATE: f64 = 0.99999_f32 as f64;

/// Streams model-rate mono float PCM through independent speed and pitch changes.
pub struct SonicProcessor {
    sample_rate_hz: usize,
    speed: f32,
    pitch: f32,
    min_period: usize,
    max_period: usize,
    max_required_frame_count: usize,
    input: Vec<f32>,
    output: Vec<f32>,
    pitch_buffer: Vec<f32>,
    downsample: Vec<f32>,
    input_frame_count: usize,
    output_frame_count: usize,
    pitch_frame_count: usize,
    old_rate_position: usize,
    new_rate_position: usize,
    remaining_input_to_copy_frame_count: usize,
    previous_period: usize,
    accumulated_speed_adjustment_error: f64,
    min_diff: f64,
    max_diff: f64,
    previous_min_diff: f64,
    total_input_frames: u64,
    total_input_removed_frames: u64,
    total_speed_out_frames: u64,
    total_pitch_removed_frames: u64,
    total_output_frames: u64,
    last_resolved_spd_frame: u64,
    pending_in_markers: VecDeque<(u64, u32)>,
    pending_rate_markers: VecDeque<(u64, u32)>,
    ready_out_markers: VecDeque<(u64, u32)>,
}

impl SonicProcessor {
    /// Creates a reusable 22,050 Hz processor configured for unmodified output.
    #[must_use]
    pub fn new() -> Self {
        Self::new_unchecked(DEFAULT_SAMPLE_RATE_HZ)
    }

    /// Creates a reusable processor configured for `sample_rate_hz` (e.g. `22_050` or `44_100`).
    ///
    /// # Errors
    ///
    /// Returns an error if `sample_rate_hz` is outside `8_000..=96_000`.
    pub fn with_sample_rate(sample_rate_hz: usize) -> Result<Self, SonicError> {
        if !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sample_rate_hz) {
            return Err(SonicError(format!(
                "sample_rate_hz {sample_rate_hz} must be in {MIN_SAMPLE_RATE_HZ}..={MAX_SAMPLE_RATE_HZ}"
            )));
        }
        Ok(Self::new_unchecked(sample_rate_hz))
    }

    fn new_unchecked(sample_rate_hz: usize) -> Self {
        let min_period = sample_rate_hz / MAXIMUM_PITCH_HZ;
        let max_period = sample_rate_hz / MINIMUM_PITCH_HZ;
        let max_required_frame_count = 2 * max_period;
        Self {
            sample_rate_hz,
            speed: 1.0,
            pitch: 1.0,
            min_period,
            max_period,
            max_required_frame_count,
            input: vec![0.0; max_required_frame_count],
            output: vec![0.0; max_required_frame_count],
            pitch_buffer: vec![0.0; max_required_frame_count],
            downsample: vec![0.0; max_required_frame_count],
            input_frame_count: 0,
            output_frame_count: 0,
            pitch_frame_count: 0,
            old_rate_position: 0,
            new_rate_position: 0,
            remaining_input_to_copy_frame_count: 0,
            previous_period: 0,
            accumulated_speed_adjustment_error: 0.0,
            min_diff: 0.0,
            max_diff: 0.0,
            previous_min_diff: 0.0,
            total_input_frames: 0,
            total_input_removed_frames: 0,
            total_speed_out_frames: 0,
            total_pitch_removed_frames: 0,
            total_output_frames: 0,
            last_resolved_spd_frame: 0,
            pending_in_markers: VecDeque::new(),
            pending_rate_markers: VecDeque::new(),
            ready_out_markers: VecDeque::new(),
        }
    }

    /// Returns the immutable sample rate (in Hz) this processor was configured for.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> usize {
        self.sample_rate_hz
    }

    /// Configures one independent speed and pitch transform and clears stream state.
    ///
    /// Returns whether either transform differs materially from unity.
    ///
    /// # Errors
    ///
    /// Returns an error unless both factors are finite and positive.
    pub fn configure(&mut self, speed: f32, pitch: f32) -> Result<bool, SonicError> {
        validate_factor("speed", speed)?;
        validate_factor("pitch", pitch)?;
        self.speed = speed;
        self.pitch = pitch;
        self.flush();
        Ok((speed - 1.0).abs() >= CLOSE_THRESHOLD || (pitch - 1.0).abs() >= CLOSE_THRESHOLD)
    }

    /// Queues consecutive mono float samples and generates all currently available output.
    pub fn queue_input(&mut self, samples: &[f32]) {
        ensure_additional_frames(&mut self.input, self.input_frame_count, samples.len());
        let end = self.input_frame_count + samples.len();
        self.input[self.input_frame_count..end].copy_from_slice(samples);
        self.input_frame_count = end;
        self.total_input_frames = self.total_input_frames.saturating_add(samples.len() as u64);
        self.process_stream_input();
    }

    /// Flushes the remaining input without adding delay to the returned stream.
    ///
    /// # Panics
    ///
    /// Panics if internal frame counts exceed addressable memory or violate a
    /// streaming invariant.
    pub fn queue_end_of_stream(&mut self) {
        let remaining_frame_count = self.input_frame_count;
        let speed = f64::from(self.speed / self.pitch);
        let rate = f64::from(self.pitch);
        let adjusted_remaining_frames =
            remaining_frame_count as i64 - self.remaining_input_to_copy_frame_count as i64;
        let expected_additional = (adjusted_remaining_frames as f64 / speed
            + self.remaining_input_to_copy_frame_count as f64
            + self.accumulated_speed_adjustment_error
            + self.pitch_frame_count as f64)
            / rate
            + 0.5;
        let expected_output_frames = self.output_frame_count as i64 + expected_additional as i64;
        self.accumulated_speed_adjustment_error = 0.0;

        ensure_additional_frames(
            &mut self.input,
            self.input_frame_count,
            remaining_frame_count + 2 * self.max_required_frame_count,
        );
        let silence_start = remaining_frame_count;
        let silence_end = silence_start + 2 * self.max_required_frame_count;
        self.input[silence_start..silence_end].fill(0.0);
        self.input_frame_count += 2 * self.max_required_frame_count;
        self.process_stream_input();
        self.output_frame_count = self
            .output_frame_count
            .min(usize::try_from(expected_output_frames.max(0)).expect("nonnegative frame count"));
        let eos_total_out = self
            .total_output_frames
            .saturating_add(self.output_frame_count as u64);
        let clamp_frame = eos_total_out.saturating_sub(1);
        for (out_frame, _) in &mut self.ready_out_markers {
            if eos_total_out > 0 && *out_frame >= eos_total_out {
                *out_frame = clamp_frame;
            }
        }
        while let Some((_, tag)) = self.pending_rate_markers.pop_front() {
            self.ready_out_markers.push_back((clamp_frame, tag));
        }
        while let Some((_, tag)) = self.pending_in_markers.pop_front() {
            self.ready_out_markers.push_back((clamp_frame, tag));
        }
        self.input_frame_count = 0;
        self.remaining_input_to_copy_frame_count = 0;
        self.pitch_frame_count = 0;
    }

    /// Registers one monotonic input-sample marker `(input_frame, tag)` to be resolved to its
    /// exact chunk-schedule-invariant output frame as Sonic processes that input sample.
    pub fn queue_marker(&mut self, input_frame: u64, tag: u32) {
        self.pending_in_markers.push_back((input_frame, tag));
    }

    /// Drains all resolved `(output_frame, tag)` markers whose output frames have been generated.
    pub fn drain_ready_markers(&mut self, out: &mut Vec<(u64, u32)>) {
        out.extend(self.ready_out_markers.drain(..));
    }

    /// Returns whether generated output is ready to drain.
    #[must_use]
    pub const fn has_output(&self) -> bool {
        self.output_frame_count != 0
    }

    /// Drains every generated output sample without copying it.
    pub fn take_output(&mut self) -> &[f32] {
        let frame_count = self.output_frame_count;
        self.output_frame_count = 0;
        self.total_output_frames = self.total_output_frames.saturating_add(frame_count as u64);
        &self.output[..frame_count]
    }

    /// Returns total output frames produced (drained plus buffered) since the last `configure`/`flush`.
    #[must_use]
    pub const fn total_output_produced_frames(&self) -> u64 {
        self.total_output_frames
            .saturating_add(self.output_frame_count as u64)
    }

    /// Clears stream state while retaining every allocated buffer.
    pub fn flush(&mut self) {
        self.input_frame_count = 0;
        self.output_frame_count = 0;
        self.pitch_frame_count = 0;
        self.old_rate_position = 0;
        self.new_rate_position = 0;
        self.remaining_input_to_copy_frame_count = 0;
        self.previous_period = 0;
        self.accumulated_speed_adjustment_error = 0.0;
        self.previous_min_diff = 0.0;
        self.min_diff = 0.0;
        self.max_diff = 0.0;
        self.total_input_frames = 0;
        self.total_input_removed_frames = 0;
        self.total_speed_out_frames = 0;
        self.total_pitch_removed_frames = 0;
        self.total_output_frames = 0;
        self.last_resolved_spd_frame = 0;
        self.pending_in_markers.clear();
        self.pending_rate_markers.clear();
        self.ready_out_markers.clear();
    }

    fn push_resolved_speed_marker(&mut self, spd_pos: u64, tag: u32) {
        let mono = spd_pos.max(self.last_resolved_spd_frame);
        self.last_resolved_spd_frame = mono;
        if self.pitch == 1.0 {
            self.ready_out_markers.push_back((mono, tag));
        } else {
            self.pending_rate_markers.push_back((mono, tag));
        }
    }

    fn resolve_in_markers(&mut self, in_start: u64, in_end: u64, spd_start: u64, spd_end: u64) {
        if self.pending_in_markers.is_empty() {
            return;
        }
        let span_in = in_end.saturating_sub(in_start);
        let span_spd = spd_end.saturating_sub(spd_start);
        while let Some(&(in_pos, tag)) = self.pending_in_markers.front() {
            if in_pos >= in_end {
                break;
            }
            self.pending_in_markers.pop_front();
            let spd_pos = if span_in > 0 && span_spd > 0 {
                let rel = in_pos.saturating_sub(in_start).min(span_in - 1);
                spd_start.saturating_add(rel.saturating_mul(span_spd) / span_in)
            } else {
                spd_start
            };
            self.push_resolved_speed_marker(spd_pos, tag);
        }
    }

    /// Maps pending input markers through a `skip_pitch_period` overlap-add mixing
    /// `[in_start .. in_start + new_n)` (ramping down) with `[in_start + period .. in_start + period + new_n)`
    /// (ramping up), so an onset in either half or the skipped gap resolves to the exact first
    /// speed-stage frame where it contributes audibly.
    fn resolve_skip_markers(
        &mut self,
        in_start: u64,
        period: u64,
        new_frame_count: u64,
        spd_start: u64,
    ) {
        if self.pending_in_markers.is_empty() {
            return;
        }
        let in_end = in_start
            .saturating_add(period)
            .saturating_add(new_frame_count);
        let max_off = new_frame_count.saturating_sub(1);
        while let Some(&(in_pos, tag)) = self.pending_in_markers.front() {
            if in_pos >= in_end {
                break;
            }
            self.pending_in_markers.pop_front();
            let offset = if new_frame_count == 0 || in_pos <= in_start {
                0
            } else if in_pos <= in_start.saturating_add(period) {
                // Any onset at or before `in_start + period` is already present at
                // `in_start + period + 1`, which enters `overlap_add` via the ramp-up branch at
                // `offset = 1` (or `0` when `new_frame_count == 1`).
                1_u64.min(max_off)
            } else {
                in_pos
                    .saturating_sub(in_start.saturating_add(period))
                    .min(max_off)
            };
            self.push_resolved_speed_marker(spd_start.saturating_add(offset), tag);
        }
    }

    /// Copies pending input frames directly to the output buffer.
    fn copy_to_output(&mut self, position: usize, frame_count: usize) {
        let in_start = self
            .total_input_removed_frames
            .saturating_add(position as u64);
        let in_end = in_start.saturating_add(frame_count as u64);
        let spd_start = self.total_speed_out_frames;
        let spd_end = spd_start.saturating_add(frame_count as u64);
        self.resolve_in_markers(in_start, in_end, spd_start, spd_end);
        self.total_speed_out_frames = spd_end;
        ensure_additional_frames(&mut self.output, self.output_frame_count, frame_count);
        let output_start = self.output_frame_count;
        self.output[output_start..output_start + frame_count]
            .copy_from_slice(&self.input[position..position + frame_count]);
        self.output_frame_count += frame_count;
    }

    /// Copies the next bounded portion of a pending unchanged input range.
    fn copy_input_to_output(&mut self, position: usize) -> usize {
        let frame_count = self
            .max_required_frame_count
            .min(self.remaining_input_to_copy_frame_count);
        self.copy_to_output(position, frame_count);
        self.remaining_input_to_copy_frame_count -= frame_count;
        frame_count
    }

    /// Finds the best pitch period at one pending input position.
    fn find_pitch_period(&mut self, position: usize) -> usize {
        let skip = (self.sample_rate_hz / AMDF_FREQUENCY_HZ).max(1);
        self.downsample_input(position, skip);
        let mut period = self.find_pitch_period_in_range(
            true,
            0,
            self.min_period / skip,
            self.max_period / skip,
        ) * skip;
        if skip != 1 {
            let min_period = period.saturating_sub(skip * 4).max(self.min_period);
            let max_period = (period + skip * 4).min(self.max_period);
            period = self.find_pitch_period_in_range(false, position, min_period, max_period);
        }
        let selected = if self.is_previous_period_better() {
            self.previous_period
        } else {
            period
        };
        self.previous_min_diff = self.min_diff;
        self.previous_period = period;
        selected
    }

    /// Resamples output generated after the supplied original frame count.
    fn adjust_rate(&mut self, rate: f32, original_output_frame_count: usize) {
        if self.output_frame_count == original_output_frame_count {
            return;
        }
        let mut new_sample_rate = (self.sample_rate_hz as f32 / rate) as usize;
        let mut old_sample_rate = self.sample_rate_hz;
        while new_sample_rate != 0
            && old_sample_rate != 0
            && new_sample_rate.is_multiple_of(2)
            && old_sample_rate.is_multiple_of(2)
        {
            new_sample_rate /= 2;
            old_sample_rate /= 2;
        }
        let old_rate_u64 = old_sample_rate as u64;
        let new_rate_u64 = new_sample_rate as u64;
        self.move_new_samples_to_pitch_buffer(original_output_frame_count);
        for position in 0..self.pitch_frame_count.saturating_sub(1) {
            let abs_spd = self
                .total_pitch_removed_frames
                .saturating_add(position as u64);
            while (self.old_rate_position as u64 + 1) * new_rate_u64
                > (self.new_rate_position as u64) * old_rate_u64
            {
                ensure_additional_frames(&mut self.output, self.output_frame_count, 1);
                if !self.pending_rate_markers.is_empty() {
                    let out_frame = self
                        .total_output_frames
                        .saturating_add(self.output_frame_count as u64);
                    let sample_position = (self.new_rate_position as u64) * old_rate_u64;
                    let left_position = (self.old_rate_position as u64) * new_rate_u64;
                    let max_read_spd = if sample_position > left_position {
                        abs_spd.saturating_add(1)
                    } else {
                        abs_spd
                    };
                    while let Some(&(spd_pos, tag)) = self.pending_rate_markers.front() {
                        if spd_pos > max_read_spd {
                            break;
                        }
                        self.pending_rate_markers.pop_front();
                        self.ready_out_markers.push_back((out_frame, tag));
                    }
                }
                self.interpolate_frame(position, old_sample_rate, new_sample_rate);
                self.new_rate_position += 1;
                self.output_frame_count += 1;
            }
            self.old_rate_position += 1;
            if self.old_rate_position == old_sample_rate {
                self.old_rate_position = 0;
                assert_eq!(self.new_rate_position, new_sample_rate);
                self.new_rate_position = 0;
            }
        }
        let removed = self.pitch_frame_count.saturating_sub(1);
        self.remove_pitch_frames(removed);
        self.total_pitch_removed_frames = self
            .total_pitch_removed_frames
            .saturating_add(removed as u64);
    }

    /// Moves newly generated output into the persistent resampling buffer.
    fn move_new_samples_to_pitch_buffer(&mut self, original_output_frame_count: usize) {
        let frame_count = self.output_frame_count - original_output_frame_count;
        ensure_additional_frames(&mut self.pitch_buffer, self.pitch_frame_count, frame_count);
        self.pitch_buffer[self.pitch_frame_count..self.pitch_frame_count + frame_count]
            .copy_from_slice(&self.output[original_output_frame_count..self.output_frame_count]);
        self.output_frame_count = original_output_frame_count;
        self.pitch_frame_count += frame_count;
    }

    /// Removes consumed frames from the persistent resampling buffer.
    fn remove_pitch_frames(&mut self, frame_count: usize) {
        if frame_count == 0 {
            return;
        }
        self.pitch_buffer
            .copy_within(frame_count..self.pitch_frame_count, 0);
        self.pitch_frame_count -= frame_count;
    }

    /// Skips one detected pitch period for a speed-up operation.
    fn skip_pitch_period(&mut self, position: usize, speed: f64, period: usize) -> usize {
        let new_frame_count = if speed >= 2.0 {
            let expected = period as f64 / (speed - 1.0) + self.accumulated_speed_adjustment_error;
            let rounded = java_round(expected).max(0);
            self.accumulated_speed_adjustment_error = expected - rounded as f64;
            usize::try_from(rounded).expect("Sonic frame count must be nonnegative")
        } else {
            let expected = period as f64 * (2.0 - speed) / (speed - 1.0)
                + self.accumulated_speed_adjustment_error;
            let rounded = java_round(expected).max(0);
            self.remaining_input_to_copy_frame_count =
                usize::try_from(rounded).expect("Sonic copy count must be nonnegative");
            self.accumulated_speed_adjustment_error = expected - rounded as f64;
            period
        };
        ensure_additional_frames(&mut self.output, self.output_frame_count, new_frame_count);
        let in_start = self
            .total_input_removed_frames
            .saturating_add(position as u64);
        let spd_start = self.total_speed_out_frames;
        let spd_end = spd_start.saturating_add(new_frame_count as u64);
        self.resolve_skip_markers(in_start, period as u64, new_frame_count as u64, spd_start);
        self.total_speed_out_frames = spd_end;
        self.overlap_add(
            new_frame_count,
            self.output_frame_count,
            position,
            position + period,
        );
        self.output_frame_count += new_frame_count;
        new_frame_count
    }

    /// Inserts one detected pitch period for a slow-down operation.
    fn insert_pitch_period(&mut self, position: usize, speed: f64, period: usize) -> usize {
        let new_frame_count = if speed < 0.5 {
            let expected =
                period as f64 * speed / (1.0 - speed) + self.accumulated_speed_adjustment_error;
            let rounded = java_round(expected).max(0);
            self.accumulated_speed_adjustment_error = expected - rounded as f64;
            usize::try_from(rounded).expect("Sonic frame count must be nonnegative")
        } else {
            let expected = period as f64 * (2.0 * speed - 1.0) / (1.0 - speed)
                + self.accumulated_speed_adjustment_error;
            let rounded = java_round(expected).max(0);
            self.remaining_input_to_copy_frame_count =
                usize::try_from(rounded).expect("Sonic copy count must be nonnegative");
            self.accumulated_speed_adjustment_error = expected - rounded as f64;
            period
        };
        ensure_additional_frames(
            &mut self.output,
            self.output_frame_count,
            period + new_frame_count,
        );
        let output_start = self.output_frame_count;
        let in_start = self
            .total_input_removed_frames
            .saturating_add(position as u64);
        let in_end = in_start.saturating_add((period + new_frame_count) as u64);
        let spd_start = self.total_speed_out_frames;
        let spd_end = spd_start.saturating_add((period + new_frame_count) as u64);
        self.resolve_in_markers(in_start, in_end, spd_start, spd_end);
        self.total_speed_out_frames = spd_end;
        self.output[output_start..output_start + period]
            .copy_from_slice(&self.input[position..position + period]);
        self.overlap_add(
            new_frame_count,
            output_start + period,
            position + period,
            position,
        );
        self.output_frame_count += period + new_frame_count;
        new_frame_count
    }

    /// Applies pitch-period insertion or removal to all processable input.
    fn change_speed(&mut self, speed: f64) {
        if self.input_frame_count < self.max_required_frame_count {
            return;
        }
        let frame_count = self.input_frame_count;
        let mut position = 0_usize;
        loop {
            if self.remaining_input_to_copy_frame_count > 0 {
                position += self.copy_input_to_output(position);
            } else {
                let period = self.find_pitch_period(position);
                if speed > 1.0 {
                    position += period + self.skip_pitch_period(position, speed, period);
                } else {
                    position += self.insert_pitch_period(position, speed, period);
                }
            }
            if position + self.max_required_frame_count > frame_count {
                break;
            }
        }
        self.input.copy_within(position..self.input_frame_count, 0);
        self.input_frame_count -= position;
        self.total_input_removed_frames = self
            .total_input_removed_frames
            .saturating_add(position as u64);
    }

    /// Processes every complete buffered pitch window.
    fn process_stream_input(&mut self) {
        let original_output_frame_count = self.output_frame_count;
        let speed = f64::from(self.speed / self.pitch);
        let rate = self.pitch;
        if (MINIMUM_SLOWDOWN_RATE..=MINIMUM_SPEEDUP_RATE).contains(&speed) {
            let count = self.input_frame_count;
            self.copy_to_output(0, count);
            self.input_frame_count = 0;
            self.total_input_removed_frames =
                self.total_input_removed_frames.saturating_add(count as u64);
        } else {
            self.change_speed(speed);
        }
        if rate != 1.0 {
            self.adjust_rate(rate, original_output_frame_count);
        }
    }

    /// Downsamples one maximum pitch window for the AMDF search.
    fn downsample_input(&mut self, position: usize, skip: usize) {
        let frame_count = self.max_required_frame_count / skip;
        for output_index in 0..frame_count {
            let input_start = position + output_index * skip;
            let mut value = 0.0_f64;
            for &sample in &self.input[input_start..input_start + skip] {
                value += f64::from(sample);
            }
            self.downsample[output_index] = (value / skip as f64) as f32;
        }
    }

    /// Finds the lowest average magnitude difference inside one period range.
    fn find_pitch_period_in_range(
        &mut self,
        downsampled: bool,
        position: usize,
        min_period: usize,
        max_period: usize,
    ) -> usize {
        let samples = if downsampled {
            &self.downsample
        } else {
            &self.input
        };
        let mut best_period = 0_usize;
        let mut worst_period = 255_usize;
        let mut min_diff = 1.0_f64;
        let mut max_diff = 0.0_f64;
        for period in min_period..=max_period {
            let mut diff = 0.0_f64;
            for index in 0..period {
                diff += f64::from(
                    (samples[position + index] - samples[position + period + index]).abs(),
                );
            }
            if diff * (best_period as f64) < min_diff * period as f64 {
                min_diff = diff;
                best_period = period;
            }
            if diff * (worst_period as f64) > max_diff * period as f64 {
                max_diff = diff;
                worst_period = period;
            }
        }
        self.min_diff = min_diff / best_period as f64;
        self.max_diff = max_diff / worst_period as f64;
        best_period
    }

    /// Returns whether the previous pitch estimate better handles an abrupt ending.
    fn is_previous_period_better(&self) -> bool {
        if self.min_diff == 0.0 || self.previous_period == 0 {
            return false;
        }
        if self.max_diff > self.min_diff * 3.0 {
            return false;
        }
        self.min_diff * 2.0 > self.previous_min_diff * 3.0
    }

    /// Linearly resamples one pitch-buffer frame into the output buffer.
    fn interpolate_frame(
        &mut self,
        position: usize,
        old_sample_rate: usize,
        new_sample_rate: usize,
    ) {
        let left = self.pitch_buffer[position];
        let right = self.pitch_buffer[position + 1];
        let sample_position = (self.new_rate_position as u64) * (old_sample_rate as u64);
        let left_position = (self.old_rate_position as u64) * (new_sample_rate as u64);
        let right_position = (self.old_rate_position as u64 + 1) * (new_sample_rate as u64);
        let ratio = right_position - sample_position;
        let width = right_position - left_position;
        let left_part = ratio as f32 * left;
        let right_part = (width - ratio) as f32 * right;
        self.output[self.output_frame_count] = (left_part + right_part) / width as f32;
    }

    /// Overlap-adds two input ranges into one output range.
    fn overlap_add(
        &mut self,
        frame_count: usize,
        output_position: usize,
        ramp_down_position: usize,
        ramp_up_position: usize,
    ) {
        for offset in 0..frame_count {
            let down = self.input[ramp_down_position + offset] * (frame_count - offset) as f32;
            let up = self.input[ramp_up_position + offset] * offset as f32;
            self.output[output_position + offset] = (down + up) / frame_count as f32;
        }
    }
}

impl Default for SonicProcessor {
    /// Creates a processor configured for unmodified output.
    fn default() -> Self {
        Self::new()
    }
}

/// Reports an invalid Sonic configuration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SonicError(String);

impl Display for SonicError {
    /// Formats the Sonic configuration error.
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for SonicError {}

/// Validates one positive finite transform factor.
fn validate_factor(name: &str, factor: f32) -> Result<(), SonicError> {
    if !factor.is_finite() || factor <= 0.0 {
        return Err(SonicError(format!("{name} must be finite and positive")));
    }
    Ok(())
}

/// Ensures one mono buffer can hold additional frames after its live prefix.
fn ensure_additional_frames(buffer: &mut Vec<f32>, frame_count: usize, additional: usize) {
    let required = frame_count
        .checked_add(additional)
        .expect("Sonic buffer length must fit usize");
    if required <= buffer.len() {
        return;
    }
    let capacity = buffer
        .len()
        .checked_mul(3)
        .and_then(|length| length.checked_div(2))
        .and_then(|length| length.checked_add(additional))
        .expect("Sonic buffer capacity must fit usize");
    buffer.resize(capacity, 0.0);
}

/// Matches Java `Math.round` for finite Sonic frame estimates (which may be slightly
/// negative when `accumulated_speed_adjustment_error` is negative near `speed == 0.5` or `2.0`).
fn java_round(value: f64) -> i64 {
    assert!(value.is_finite());
    (value + 0.5).floor() as i64
}

#[cfg(test)]
mod tests {
    //! Verifies configuration, passthrough, and deterministic streaming behavior.

    use super::SonicProcessor;

    const ORACLE_CHUNKS: [usize; 5] = [1_536, 49_152, 49_152, 49_152, 6_912];
    const CHECKSUM_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const CHECKSUM_PRIME: u64 = 0x0000_0100_0000_01b3;

    /// Rejects factors that cannot define a finite forward stream.
    #[test]
    fn rejects_invalid_factors() {
        let mut processor = SonicProcessor::new();
        assert!(processor.configure(0.0, 1.0).is_err());
        assert!(processor.configure(1.0, f32::NAN).is_err());
        assert!(processor.configure(f32::INFINITY, 1.0).is_err());
    }

    /// Preserves exact samples when both transform factors are unity.
    #[test]
    fn passes_unmodified_samples_through() {
        let mut processor = SonicProcessor::new();
        assert!(!processor.configure(1.0, 1.0).unwrap());
        let input = [0.0, 0.25, -0.5, 1.0];
        processor.queue_input(&input);
        assert_eq!(processor.take_output(), input);
        processor.queue_end_of_stream();
        assert!(!processor.has_output());
    }

    /// Produces the same stream regardless of accepted input chunking.
    #[test]
    fn keeps_streaming_output_stable() {
        let input = (0..4_096)
            .map(|index| ((index * 73 % 2_047) as f32 - 1_023.0) / 1_024.0)
            .collect::<Vec<_>>();
        let contiguous = process(&input, &[input.len()]);
        let chunked = process(&input, &[1_536, 1_000, input.len() - 2_536]);
        assert_eq!(chunked, contiguous);
    }

    /// Reproduces the frozen Media3 float-stream oracle exactly.
    #[test]
    fn matches_media3_float_streams() {
        let input = create_oracle_input();
        let panels = [
            (0.85, 1.08, 183_411, 1_661, 6, 0x59df_83c4_90f6_2b65),
            (1.25, 1.0, 124_723, 772, 6, 0x4fb8_064e_d5f8_e1dc),
            (0.75, 0.9, 207_873, 1_286, 6, 0xcaf9_5ea7_bcfc_01fd),
            (1.0, 1.2, 155_905, 965, 6, 0x80cf_91dd_b476_50e5),
        ];
        for (speed, pitch, samples, first_samples, chunks, checksum) in panels {
            assert_eq!(
                oracle_identity(&input, speed, pitch),
                (samples, first_samples, chunks, checksum),
            );
        }
    }

    /// Processes one fixed input under an arbitrary chunk schedule.
    fn process(input: &[f32], chunks: &[usize]) -> Vec<f32> {
        let mut processor = SonicProcessor::new();
        assert!(processor.configure(0.85, 1.08).unwrap());
        let mut output = Vec::new();
        let mut start = 0;
        for &length in chunks {
            processor.queue_input(&input[start..start + length]);
            output.extend_from_slice(processor.take_output());
            start += length;
        }
        assert_eq!(start, input.len());
        processor.queue_end_of_stream();
        output.extend_from_slice(processor.take_output());
        output
    }

    /// Creates the integer-defined input shared with the Android oracle.
    fn create_oracle_input() -> Vec<f32> {
        let mut state = 0x1234_5678_u32;
        (0..155_904)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let value = i32::try_from((state >> 8) & 0xffff).unwrap() - 32_768;
                value as f32 / 32_768.0
            })
            .collect()
    }

    /// Returns one streamed panel's sample and checksum identity.
    fn oracle_identity(input: &[f32], speed: f32, pitch: f32) -> (usize, usize, usize, u64) {
        let mut processor = SonicProcessor::new();
        assert!(processor.configure(speed, pitch).unwrap());
        let mut start = 0_usize;
        let mut samples = 0_usize;
        let mut first_samples = 0_usize;
        let mut chunks = 0_usize;
        let mut checksum = CHECKSUM_OFFSET;
        for sample_count in ORACLE_CHUNKS {
            processor.queue_input(&input[start..start + sample_count]);
            update_identity(
                processor.take_output(),
                &mut samples,
                &mut first_samples,
                &mut chunks,
                &mut checksum,
            );
            start += sample_count;
        }
        assert_eq!(start, input.len());
        processor.queue_end_of_stream();
        update_identity(
            processor.take_output(),
            &mut samples,
            &mut first_samples,
            &mut chunks,
            &mut checksum,
        );
        (samples, first_samples, chunks, checksum)
    }

    /// Regression test: negative accumulated speed error near `speed == 2.0` / `0.5`
    /// and extreme AOSP `(0.1x..=6.0x) x (0.25x..=4.0x)` settings must never panic.
    #[test]
    fn handles_boundary_speeds_and_full_aosp_range_without_panic() {
        let mut input = Vec::with_capacity(22_050);
        for i in 0..22_050 {
            let t = i as f32 / 22_050.0;
            input.push(0.4 * libm::sinf(2.0 * core::f32::consts::PI * 190.0 * t));
        }
        let cases = [
            (1.995_f32, 1.0_f32),
            (1.999, 1.0),
            (2.001, 1.0),
            (0.501, 1.0),
            (0.499, 1.0),
            (0.1, 1.0),
            (0.2, 1.0),
            (3.0, 1.0),
            (6.0, 1.0),
            (0.1, 4.0),
            (6.0, 0.25),
            (6.0, 4.0),
            (0.1, 0.25),
        ];
        for (speed, pitch) in cases {
            let mut proc = SonicProcessor::new();
            assert!(proc.configure(speed, pitch).is_ok());
            let mut out = Vec::new();
            for chunk in input.chunks(4096) {
                proc.queue_input(chunk);
                out.extend_from_slice(proc.take_output());
            }
            proc.queue_end_of_stream();
            out.extend_from_slice(proc.take_output());
            assert!(
                !out.is_empty(),
                "empty output for speed={speed} pitch={pitch}"
            );
            assert!(
                out.iter().all(|s| s.is_finite()),
                "non-finite output for speed={speed} pitch={pitch}"
            );
        }
    }

    #[test]
    fn supports_44100hz_bounds_chunk_invariance_and_markers() {
        assert!(SonicProcessor::with_sample_rate(0).is_err());
        assert!(SonicProcessor::with_sample_rate(4_000).is_err());
        assert!(SonicProcessor::with_sample_rate(192_001).is_err());

        let sr = 44_100_usize;
        let n = sr; // 1.0s synthetic voiced waveform at 165 Hz
        let input: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.5 * (core::f32::consts::TAU * 165.0 * t).sin()
                    + 0.25 * (core::f32::consts::TAU * 330.0 * t).sin()
            })
            .collect();

        let cases = [
            (0.5_f32, 1.0_f32),
            (1.5, 1.0),
            (3.0, 1.0),
            (1.0, 0.7),
            (1.0, 1.4),
            (2.2, 1.25),
            (0.25, 0.5),
            (6.0, 2.0),
        ];
        for (speed, pitch) in cases {
            let mut single = SonicProcessor::with_sample_rate(sr).expect("44.1k valid");
            assert_eq!(single.sample_rate_hz(), sr);
            assert!(single.configure(speed, pitch).expect("valid controls"));
            for tag in 0..8_u32 {
                single.queue_marker(u64::from(tag) * 5_000, tag);
            }
            single.queue_input(&input);
            let mut single_out = single.take_output().to_vec();
            let mut single_markers = Vec::new();
            single.drain_ready_markers(&mut single_markers);
            single.queue_end_of_stream();
            single_out.extend_from_slice(single.take_output());
            single.drain_ready_markers(&mut single_markers);

            let mut chunked = SonicProcessor::with_sample_rate(sr).expect("44.1k valid");
            assert!(chunked.configure(speed, pitch).expect("valid controls"));
            for tag in 0..8_u32 {
                chunked.queue_marker(u64::from(tag) * 5_000, tag);
            }
            let mut chunked_out = Vec::new();
            let mut chunked_markers = Vec::new();
            for chunk in input.chunks(1_024) {
                chunked.queue_input(chunk);
                chunked_out.extend_from_slice(chunked.take_output());
                chunked.drain_ready_markers(&mut chunked_markers);
            }
            chunked.queue_end_of_stream();
            chunked_out.extend_from_slice(chunked.take_output());
            chunked.drain_ready_markers(&mut chunked_markers);

            assert_ne!(single_out.len(), 0);
            assert!(single_out.iter().all(|s| s.is_finite()));
            assert_eq!(single_out, chunked_out, "44.1k chunk invariance failed for ({speed}, {pitch})");
            assert_eq!(single_markers, chunked_markers);
            assert_eq!(single_markers.len(), 8);
            for w in single_markers.windows(2) {
                assert!(w[0].0 <= w[1].0, "non-monotonic 44.1k sonic markers");
            }
            let max_frame = single_out.len() as u64;
            assert!(single_markers.iter().all(|&(f, _)| f < max_frame));
        }

        // Exercise pitch/sample-rate phase products that exceed u32::MAX on 32-bit targets
        // (e.g. 44.1 kHz @ pitch 0.37 => 44_100 * 119_189 > 2^32, and 96 kHz @ pitch 1.4).
        for &(sample_rate_hz, pitch) in &[(44_100_usize, 0.37_f32), (96_000_usize, 1.4_f32)] {
            let input: Vec<f32> = (0..sample_rate_hz)
                .map(|i| {
                    let t = i as f32 / sample_rate_hz as f32;
                    0.35 * (core::f32::consts::TAU * 220.0 * t).sin()
                })
                .collect();
            let mut sonic =
                SonicProcessor::with_sample_rate(sample_rate_hz).expect("valid high rate");
            sonic.configure(1.0, pitch).expect("valid pitch");
            let mut out = Vec::new();
            sonic.queue_input(&input);
            out.extend_from_slice(sonic.take_output());
            sonic.queue_end_of_stream();
            out.extend_from_slice(sonic.take_output());
            assert_ne!(out.len(), 0);
            assert!(out.iter().all(|s| s.is_finite()));
        }
    }

    /// Extends one streamed identity with a nonempty output range.
    fn update_identity(
        output: &[f32],
        samples: &mut usize,
        first_samples: &mut usize,
        chunks: &mut usize,
        checksum: &mut u64,
    ) {
        if output.is_empty() {
            return;
        }
        if *first_samples == 0 {
            *first_samples = output.len();
        }
        *samples += output.len();
        *chunks += 1;
        for sample in output {
            for byte in sample.to_bits().to_le_bytes() {
                *checksum ^= u64::from(byte);
                *checksum = checksum.wrapping_mul(CHECKSUM_PRIME);
            }
        }
    }
}
