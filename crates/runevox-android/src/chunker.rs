//! Float-before-PCM16 slicing and bounded marker-triple batching for streaming audio sinks.

use std::sync::atomic::{AtomicBool, Ordering};

use runevox_voice::WordMarker;

use crate::error::NativeError;
use crate::pcm::encode_voice_i16_le;
use crate::utf16::push_marker_triple;

/// Callback sink receiving PCM16 little-endian bytes and batched `[frame, utf16_start, utf16_end]`
/// marker triples.
pub(crate) trait ChunkSink {
    /// Delivers one bounded slice of PCM16 bytes (always even length) and/or marker triples.
    ///
    /// Returning `Ok(false)` requests clean early stop without advancing accepted frame count for
    /// this slice.
    fn emit(&mut self, pcm_bytes: &[i8], marker_triples: &[i32]) -> Result<bool, NativeError>;
}

/// Flushes `triples` in batches fitting `max_marker_ints`, followed by the final `(pcm_bytes, rem)`
/// packet so every marker is delivered before or alongside the audio covering it.
fn emit_batched(
    pcm_bytes: &[i8],
    triples: &[i32],
    max_marker_ints: usize,
    cancelled: &AtomicBool,
    sink: &mut impl ChunkSink,
) -> Result<bool, NativeError> {
    let mut triple_offset = 0_usize;
    let max_ints = (max_marker_ints / 3) * 3;
    if max_ints >= 3 {
        while triples.len().saturating_sub(triple_offset) > max_ints {
            if cancelled.load(Ordering::Acquire) {
                return Ok(false);
            }
            let batch = &triples[triple_offset..triple_offset + max_ints];
            if !sink.emit(&[], batch)? {
                return Ok(false);
            }
            triple_offset += max_ints;
        }
    }
    if cancelled.load(Ordering::Acquire) {
        return Ok(false);
    }
    let rem_triples = if max_ints >= 3 {
        &triples[triple_offset..]
    } else {
        &[]
    };
    if pcm_bytes.is_empty() && rem_triples.is_empty() {
        return Ok(true);
    }
    sink.emit(pcm_bytes, rem_triples)
}

/// Slices one float PCM chunk to `pcm_capacity_bytes` *before* PCM16 encoding so `pcm_scratch`
/// stays strictly bounded even under slow time-stretching, translates word markers into UTF-16
/// triples, and advances `emitted_frames` only for slices accepted by `sink`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_audio_chunk(
    audio: &[f32],
    chunk_markers: &[WordMarker],
    utf16_at_byte: &[u32],
    max_utf16: u32,
    pcm_capacity_bytes: usize,
    max_marker_ints: usize,
    cancelled: &AtomicBool,
    pcm_scratch: &mut Vec<i8>,
    triples: &mut Vec<i32>,
    emitted_frames: &mut u64,
    sink: &mut impl ChunkSink,
) -> Result<bool, NativeError> {
    let max_frames = pcm_capacity_bytes / 2;
    if max_frames == 0 {
        return Err(NativeError::new("PCM buffer is too small"));
    }

    if audio.is_empty() {
        if !chunk_markers.is_empty() && !cancelled.load(Ordering::Acquire) {
            triples.clear();
            for &marker in chunk_markers {
                push_marker_triple(marker, utf16_at_byte, max_utf16, triples);
            }
            if !triples.is_empty()
                && !emit_batched(&[], triples, max_marker_ints, cancelled, sink)?
            {
                return Ok(false);
            }
        }
        return Ok(true);
    }

    let mut marker_idx = 0_usize;
    let total_slices = audio.len().div_ceil(max_frames);
    for (slice_i, float_slice) in audio.chunks(max_frames).enumerate() {
        if cancelled.load(Ordering::Acquire) {
            return Ok(false);
        }
        let slice_frames = float_slice.len() as u64;
        let slice_end_frame = emitted_frames.saturating_add(slice_frames);
        let is_last_slice = slice_i + 1 == total_slices;

        triples.clear();
        while marker_idx < chunk_markers.len()
            && (is_last_slice || chunk_markers[marker_idx].frame < slice_end_frame)
        {
            push_marker_triple(
                chunk_markers[marker_idx],
                utf16_at_byte,
                max_utf16,
                triples,
            );
            marker_idx += 1;
        }

        encode_voice_i16_le(float_slice, pcm_scratch);
        if !emit_batched(pcm_scratch, triples, max_marker_ints, cancelled, sink)? {
            return Ok(false);
        }
        *emitted_frames = slice_end_frame;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utf16::decode_utf16_with_map;

    struct RecordingSink {
        packets: Vec<(Vec<i8>, Vec<i32>)>,
        stop_after_packets: Option<usize>,
    }

    impl ChunkSink for RecordingSink {
        fn emit(&mut self, pcm_bytes: &[i8], marker_triples: &[i32]) -> Result<bool, NativeError> {
            if self
                .stop_after_packets
                .is_some_and(|limit| self.packets.len() >= limit)
            {
                return Ok(false);
            }
            self.packets
                .push((pcm_bytes.to_vec(), marker_triples.to_vec()));
            Ok(true)
        }
    }

    #[test]
    fn slices_floats_before_encoding_and_caps_pcm_scratch_to_buffer_size() {
        let units: Vec<u16> = "one two three".encode_utf16().collect();
        let (_, map) = decode_utf16_with_map(&units);
        let audio = [0.25_f32; 5]; // 5 frames -> with 2-byte PCM capacity, 5 slices of 1 frame
        let markers = [
            WordMarker {
                frame: 0,
                byte_start: 0,
                byte_end: 3,
            },
            WordMarker {
                frame: 3,
                byte_start: 4,
                byte_end: 7,
            },
            WordMarker {
                frame: 99, // clamped onto last slice
                byte_start: 8,
                byte_end: 13,
            },
        ];
        let cancelled = AtomicBool::new(false);
        let mut pcm_scratch = Vec::new();
        let mut triples = Vec::new();
        let mut emitted = 0_u64;
        let mut sink = RecordingSink {
            packets: Vec::new(),
            stop_after_packets: None,
        };

        let keep = stream_audio_chunk(
            &audio,
            &markers,
            &map,
            u32::try_from(units.len()).expect("len"),
            2, // minimum valid 1-frame PCM buffer
            6,
            &cancelled,
            &mut pcm_scratch,
            &mut triples,
            &mut emitted,
            &mut sink,
        )
        .expect("stream");
        assert!(keep);
        assert_eq!(emitted, 5);
        assert_eq!(sink.packets.len(), 5);
        assert_eq!(pcm_scratch.len(), 2);
        assert_eq!(pcm_scratch.capacity(), 2);
        assert_eq!(sink.packets[0].1, vec![0, 0, 3]);
        assert_eq!(sink.packets[1].1, [] as [i32; 0]);
        assert_eq!(sink.packets[3].1, vec![3, 4, 7]);
        assert_eq!(sink.packets[4].1, vec![99, 8, 13]);

        // Verify a huge chunk starting from an empty scratch Vec stays strictly capped to
        // `pcm_capacity_bytes` instead of growing to the full pre-sliced PCM16 size (`2048` bytes).
        let big_audio = [0.1_f32; 1024];
        let mut big_scratch = Vec::new();
        let mut big_emitted = 0_u64;
        let mut big_sink = RecordingSink {
            packets: Vec::new(),
            stop_after_packets: None,
        };
        let keep_big = stream_audio_chunk(
            &big_audio,
            &[],
            &map,
            u32::try_from(units.len()).expect("len"),
            64,
            6,
            &cancelled,
            &mut big_scratch,
            &mut triples,
            &mut big_emitted,
            &mut big_sink,
        )
        .expect("stream big");
        assert!(keep_big);
        assert_eq!(big_emitted, 1024);
        assert_eq!(big_sink.packets.len(), 32);
        assert_eq!(big_scratch.capacity(), 64);
    }

    #[test]
    fn marker_overflow_flushes_zero_pcm_batches_and_mid_chunk_stop_reports_accepted_frames() {
        let units: Vec<u16> = "a b c d".encode_utf16().collect();
        let (_, map) = decode_utf16_with_map(&units);
        let markers = [
            WordMarker {
                frame: 0,
                byte_start: 0,
                byte_end: 1,
            },
            WordMarker {
                frame: 1,
                byte_start: 2,
                byte_end: 3,
            },
            WordMarker {
                frame: 2,
                byte_start: 4,
                byte_end: 5,
            },
        ];
        let audio = [0.1_f32; 8];
        let cancelled = AtomicBool::new(false);
        let mut pcm_scratch = Vec::new();
        let mut triples = Vec::new();
        let mut emitted = 0_u64;
        let mut sink = RecordingSink {
            packets: Vec::new(),
            stop_after_packets: None,
        };

        // Buffer holds 4 frames (8 bytes), marker array holds only 1 triple (3 ints).
        // Slice 0 covers frames [0..4) and all 3 markers -> 2 marker-only packets + 1 audio+marker packet,
        // then slice 1 covers frames [4..8) with 0 markers.
        let keep = stream_audio_chunk(
            &audio,
            &markers,
            &map,
            u32::try_from(units.len()).expect("len"),
            8,
            3,
            &cancelled,
            &mut pcm_scratch,
            &mut triples,
            &mut emitted,
            &mut sink,
        )
        .expect("stream");
        assert!(keep);
        assert_eq!(emitted, 8);
        assert_eq!(sink.packets.len(), 4);
        assert_eq!(sink.packets[0].0, [] as [i8; 0]);
        assert_eq!(sink.packets[0].1, vec![0, 0, 1]);
        assert_eq!(sink.packets[1].0, [] as [i8; 0]);
        assert_eq!(sink.packets[1].1, vec![1, 2, 3]);
        assert_eq!(sink.packets[2].0.len(), 8);
        assert_eq!(sink.packets[2].1, vec![2, 4, 5]);
        assert_eq!(sink.packets[3].0.len(), 8);
        assert_eq!(sink.packets[3].1, [] as [i32; 0]);

        // Stop on the 2nd audio slice: accepted frame count must stop at 4, not 8!
        let mut emitted_stop = 0_u64;
        let mut stopping_sink = RecordingSink {
            packets: Vec::new(),
            stop_after_packets: Some(1),
        };
        let keep_stop = stream_audio_chunk(
            &audio,
            &[],
            &map,
            u32::try_from(units.len()).expect("len"),
            8,
            3,
            &cancelled,
            &mut pcm_scratch,
            &mut triples,
            &mut emitted_stop,
            &mut stopping_sink,
        )
        .expect("stream stop");
        assert!(!keep_stop);
        assert_eq!(emitted_stop, 4);
    }

    #[test]
    fn cancellation_during_marker_overflow_batch_prevents_subsequent_markers_and_pcm() {
        struct CancelOnFirstPacketSink<'a> {
            cancelled: &'a AtomicBool,
            packets: Vec<(Vec<i8>, Vec<i32>)>,
        }
        impl ChunkSink for CancelOnFirstPacketSink<'_> {
            fn emit(
                &mut self,
                pcm_bytes: &[i8],
                marker_triples: &[i32],
            ) -> Result<bool, NativeError> {
                self.packets
                    .push((pcm_bytes.to_vec(), marker_triples.to_vec()));
                self.cancelled.store(true, Ordering::Release);
                // Return `true` to prove cancellation is checked even when callback returns true.
                Ok(true)
            }
        }

        let units: Vec<u16> = "a b c".encode_utf16().collect();
        let (_, map) = decode_utf16_with_map(&units);
        let markers = [
            WordMarker {
                frame: 0,
                byte_start: 0,
                byte_end: 1,
            },
            WordMarker {
                frame: 1,
                byte_start: 2,
                byte_end: 3,
            },
            WordMarker {
                frame: 2,
                byte_start: 4,
                byte_end: 5,
            },
        ];
        let audio = [0.25_f32; 4];
        let cancelled = AtomicBool::new(false);
        let mut pcm_scratch = Vec::new();
        let mut triples = Vec::new();
        let mut emitted = 0_u64;
        let mut sink = CancelOnFirstPacketSink {
            cancelled: &cancelled,
            packets: Vec::new(),
        };

        let keep = stream_audio_chunk(
            &audio,
            &markers,
            &map,
            u32::try_from(units.len()).expect("len"),
            8,
            3,
            &cancelled,
            &mut pcm_scratch,
            &mut triples,
            &mut emitted,
            &mut sink,
        )
        .expect("stream");
        assert!(!keep);
        assert_eq!(emitted, 0);
        // Only the first marker-only packet should have fired; zero remaining markers or PCM.
        assert_eq!(sink.packets.len(), 1);
        assert_eq!(sink.packets[0].0, [] as [i8; 0]);
        assert_eq!(sink.packets[0].1, vec![0, 0, 1]);
    }
}
