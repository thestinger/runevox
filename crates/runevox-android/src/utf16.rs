//! UTF-16 decoding, exact UTF-8-to-UTF-16 marker index mapping, and deterministic utterance seeding.

use runevox_voice::WordMarker;

/// Maximum UTF-16 code units accepted from JNI in one utterance (guards against OOM).
pub(crate) const MAX_JNI_UTF16_UNITS: usize = 65_536;

/// Decodes exact Java UTF-16 code units into valid UTF-8 (replacing unpaired surrogates with
/// `U+FFFD`) while building a `utf16_at_byte` lookup table indexed by UTF-8 byte offset `0..=len`.
///
/// Valid UTF-16 strings produce identical UTF-8 bytes to JNI `try_to_string` (preserving
/// `seed_for_text` and PCM bit-exactness), while unpaired surrogates stay 1:1 in UTF-16 units so
/// range indices can never drift or split a surrogate pair.
pub(crate) fn decode_utf16_with_map(units: &[u16]) -> (String, Vec<u32>) {
    let mut text = String::with_capacity(units.len());
    let mut utf16_at_byte = Vec::with_capacity(units.len() + 1);
    let mut utf16_pos = 0_u32;

    for decoded in char::decode_utf16(units.iter().copied()) {
        let (ch, step_u16) = match decoded {
            Ok(c) => (c, u32::try_from(c.len_utf16()).unwrap_or(1)),
            Err(_) => ('\u{FFFD}', 1),
        };
        let utf8_len = ch.len_utf8();
        for _ in 0..utf8_len {
            utf16_at_byte.push(utf16_pos);
        }
        text.push(ch);
        utf16_pos = utf16_pos.saturating_add(step_u16);
    }
    utf16_at_byte.push(utf16_pos);
    (text, utf16_at_byte)
}

/// Deterministic FNV-1a 64-bit seed derived from request text so distinct utterances get
/// natural prosody variation while identical utterances remain bit-exact repeatable.
pub(crate) fn seed_for_text(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in text.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Translates one UTF-8 [`WordMarker`] into a `[frame, utf16_start, utf16_end]` JNI triple.
pub(crate) fn push_marker_triple(
    marker: WordMarker,
    utf16_at_byte: &[u32],
    max_utf16: u32,
    triples: &mut Vec<i32>,
) {
    let Some(&utf16_start) = utf16_at_byte.get(marker.byte_start) else {
        return;
    };
    let Some(&utf16_end) = utf16_at_byte.get(marker.byte_end) else {
        return;
    };
    if utf16_start >= utf16_end || utf16_end > max_utf16 {
        return;
    }
    let Ok(jni_frame) = i32::try_from(marker.frame) else {
        return;
    };
    let Ok(jni_start) = i32::try_from(utf16_start) else {
        return;
    };
    let Ok(jni_end) = i32::try_from(utf16_end) else {
        return;
    };
    triples.push(jni_frame);
    triples.push(jni_start);
    triples.push(jni_end);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_utf16_preserves_surrogate_pairs_and_unpaired_surrogate_offsets() {
        // "A" (1 u16) + "😀" (2 u16, 4 u8) + lone high surrogate 0xD800 (1 u16, 3 u8) + "Z" (1 u16)
        let units: [u16; 5] = [u16::from(b'A'), 0xD83D, 0xDE00, 0xD800, u16::from(b'Z')];
        let (text, map) = decode_utf16_with_map(&units);
        assert_eq!(text, "A\u{1F600}\u{FFFD}Z");
        assert_eq!(map.len(), text.len() + 1);
        assert_eq!(map[0], 0); // 'A'
        assert_eq!(map[1], 1); // '😀'
        assert_eq!(map[5], 3); // U+FFFD for lone surrogate
        assert_eq!(map[8], 4); // 'Z'
        assert_eq!(map[9], 5); // end

        let mut triples = Vec::new();
        push_marker_triple(
            WordMarker {
                frame: 512,
                byte_start: 8,
                byte_end: 9,
            },
            &map,
            5,
            &mut triples,
        );
        assert_eq!(triples, vec![512, 4, 5]);
    }

    #[test]
    fn push_marker_triple_ignores_invalid_or_overflowing_spans() {
        let (_, map) = decode_utf16_with_map(&[u16::from(b'h'), u16::from(b'i')]);
        let mut triples = Vec::new();
        push_marker_triple(
            WordMarker {
                frame: u64::MAX,
                byte_start: 0,
                byte_end: 2,
            },
            &map,
            2,
            &mut triples,
        );
        push_marker_triple(
            WordMarker {
                frame: 0,
                byte_start: 2,
                byte_end: 2,
            },
            &map,
            2,
            &mut triples,
        );
        push_marker_triple(
            WordMarker {
                frame: 0,
                byte_start: 0,
                byte_end: 99,
            },
            &map,
            2,
            &mut triples,
        );
        assert_eq!(triples, [] as [i32; 0]);
    }
}
