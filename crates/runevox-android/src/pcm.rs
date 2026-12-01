//! Encodes model-rate floats for Android PCM16 callbacks.

const PCM_BYTES_PER_SAMPLE: usize = 2;
const PCM_MAXIMUM: f32 = 32_767.0;

/// Encodes mono float audio as nearest-integer PCM16 little-endian bytes,
/// deterministically mapping non-finite samples to zero.
///
/// # Panics
///
/// Panics when the encoded output byte length cannot be represented by `usize`.
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn encode_voice_i16_le(input: &[f32], output: &mut Vec<i8>) {
    let output_bytes = input
        .len()
        .checked_mul(PCM_BYTES_PER_SAMPLE)
        .expect("PCM output length must fit usize");
    output.clear();
    if output.capacity() < output_bytes {
        output.reserve_exact(output_bytes);
    }
    for &value in input {
        let sample = if value.is_finite() {
            (value.clamp(-1.0, 1.0) * PCM_MAXIMUM).round() as i16
        } else {
            0_i16
        };
        let bytes = sample.to_le_bytes();
        output.push(i8::from_ne_bytes([bytes[0]]));
        output.push(i8::from_ne_bytes([bytes[1]]));
    }
    assert_eq!(output.len(), output_bytes);
}

#[cfg(test)]
mod tests {
    //! Verifies clipping, rounding, buffer reuse, and byte order.

    use super::encode_voice_i16_le;

    #[test]
    fn voice_pcm_encoding_clamps_rounds_and_zeroes_nonfinite() {
        let mut output = Vec::new();
        encode_voice_i16_le(
            &[
                -2.0,
                -1.0,
                0.0,
                1.0,
                2.0,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ],
            &mut output,
        );
        assert_eq!(
            output,
            [
                1, -128, // -32767
                1, -128, // -32767
                0, 0, // 0
                -1, 127, // +32767
                -1, 127, // +32767
                0, 0, // NaN -> 0
                0, 0, // +inf -> 0
                0, 0, // -inf -> 0
            ]
        );
    }

    #[test]
    fn replaces_reused_output() {
        let mut output = Vec::new();
        encode_voice_i16_le(&[1.0, -1.0], &mut output);
        let capacity = output.capacity();
        encode_voice_i16_le(&[0.25], &mut output);
        assert_eq!(output, [0, 32]);
        assert_eq!(output.capacity(), capacity);
    }
}
