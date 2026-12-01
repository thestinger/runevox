//! Encapsulates safe, SIMD-auto-vectorizable float32 matrix projections for G2P inference.

/// Multiplies one frame-major input by float32 weights into `output`, initializing each output
/// row from `bias` when provided (or zero otherwise).
///
/// Uses plain IEEE `f32` multiply-add (`acc += x * w`) with a 4x4 register-tiled microkernel over
/// 4-wide chunks (`128-bit` NEON / SSE register width) so LLVM auto-vectorizes cleanly without
/// unsafe code or scalar `libm::fmaf` fallbacks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn float32_projection(
    input: &[f32],
    rows: usize,
    input_channels: usize,
    output_channels: usize,
    weights: &[f32],
    output_major_weights: bool,
    bias: Option<&[f32]>,
    output: &mut [f32],
) {
    assert!(rows > 0 && input_channels > 0 && output_channels > 0);
    assert_eq!(input.len(), rows * input_channels);
    assert_eq!(weights.len(), input_channels * output_channels);
    assert_eq!(output.len(), rows * output_channels);
    if let Some(b) = bias {
        assert_eq!(b.len(), output_channels);
    }

    if output_major_weights {
        project_output_major(
            input,
            rows,
            input_channels,
            output_channels,
            weights,
            bias,
            output,
        );
    } else {
        project_input_major(
            input,
            rows,
            input_channels,
            output_channels,
            weights,
            bias,
            output,
        );
    }
}

#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn project_output_major(
    input: &[f32],
    rows: usize,
    in_ch: usize,
    out_ch: usize,
    weights: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
) {
    let mut r = 0_usize;
    while r + 4 <= rows {
        let x0 = &input[r * in_ch..(r + 1) * in_ch];
        let x1 = &input[(r + 1) * in_ch..(r + 2) * in_ch];
        let x2 = &input[(r + 2) * in_ch..(r + 3) * in_ch];
        let x3 = &input[(r + 3) * in_ch..(r + 4) * in_ch];
        let (x0c, x0r) = x0.as_chunks::<4>();
        let (x1c, x1r) = x1.as_chunks::<4>();
        let (x2c, x2r) = x2.as_chunks::<4>();
        let (x3c, x3r) = x3.as_chunks::<4>();

        let mut c = 0_usize;
        while c + 4 <= out_ch {
            let (w0c, w0r) = weights[c * in_ch..(c + 1) * in_ch].as_chunks::<4>();
            let (w1c, w1r) = weights[(c + 1) * in_ch..(c + 2) * in_ch].as_chunks::<4>();
            let (w2c, w2r) = weights[(c + 2) * in_ch..(c + 3) * in_ch].as_chunks::<4>();
            let (w3c, w3r) = weights[(c + 3) * in_ch..(c + 4) * in_ch].as_chunks::<4>();

            let mut acc = [[[0.0_f32; 4]; 4]; 4];
            for k in 0..w0c.len() {
                let xv = [x0c[k], x1c[k], x2c[k], x3c[k]];
                let wv = [w0c[k], w1c[k], w2c[k], w3c[k]];
                for ri in 0..4 {
                    for ci in 0..4 {
                        for lane in 0..4 {
                            acc[ri][ci][lane] += xv[ri][lane] * wv[ci][lane];
                        }
                    }
                }
            }

            let wr = [w0r, w1r, w2r, w3r];
            let xr = [x0r, x1r, x2r, x3r];
            for ri in 0..4 {
                let out_row = (r + ri) * out_ch + c;
                for ci in 0..4 {
                    let mut s = bias.map_or(0.0_f32, |bv| bv[c + ci]) + sum4(acc[ri][ci]);
                    for k in 0..wr[ci].len() {
                        s += xr[ri][k] * wr[ci][k];
                    }
                    output[out_row + ci] = s;
                }
            }
            c += 4;
        }

        while c < out_ch {
            let (wc, wr) = weights[c * in_ch..(c + 1) * in_ch].as_chunks::<4>();
            let mut a = [[0.0_f32; 4]; 4];
            for k in 0..wc.len() {
                let wv = wc[k];
                let xv = [x0c[k], x1c[k], x2c[k], x3c[k]];
                for ri in 0..4 {
                    for lane in 0..4 {
                        a[ri][lane] += xv[ri][lane] * wv[lane];
                    }
                }
            }
            let b = bias.map_or(0.0_f32, |bv| bv[c]);
            let xr = [x0r, x1r, x2r, x3r];
            for ri in 0..4 {
                let mut s = b + sum4(a[ri]);
                for k in 0..wr.len() {
                    s += xr[ri][k] * wr[k];
                }
                output[(r + ri) * out_ch + c] = s;
            }
            c += 1;
        }
        r += 4;
    }

    while r < rows {
        let x_row = &input[r * in_ch..(r + 1) * in_ch];
        let y_row = &mut output[r * out_ch..(r + 1) * out_ch];
        let (x_chunks, x_rem) = x_row.as_chunks::<4>();
        let mut c = 0_usize;
        while c + 4 <= out_ch {
            let (w0c, w0r) = weights[c * in_ch..(c + 1) * in_ch].as_chunks::<4>();
            let (w1c, w1r) = weights[(c + 1) * in_ch..(c + 2) * in_ch].as_chunks::<4>();
            let (w2c, w2r) = weights[(c + 2) * in_ch..(c + 3) * in_ch].as_chunks::<4>();
            let (w3c, w3r) = weights[(c + 3) * in_ch..(c + 4) * in_ch].as_chunks::<4>();
            let mut a = [[0.0_f32; 4]; 4];
            for k in 0..x_chunks.len() {
                let xv = x_chunks[k];
                let wv = [w0c[k], w1c[k], w2c[k], w3c[k]];
                for ci in 0..4 {
                    for lane in 0..4 {
                        a[ci][lane] += xv[lane] * wv[ci][lane];
                    }
                }
            }
            let wr = [w0r, w1r, w2r, w3r];
            for ci in 0..4 {
                let mut s = bias.map_or(0.0_f32, |bv| bv[c + ci]) + sum4(a[ci]);
                for k in 0..x_rem.len() {
                    s += x_rem[k] * wr[ci][k];
                }
                y_row[c + ci] = s;
            }
            c += 4;
        }
        while c < out_ch {
            let (wc, wr) = weights[c * in_ch..(c + 1) * in_ch].as_chunks::<4>();
            let mut a = [0.0_f32; 4];
            for (xc, wv) in x_chunks.iter().zip(wc) {
                for lane in 0..4 {
                    a[lane] += xc[lane] * wv[lane];
                }
            }
            let mut s = bias.map_or(0.0_f32, |bv| bv[c]) + sum4(a);
            for (&xv, &wv) in x_rem.iter().zip(wr) {
                s += xv * wv;
            }
            y_row[c] = s;
            c += 1;
        }
        r += 1;
    }
}

fn project_input_major(
    input: &[f32],
    rows: usize,
    in_ch: usize,
    out_ch: usize,
    weights: &[f32],
    bias: Option<&[f32]>,
    output: &mut [f32],
) {
    for r in 0..rows {
        let x_row = &input[r * in_ch..(r + 1) * in_ch];
        let y_row = &mut output[r * out_ch..(r + 1) * out_ch];
        if let Some(b) = bias {
            y_row.copy_from_slice(b);
        } else {
            y_row.fill(0.0);
        }
        let (y_chunks, y_rem) = y_row.as_chunks_mut::<8>();
        for (k, &xv) in x_row.iter().enumerate() {
            let w_row = &weights[k * out_ch..(k + 1) * out_ch];
            let (w_chunks, w_rem) = w_row.as_chunks::<8>();
            for (yc, wc) in y_chunks.iter_mut().zip(w_chunks) {
                for lane in 0..8 {
                    yc[lane] += xv * wc[lane];
                }
            }
            for (y_slot, &wv) in y_rem.iter_mut().zip(w_rem) {
                *y_slot += xv * wv;
            }
        }
    }
}

#[inline]
fn sum4(v: [f32; 4]) -> f32 {
    (v[0] + v[2]) + (v[1] + v[3])
}
