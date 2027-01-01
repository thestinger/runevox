//! Slice-based compute kernels with `AArch64` NEON, `x86_64` AVX2 + FMA, and portable fallbacks.

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
pub(crate) mod dsp_neon;
#[allow(unsafe_code)]
pub mod i8;
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod neon;
#[allow(clippy::inline_always, reason = "inline hot loops into the AVX2 + FMA target")]
mod scalar;

pub use i8::PackedLinearI8;

#[cfg(target_arch = "x86_64")]
fn has_avx2_fma() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

// Both the closure and its kernel must inline into the target-feature
// function. Otherwise LLVM can emit a call back to the baseline loop.
#[cfg(not(target_arch = "aarch64"))]
macro_rules! dispatch {
    ($body:expr) => {
        $crate::kernels::dispatch_kernel(#[inline(always)] || $body)
    };
}
#[cfg(not(target_arch = "aarch64"))]
pub(crate) use dispatch;

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub(crate) fn dispatch_kernel(kernel: impl FnOnce()) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        #[target_feature(enable = "avx2,fma")]
        fn avx2(kernel: impl FnOnce()) {
            kernel();
        }
        // SAFETY: both required features were detected above.
        #[allow(unsafe_code)]
        return unsafe { avx2(kernel) };
    }
    kernel();
}

/// Epilogue activation applied to a packed projection output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Epilogue {
    /// No activation.
    None,
    /// `x / (1 + exp(-x))`.
    Silu,
}

/// Output-tile packed FP32 linear / pointwise weight matrix (`[out_pad8 / 8, in_dim, 8]`).
#[derive(Clone, Debug)]
pub struct PackedLinear {
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
    pub(crate) out_pad8: usize,
    pub(crate) weights: Vec<f32>,
    pub(crate) bias: Option<Vec<f32>>,
}

impl PackedLinear {
    /// Packs row-major `[out_dim, in_dim]` weights and optional `[out_dim]` bias once at load time.
    ///
    /// # Panics
    ///
    /// Panics if `weights.len() != out_dim * in_dim`, `bias.len() != out_dim`, or dimensions overflow.
    #[must_use]
    pub fn pack(weights: &[f32], bias: Option<&[f32]>, out_dim: usize, in_dim: usize) -> Self {
        assert_eq!(out_dim.checked_mul(in_dim), Some(weights.len()));
        let out_pad8 = out_dim
            .checked_next_multiple_of(8)
            .expect("out_pad8 overflow");
        let tiles = out_pad8 / 8;
        let packed_len = tiles
            .checked_mul(in_dim)
            .and_then(|v| v.checked_mul(8))
            .expect("packed linear length overflow");
        let mut packed = vec![0.0_f32; packed_len];
        for tile in 0..tiles {
            for k in 0..in_dim {
                let dst = (tile * in_dim + k) * 8;
                for lane in 0..8 {
                    let oc = tile * 8 + lane;
                    if oc < out_dim {
                        packed[dst + lane] = weights[oc * in_dim + k];
                    }
                }
            }
        }
        let bias_vec = bias.map(|b| {
            assert_eq!(b.len(), out_dim);
            let mut bv = vec![0.0_f32; out_pad8];
            bv[..out_dim].copy_from_slice(b);
            bv
        });
        Self {
            in_dim,
            out_dim,
            out_pad8,
            weights: packed,
            bias: bias_vec,
        }
    }

    /// Computes `out[rows, out_dim] = input[rows, in_dim] @ W^T + bias` (or adds to `out` when `accumulate` is true).
    ///
    /// # Panics
    ///
    /// Panics if `input` or `output` slice lengths do not match `rows * in_dim` and `rows * out_dim`.
    pub fn forward(
        &self,
        input: &[f32],
        rows: usize,
        output: &mut [f32],
        accumulate: bool,
        epilogue: Epilogue,
    ) {
        if rows == 0 {
            return;
        }
        assert_eq!(rows.checked_mul(self.in_dim), Some(input.len()));
        assert_eq!(rows.checked_mul(self.out_dim), Some(output.len()));
        #[cfg(target_arch = "aarch64")]
        neon::packed_linear_neon(self, input, rows, output, accumulate, epilogue);
        #[cfg(not(target_arch = "aarch64"))]
        dispatch!(scalar::packed_linear_scalar(self, input, rows, output, accumulate, epilogue));
    }
}

/// Dispatchable packed linear layer supporting both native `W8A8` (`i8mm`/`dotprod`) and `FP32` archives.
#[derive(Clone, Debug)]
pub enum LinearLayer {
    /// FP32 packed linear (used for FP32/FP16 archive parity verification and small layers).
    Fp32(PackedLinear),
    /// Symmetric `W8A8` packed linear (used for shipped INT8 production archives).
    I8(PackedLinearI8),
}

impl LinearLayer {
    /// Returns the base INT8 per-output-row scales when backed by `W8A8`.
    #[must_use]
    pub fn i8_scales(&self) -> Option<&[f32]> {
        match self {
            Self::Fp32(_) => None,
            Self::I8(layer) => Some(layer.scales()),
        }
    }

    /// Executes the linear projection using caller-provided INT8 scratch buffers (zero heap allocation).
    #[allow(clippy::too_many_arguments, clippy::similar_names)]
    pub fn forward_with_scratch(
        &self,
        input: &[f32],
        rows: usize,
        output: &mut [f32],
        accumulate: bool,
        epilogue: Epilogue,
        xq_scratch: &mut [i8],
        xs_scratch: &mut [f32],
    ) {
        match self {
            Self::Fp32(layer) => layer.forward(input, rows, output, accumulate, epilogue),
            Self::I8(layer) => layer.forward_with_scratch(
                input, rows, output, accumulate, epilogue, xq_scratch, xs_scratch,
            ),
        }
    }

    /// Zero-MAC output-side `FiLM` projection on a **biasless** linear layer: computes
    /// `epilogue(x @ W^T * gamma + beta)` (optionally accumulating into `output`). For `W8A8`,
    /// `eff_i8_scales[oc] == base_scales[oc] * gamma[oc]` is folded directly into the GEMM epilogue
    /// with 0 extra hot-path MACs!
    ///
    /// # Panics
    ///
    /// Panics if the underlying linear layer carries a base bias, or if slice lengths mismatch.
    #[allow(clippy::too_many_arguments, clippy::similar_names)]
    pub fn forward_with_film(
        &self,
        input: &[f32],
        rows: usize,
        output: &mut [f32],
        accumulate: bool,
        epilogue: Epilogue,
        xq_scratch: &mut [i8],
        xs_scratch: &mut [f32],
        gamma: &[f32],
        eff_i8_scales: &[f32],
        beta: &[f32],
        fp32_tmp: &mut [f32],
    ) {
        match self {
            Self::I8(layer) => {
                assert!(
                    !layer.has_bias(),
                    "forward_with_film requires a biasless base linear layer"
                );
                layer.forward_with_scratch_override(
                    input,
                    rows,
                    output,
                    accumulate,
                    epilogue,
                    xq_scratch,
                    xs_scratch,
                    Some(eff_i8_scales),
                    Some(beta),
                );
            }
            Self::Fp32(layer) => {
                assert!(
                    layer.bias.is_none(),
                    "forward_with_film requires a biasless base linear layer"
                );
                if rows == 0 {
                    return;
                }
                let out_dim = layer.out_dim;
                assert_eq!(gamma.len(), out_dim);
                assert_eq!(beta.len(), out_dim);
                let total = rows * out_dim;
                let tmp = &mut fp32_tmp[..total];
                layer.forward(input, rows, tmp, false, Epilogue::None);
                for r in 0..rows {
                    let sr = &tmp[r * out_dim..(r + 1) * out_dim];
                    let dr = &mut output[r * out_dim..(r + 1) * out_dim];
                    for oc in 0..out_dim {
                        let mut v = sr[oc].mul_add(gamma[oc], beta[oc]);
                        if accumulate {
                            v += dr[oc];
                        }
                        dr[oc] = match epilogue {
                            Epilogue::None => v,
                            Epilogue::Silu => silu_scalar(v),
                        };
                    }
                }
            }
        }
    }
}

/// Normalizes each row of `[rows, dim]` by `rsqrt(mean(x^2) + eps)` (no affine weight; weight is folded into consumer).
///
/// # Panics
///
/// Panics if `dim == 0` or `input` / `output` lengths do not equal `rows * dim`.
pub fn rmsnorm_unit_rows(input: &[f32], output: &mut [f32], rows: usize, dim: usize, eps: f32) {
    if rows == 0 {
        return;
    }
    assert!(dim > 0);
    assert_eq!(rows.checked_mul(dim), Some(input.len()));
    assert_eq!(rows.checked_mul(dim), Some(output.len()));
    #[cfg(target_arch = "aarch64")]
    neon::rmsnorm_unit_rows_neon(input, output, rows, dim, eps);
    #[cfg(not(target_arch = "aarch64"))]
    dispatch!(scalar::rmsnorm_unit_rows_scalar(input, output, rows, dim, eps));
}

/// Normalizes each row of `[rows, dim]` by `rsqrt(mean(x^2) + eps) * weight`.
///
/// # Panics
///
/// Panics if `dim == 0` or slice lengths do not match `rows * dim` or `dim`.
pub fn rmsnorm_weighted_rows(
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    dim: usize,
    eps: f32,
    weight: &[f32],
) {
    if rows == 0 {
        return;
    }
    assert!(dim > 0);
    assert_eq!(rows.checked_mul(dim), Some(input.len()));
    assert_eq!(rows.checked_mul(dim), Some(output.len()));
    assert_eq!(weight.len(), dim);
    for r in 0..rows {
        let src = &input[r * dim..(r + 1) * dim];
        let dst = &mut output[r * dim..(r + 1) * dim];
        let mut sum_sq = 0.0_f32;
        for &v in src {
            sum_sq = v.mul_add(v, sum_sq);
        }
        #[allow(clippy::cast_precision_loss)]
        let inv = 1.0_f32 / (sum_sq / (dim as f32) + eps).sqrt();
        for ((d, &s), &w) in dst.iter_mut().zip(src).zip(weight) {
            *d = s * inv * w;
        }
    }
}

/// Time-major depthwise 1D convolution reading from a contiguous history-prepended buffer `[hist + frames, ch]`.
///
/// Weights are tap-major `[kernel, ch]` for contiguous SIMD vectorization across channels.
/// For each output frame `t in 0..frames`, reads input rows `t + tap * dilation` (`tap in 0..kernel`).
///
/// # Panics
///
/// Panics if `kernel == 0`, buffer/weight/bias lengths are insufficient, or dimensions overflow.
#[allow(clippy::too_many_arguments)]
pub fn depthwise_conv1d_tm(
    input_with_hist: &[f32],
    output: &mut [f32],
    frames: usize,
    ch: usize,
    kernel: usize,
    dilation: usize,
    weights_tap_major: &[f32],
    bias: Option<&[f32]>,
) {
    if frames == 0 {
        return;
    }
    assert!(kernel > 0);
    let left_pad = (kernel - 1)
        .checked_mul(dilation)
        .expect("depthwise left_pad overflow");
    let needed_in = left_pad
        .checked_add(frames)
        .and_then(|t| t.checked_mul(ch))
        .expect("depthwise input size overflow");
    assert!(input_with_hist.len() >= needed_in);
    assert_eq!(frames.checked_mul(ch), Some(output.len()));
    assert_eq!(kernel.checked_mul(ch), Some(weights_tap_major.len()));
    if let Some(b) = bias {
        assert_eq!(b.len(), ch);
    }
    #[cfg(target_arch = "aarch64")]
    neon::depthwise_conv1d_tm_neon(
        input_with_hist,
        output,
        frames,
        ch,
        kernel,
        dilation,
        weights_tap_major,
        bias,
    );
    #[cfg(not(target_arch = "aarch64"))]
    dispatch!(scalar::depthwise_conv1d_tm_scalar(
        input_with_hist,
        output,
        frames,
        ch,
        kernel,
        dilation,
        weights_tap_major,
        bias,
    ));
}

/// Transposes `[ch, kernel]` depthwise weights into tap-major `[kernel, ch]`.
///
/// # Panics
///
/// Panics if `weights_ck.len() != ch * kernel`.
#[must_use]
pub fn transpose_dw_weights(weights_ck: &[f32], ch: usize, kernel: usize) -> Vec<f32> {
    assert_eq!(weights_ck.len(), ch * kernel);
    let mut out = vec![0.0_f32; kernel * ch];
    for c in 0..ch {
        for tap in 0..kernel {
            out[tap * ch + c] = weights_ck[c * kernel + tap];
        }
    }
    out
}

/// Scalar `SiLU(x)` with exact `-0.0` saturation at `-inf` matching the NEON fast path.
#[inline]
#[must_use]
pub(super) fn silu_scalar(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        -0.0_f32
    } else {
        x / (1.0_f32 + libm::expf(-x))
    }
}

/// Applies `SiLU` in-place to a slice.
pub fn silu_inplace(values: &mut [f32]) {
    for v in values {
        *v = silu_scalar(*v);
    }
}

/// Scalar `softplus(x)` matching `PyTorch` default `beta=1, threshold=20`.
#[inline]
#[must_use]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0_f32 {
        x
    } else {
        libm::log1pf(libm::expf(x))
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn avx2_test_available() -> bool {
    use std::io::Write;
    if has_avx2_fma() {
        return true;
    }
    // Write directly so the skip is visible even with libtest's default capture.
    std::io::stderr()
        .write_all(b"SKIP x86_64 kernel parity: requires AVX2 and FMA\n")
        .unwrap();
    false
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_fma_matches_portable_bits_with_tails() {
        if !avx2_test_available() {
            return;
        }
        let values = |len| (0..len).map(|i| ((i * 31 % 97) as f32 - 48.0) / 53.0).collect::<Vec<_>>();
        let bit_patterns = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for dim in [1, 7, 8, 19, 35] {
            let rows = 5;
            let input = values(rows * dim);
            let bias = values(dim);
            let layer = PackedLinear::pack(&values(dim * dim), Some(&bias), dim, dim);
            let mut expected = input.clone();
            let mut got = input.clone();
            for epilogue in [Epilogue::None, Epilogue::Silu] {
                scalar::packed_linear_scalar(&layer, &input, rows, &mut expected, true, epilogue);
                layer.forward(&input, rows, &mut got, true, epilogue);
                assert_eq!(bit_patterns(&got), bit_patterns(&expected));
            }

            scalar::rmsnorm_unit_rows_scalar(&input, &mut expected, rows, dim, 1e-5);
            rmsnorm_unit_rows(&input, &mut got, rows, dim, 1e-5);
            assert_eq!(bit_patterns(&got), bit_patterns(&expected));

            let history = values((rows + 4) * dim);
            let weights = values(3 * dim);
            scalar::depthwise_conv1d_tm_scalar(
                &history, &mut expected, rows, dim, 3, 2, &weights, Some(&bias),
            );
            depthwise_conv1d_tm(&history, &mut got, rows, dim, 3, 2, &weights, Some(&bias));
            assert_eq!(bit_patterns(&got), bit_patterns(&expected));
        }
    }

    #[test]
    fn packed_linear_matches_naive_on_non_multiple_of_8() {
        let rows = 7;
        let in_dim = 19;
        let out_dim = 15;
        let w: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i * 31 % 97) as f32 - 48.0) / 64.0)
            .collect();
        let b: Vec<f32> = (0..out_dim).map(|i| (i as f32 - 7.0) * 0.1).collect();
        let x: Vec<f32> = (0..rows * in_dim)
            .map(|i| ((i * 17 % 71) as f32 - 35.0) / 32.0)
            .collect();
        let packed = PackedLinear::pack(&w, Some(&b), out_dim, in_dim);
        let mut got = vec![0.0_f32; rows * out_dim];
        packed.forward(&x, rows, &mut got, false, Epilogue::Silu);
        for r in 0..rows {
            for oc in 0..out_dim {
                let mut acc = b[oc];
                for k in 0..in_dim {
                    acc = x[r * in_dim + k].mul_add(w[oc * in_dim + k], acc);
                }
                let expected = acc / (1.0 + libm::expf(-acc));
                assert!(
                    (got[r * out_dim + oc] - expected).abs() < 1e-5,
                    "mismatch at ({r},{oc})"
                );
            }
        }
    }

    #[test]
    fn packed_linear_silu_matches_scalar_reference_and_saturation() {
        let sat_vals = [
            f32::NEG_INFINITY,
            -f32::MAX,
            -1_000.0_f32,
            -89.0_f32,
            -88.0_f32,
            -12.0_f32,
            -1.0_f32,
            0.0_f32,
            1.0_f32,
            12.0_f32,
            1_000.0_f32,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -f32::MAX,
            -89.0_f32,
            f32::NEG_INFINITY,
        ];
        let sat_cols = sat_vals.len();
        let sat_rows = 5;
        let zero_w = vec![0.0_f32; sat_cols];
        let packed_sat = PackedLinear::pack(&zero_w, Some(&sat_vals), sat_cols, 1);
        let zeros = vec![0.0_f32; sat_rows];
        let mut got = vec![0.0_f32; sat_rows * sat_cols];
        packed_sat.forward(&zeros, sat_rows, &mut got, false, Epilogue::Silu);
        for r in 0..sat_rows {
            for (c, &v) in sat_vals.iter().enumerate() {
                let y = got[r * sat_cols + c];
                let expected = silu_scalar(v);
                if expected.is_infinite() {
                    assert_eq!(y.to_bits(), expected.to_bits());
                } else if v <= -89.0_f32 {
                    assert_eq!(y.to_bits(), (-0.0_f32).to_bits());
                } else if expected.abs() <= 1e-6 {
                    assert!(y.abs() <= 1e-6);
                } else {
                    let rel = (y - expected).abs() / expected.abs();
                    assert!(rel < 1e-5, "rel={rel} at ({r},{c})");
                }
            }
        }
    }
}
