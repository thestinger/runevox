//! Symmetric `W8A8` (`Int8` weights x dynamic per-row `Int8` activations) packed linear kernels.
//!
//! Runtime dispatch on `AArch64` and `x86_64`:
//! - `i8mm` (`smmla`): `2x8 x 8x2` INT8 matrix-multiply (`32` MACs/inst, Pixel 8/9/10).
//! - `dotprod` (`vdotq_s32`): `4x4` INT8 dot-product (`16` MACs/inst, Pixel 6/7 & ARMv8.2+).
//! - `AVX2` + FMA: sign-extend pairs of inputs and weights for eight parallel `vpmaddwd` sums.
//! - Portable scalar `i32` fallback (bit-identical integer sums).

use super::{Epilogue, silu_scalar};

/// Runtime-selected INT8 weight packing layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum I8Backend {
    #[cfg(target_arch = "aarch64")]
    I8mm,
    #[cfg(target_arch = "aarch64")]
    Dotprod,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Scalar,
}

impl I8Backend {
    fn detect() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                return Self::I8mm;
            }
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return Self::Dotprod;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if super::has_avx2_fma() {
            return Self::Avx2;
        }
        Self::Scalar
    }
}

/// Output-tile packed `W8A8` linear layer (`out_dim % 8 == 0`, `in_dim % 8 == 0`).
#[derive(Clone, Debug)]
pub struct PackedLinearI8 {
    in_dim: usize,
    out_dim: usize,
    backend: I8Backend,
    weights: Vec<i8>,
    scales: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl PackedLinearI8 {
    /// Packs row-major symmetric INT8 `[out_dim, in_dim]` weights with per-output-row `f32` scales
    /// and optional `[out_dim]` bias once at load time (zero FP32 weight dequantization!).
    ///
    /// # Panics
    ///
    /// Panics if dimensions are not multiples of 8 or slice lengths do not match.
    #[must_use]
    pub fn pack_i8(
        weights_rm: &[i8],
        scales: &[f32],
        bias: Option<&[f32]>,
        out_dim: usize,
        in_dim: usize,
    ) -> Self {
        Self::pack_i8_with_backend(
            weights_rm,
            scales,
            bias,
            out_dim,
            in_dim,
            I8Backend::detect(),
        )
    }

    /// Quantizes row-major FP32 `[out_dim, in_dim]` weights to symmetric per-row INT8 and packs them.
    ///
    /// # Panics
    ///
    /// Panics if dimensions are not multiples of 8 or slice lengths do not match.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn pack_from_f32(
        weights_f32: &[f32],
        bias: Option<&[f32]>,
        out_dim: usize,
        in_dim: usize,
    ) -> Self {
        assert_eq!(out_dim.checked_mul(in_dim), Some(weights_f32.len()));
        let mut q = vec![0_i8; weights_f32.len()];
        let mut scales = vec![0.0_f32; out_dim];
        for r in 0..out_dim {
            let row = &weights_f32[r * in_dim..(r + 1) * in_dim];
            let max_abs = row.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let scale = (max_abs / 127.0_f32).max(1e-8_f32);
            scales[r] = scale;
            let inv = 1.0_f32 / scale;
            let dst = &mut q[r * in_dim..(r + 1) * in_dim];
            for (d, &v) in dst.iter_mut().zip(row) {
                *d = (v * inv).round().clamp(-127.0_f32, 127.0_f32) as i8;
            }
        }
        Self::pack_i8(&q, &scales, bias, out_dim, in_dim)
    }

    /// Maximum `in_dim` guaranteed never to overflow `i32` accumulation for `[-127, 127]` inputs
    /// (`131_072 * 127 * 127 = 2_113_800_192 < i32::MAX`).
    pub const MAX_IN_DIM: usize = 131_072;

    fn pack_i8_with_backend(
        weights_rm: &[i8],
        scales: &[f32],
        bias: Option<&[f32]>,
        out_dim: usize,
        in_dim: usize,
        backend: I8Backend,
    ) -> Self {
        assert!(
            out_dim > 0
                && in_dim > 0
                && in_dim <= Self::MAX_IN_DIM
                && out_dim.is_multiple_of(8)
                && in_dim.is_multiple_of(8)
        );
        assert_eq!(out_dim.checked_mul(in_dim), Some(weights_rm.len()));
        assert_eq!(scales.len(), out_dim);
        if let Some(b) = bias {
            assert_eq!(b.len(), out_dim);
        }

        let weights = match backend {
            #[cfg(target_arch = "aarch64")]
            I8Backend::I8mm => {
                // Layout: [out/8, k/8, 4_pairs, 2_out, 8_k] (64 bytes per [8_out x 8_k] tile)
                let tiles = out_dim / 8;
                let k8 = in_dim / 8;
                let mut packed = vec![0_i8; out_dim * in_dim];
                for tile in 0..tiles {
                    for kk in 0..k8 {
                        let base = (tile * k8 + kk) * 64;
                        for pair in 0..4 {
                            let oc0 = tile * 8 + pair * 2;
                            let oc1 = oc0 + 1;
                            let pbase = base + pair * 16;
                            packed[pbase..pbase + 8]
                                .copy_from_slice(&weights_rm[oc0 * in_dim + kk * 8..oc0 * in_dim + kk * 8 + 8]);
                            packed[pbase + 8..pbase + 16]
                                .copy_from_slice(&weights_rm[oc1 * in_dim + kk * 8..oc1 * in_dim + kk * 8 + 8]);
                        }
                    }
                }
                packed
            }
            #[cfg(target_arch = "aarch64")]
            I8Backend::Dotprod => {
                // Layout: [out/4, k/4, 4_out, 4_k] (16 bytes per [4_out x 4_k] tile)
                let tiles = out_dim / 4;
                let k4 = in_dim / 4;
                let mut packed = vec![0_i8; out_dim * in_dim];
                for tile in 0..tiles {
                    for kk in 0..k4 {
                        let base = (tile * k4 + kk) * 16;
                        for lane in 0..4 {
                            let oc = tile * 4 + lane;
                            packed[base + lane * 4..base + lane * 4 + 4]
                                .copy_from_slice(&weights_rm[oc * in_dim + kk * 4..oc * in_dim + kk * 4 + 4]);
                        }
                    }
                }
                packed
            }
            #[cfg(target_arch = "x86_64")]
            I8Backend::Avx2 => {
                // [out/8, k/2, 8 outputs, 2 weights] per 16-byte load.
                let mut packed = Vec::with_capacity(weights_rm.len());
                for tile in weights_rm.chunks_exact(8 * in_dim) {
                    for k in (0..in_dim).step_by(2) {
                        for row in tile.chunks_exact(in_dim) {
                            packed.extend_from_slice(&row[k..k + 2]);
                        }
                    }
                }
                packed
            }
            I8Backend::Scalar => weights_rm.to_vec(),
        };

        Self {
            in_dim,
            out_dim,
            backend,
            weights,
            scales: scales.to_vec(),
            bias: bias.map(<[f32]>::to_vec),
        }
    }

    /// Input channel dimension `K`.
    #[must_use]
    pub const fn in_dim(&self) -> usize {
        self.in_dim
    }

    /// Output channel dimension `N`.
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        self.out_dim
    }

    #[cfg(test)]
    #[allow(clippy::cast_possible_truncation)]
    fn weights_row_major_for_test(&self, weights_f32: &[f32]) -> Vec<i8> {
        let mut q = vec![0_i8; weights_f32.len()];
        for r in 0..self.out_dim {
            let inv = 1.0_f32 / self.scales[r];
            for c in 0..self.in_dim {
                q[r * self.in_dim + c] =
                    (weights_f32[r * self.in_dim + c] * inv).round().clamp(-127.0_f32, 127.0_f32) as i8;
            }
        }
        q
    }

    /// Returns the per-output-row dequantization scales (`len == out_dim`).
    #[must_use]
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// Returns whether this layer carries a base bias vector.
    #[must_use]
    pub const fn has_bias(&self) -> bool {
        self.bias.is_some()
    }

    /// Quantizes `input[rows, in_dim]` into `xq[rows * in_dim]` / `xs[rows]` and computes
    /// `out[rows, out_dim] = (xq @ W^T) * (xs * ws) + bias` with zero heap allocations.
    ///
    /// # Panics
    ///
    /// Panics if slice dimensions do not match.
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
        self.forward_with_scratch_override(
            input,
            rows,
            output,
            accumulate,
            epilogue,
            xq_scratch,
            xs_scratch,
            None,
            None,
        );
    }

    /// Same as [`Self::forward_with_scratch`], allowing caller-supplied per-output-row scale and bias
    /// overrides (used by zero-MAC `.rvvoice` `FiLM` epilogue folding without copying INT8 weights).
    ///
    /// # Panics
    ///
    /// Panics if slice dimensions or override lengths do not match.
    #[allow(clippy::too_many_arguments, clippy::similar_names)]
    pub fn forward_with_scratch_override(
        &self,
        input: &[f32],
        rows: usize,
        output: &mut [f32],
        accumulate: bool,
        epilogue: Epilogue,
        xq_scratch: &mut [i8],
        xs_scratch: &mut [f32],
        scales_override: Option<&[f32]>,
        bias_override: Option<&[f32]>,
    ) {
        if rows == 0 {
            return;
        }
        let x_len = rows.checked_mul(self.in_dim).expect("i8 input overflow");
        let y_len = rows.checked_mul(self.out_dim).expect("i8 output overflow");
        assert_eq!(input.len(), x_len);
        assert_eq!(output.len(), y_len);
        assert!(xq_scratch.len() >= x_len);
        assert!(xs_scratch.len() >= rows);

        let xq = &mut xq_scratch[..x_len];
        let xs = &mut xs_scratch[..rows];
        quantize_rows_i8(input, xq, xs, rows, self.in_dim);
        self.forward_quantized_override(
            xq,
            xs,
            rows,
            output,
            accumulate,
            epilogue,
            scales_override,
            bias_override,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_quantized_override(
        &self,
        xq: &[i8],
        xs: &[f32],
        rows: usize,
        output: &mut [f32],
        accumulate: bool,
        epilogue: Epilogue,
        scales_override: Option<&[f32]>,
        bias_override: Option<&[f32]>,
    ) {
        if rows == 0 {
            return;
        }
        let x_len = rows.checked_mul(self.in_dim).expect("i8 input overflow");
        let y_len = rows.checked_mul(self.out_dim).expect("i8 output overflow");
        assert_eq!(xq.len(), x_len);
        assert_eq!(xs.len(), rows);
        assert_eq!(output.len(), y_len);
        let eff_scales = scales_override.unwrap_or(&self.scales);
        assert_eq!(eff_scales.len(), self.out_dim);
        let eff_bias = bias_override.or(self.bias.as_deref());
        if let Some(b) = eff_bias {
            assert_eq!(b.len(), self.out_dim);
        }

        match self.backend {
            #[cfg(target_arch = "aarch64")]
            I8Backend::I8mm => {
                // SAFETY: `I8Backend::I8mm` is selected only when `i8mm` was detected at runtime.
                unsafe {
                    aarch64_i8::gemm_w8a8_i8mm(
                        self,
                        xq,
                        xs,
                        rows,
                        output,
                        accumulate,
                        epilogue,
                        eff_scales,
                        eff_bias,
                    );
                }
            }
            #[cfg(target_arch = "aarch64")]
            I8Backend::Dotprod => {
                // SAFETY: `I8Backend::Dotprod` is selected only when `dotprod` was detected at runtime.
                unsafe {
                    aarch64_i8::gemm_w8a8_sdot(
                        self,
                        xq,
                        xs,
                        rows,
                        output,
                        accumulate,
                        epilogue,
                        eff_scales,
                        eff_bias,
                    );
                }
            }
            #[cfg(target_arch = "x86_64")]
            I8Backend::Avx2 => {
                // SAFETY: Avx2 is selected only when AVX2 and FMA were detected at runtime.
                unsafe {
                    gemm_w8a8_avx2(
                        self, xq, xs, rows, output, accumulate, epilogue, eff_scales, eff_bias,
                    );
                }
            }
            I8Backend::Scalar => {
                gemm_w8a8_scalar(
                    self,
                    xq,
                    xs,
                    rows,
                    output,
                    accumulate,
                    epilogue,
                    eff_scales,
                    eff_bias,
                );
            }
        }
    }
}

/// Quantizes each row of `x[rows, k]` to symmetric `i8` (`[-127, 127]`) + `f32` scale.
///
/// # Panics
///
/// Panics if `x`, `xq`, or `xs` lengths do not match `rows` and `k`.
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn quantize_rows_i8(x: &[f32], xq: &mut [i8], xs: &mut [f32], rows: usize, k: usize) {
    let total = rows.checked_mul(k).expect("i8 quantize size overflow");
    assert_eq!(x.len(), total);
    assert_eq!(xq.len(), total);
    assert_eq!(xs.len(), rows);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64; slice lengths verified above.
        unsafe { aarch64_i8::quantize_rows_i8_neon(x, xq, xs, rows, k) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    super::dispatch!({
        for r in 0..rows {
            let src = &x[r * k..(r + 1) * k];
            let max_abs = src.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let scale = (max_abs / 127.0_f32).max(1e-8_f32);
            xs[r] = scale;
            let inv = 1.0_f32 / scale;
            let dst = &mut xq[r * k..(r + 1) * k];
            for (d, &v) in dst.iter_mut().zip(src) {
                *d = (v * inv).round().clamp(-127.0_f32, 127.0_f32) as i8;
            }
        }
    });
}

#[inline]
fn apply_epilogue_scalar(v: f32, epilogue: Epilogue) -> f32 {
    match epilogue {
        Epilogue::None => v,
        Epilogue::Silu => silu_scalar(v),
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
fn gemm_w8a8_avx2(
    layer: &PackedLinearI8,
    xq: &[i8],
    xs: &[f32],
    rows: usize,
    output: &mut [f32],
    accumulate: bool,
    epilogue: Epilogue,
    eff_scales: &[f32],
    eff_bias: Option<&[f32]>,
) {
    use core::arch::x86_64::{
        _mm_loadu_si128, _mm_set1_epi16, _mm256_add_epi32, _mm256_cvtepi8_epi16,
        _mm256_madd_epi16, _mm256_setzero_si256, _mm256_storeu_si256,
    };
    let k = layer.in_dim;
    let n = layer.out_dim;
    let scales = eff_scales.as_chunks::<8>().0;
    let biases = eff_bias.map(|b| b.as_chunks::<8>().0);
    for r in 0..rows {
        let xr = &xq[r * k..(r + 1) * k];
        let sr = xs[r];
        let yr = &mut output[r * n..(r + 1) * n];
        for (tile, dst) in yr.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let wr = &layer.weights[tile * 8 * k..(tile + 1) * 8 * k];
            // Broadcast each input pair across eight outputs. Sign-extend both
            // operands so vpmaddwd forms exact i32 sums without saturation.
            let mut acc = _mm256_setzero_si256();
            for (x, w) in xr.as_chunks::<2>().0.iter().zip(wr.as_chunks::<16>().0) {
                let pair = i16::from_le_bytes(x.map(i8::cast_unsigned));
                let xv = _mm256_cvtepi8_epi16(_mm_set1_epi16(pair));
                // SAFETY: w is exactly 16 bytes and the load permits unaligned addresses.
                let wv = _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(w.as_ptr().cast()) });
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(xv, wv));
            }
            let mut sums = [0_i32; 8];
            // SAFETY: sums has exactly 32 bytes and the store permits unaligned addresses.
            unsafe { _mm256_storeu_si256(sums.as_mut_ptr().cast(), acc) };
            for lane in 0..8 {
                let mut val = (sums[lane] as f32) * (scales[tile][lane] * sr);
                if let Some(bias) = biases {
                    val += bias[tile][lane];
                }
                if accumulate {
                    val += dst[lane];
                }
                dst[lane] = val;
            }
        }
        // Keep transcendental calls out of the vectorized scale/bias loop.
        if epilogue == Epilogue::Silu {
            super::silu_inplace(yr);
        }
    }
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn gemm_w8a8_scalar(
    layer: &PackedLinearI8,
    xq: &[i8],
    xs: &[f32],
    rows: usize,
    output: &mut [f32],
    accumulate: bool,
    epilogue: Epilogue,
    eff_scales: &[f32],
    eff_bias: Option<&[f32]>,
) {
    let k = layer.in_dim;
    let n = layer.out_dim;
    for r in 0..rows {
        let xr = &xq[r * k..(r + 1) * k];
        let sr = xs[r];
        let yr = &mut output[r * n..(r + 1) * n];
        for oc in 0..n {
            let wr = &layer.weights[oc * k..(oc + 1) * k];
            let mut acc: i32 = 0;
            for (&xv, &wv) in xr.iter().zip(wr) {
                acc += i32::from(xv) * i32::from(wv);
            }
            let mut val = (acc as f32) * (eff_scales[oc] * sr);
            if let Some(bias) = eff_bias {
                val += bias[oc];
            }
            if accumulate {
                val += yr[oc];
            }
            yr[oc] = apply_epilogue_scalar(val, epilogue);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod aarch64_i8 {
    use core::arch::aarch64::{
        float32x4_t, int8x16_t, int32x4_t, vabsq_f32, vaddq_f32, vcombine_s8, vcombine_s16,
        vcombine_s32, vcvtaq_s32_f32, vcvtq_f32_s32, vdup_n_s8, vdupq_n_f32, vdupq_n_s32,
        vfmaq_f32, vget_high_s32, vget_low_s32, vld1_s8, vld1q_f32, vld1q_s8, vmaxq_f32,
        vmaxvq_f32, vmulq_f32, vqmovn_s16, vqmovn_s32, vst1q_f32, vst1q_s8,
    };

    use super::{Epilogue, PackedLinearI8, apply_epilogue_scalar};
    use crate::kernels::neon::neon_epilogue_4;

    #[target_feature(enable = "dotprod")]
    #[inline]
    unsafe fn sdot_laneq_s32<const LANE: i32>(
        mut acc: int32x4_t,
        w: int8x16_t,
        x: int8x16_t,
    ) -> int32x4_t {
        // SAFETY: `dotprod` is enabled by the caller's `#[target_feature(enable = "dotprod")]`.
        // `sdot` indexed-lane form uses `v0..v15` for the indexed source operand on AArch64.
        unsafe {
            match LANE {
                0 => core::arch::asm!(
                    "sdot {a:v}.4s, {w:v}.16b, {x:v}.4b[0]",
                    a = inout(vreg) acc,
                    w = in(vreg) w,
                    x = in(vreg_low16) x,
                    options(pure, nomem, nostack),
                ),
                1 => core::arch::asm!(
                    "sdot {a:v}.4s, {w:v}.16b, {x:v}.4b[1]",
                    a = inout(vreg) acc,
                    w = in(vreg) w,
                    x = in(vreg_low16) x,
                    options(pure, nomem, nostack),
                ),
                2 => core::arch::asm!(
                    "sdot {a:v}.4s, {w:v}.16b, {x:v}.4b[2]",
                    a = inout(vreg) acc,
                    w = in(vreg) w,
                    x = in(vreg_low16) x,
                    options(pure, nomem, nostack),
                ),
                _ => core::arch::asm!(
                    "sdot {a:v}.4s, {w:v}.16b, {x:v}.4b[3]",
                    a = inout(vreg) acc,
                    w = in(vreg) w,
                    x = in(vreg_low16) x,
                    options(pure, nomem, nostack),
                ),
            }
        }
        acc
    }

    #[target_feature(enable = "i8mm")]
    #[inline]
    unsafe fn smmla_s32(mut c: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        // SAFETY: `i8mm` is enabled by the caller's `#[target_feature(enable = "i8mm")]`.
        unsafe {
            core::arch::asm!(
                "smmla {c:v}.4s, {a:v}.16b, {b:v}.16b",
                c = inout(vreg) c,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack),
            );
        }
        c
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::cast_possible_truncation)]
    pub(super) unsafe fn quantize_rows_i8_neon(
        x: &[f32],
        xq: &mut [i8],
        xs: &mut [f32],
        rows: usize,
        k: usize,
    ) {
        let xp = x.as_ptr();
        let qp = xq.as_mut_ptr();
        for (r, xs_slot) in xs.iter_mut().enumerate().take(rows) {
            // SAFETY: caller verified `x.len() == rows * k` and `xq.len() == rows * k`.
            unsafe {
                let row = xp.add(r * k);
                let mut vmax = vdupq_n_f32(0.0);
                let mut i = 0;
                while i + 4 <= k {
                    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(row.add(i))));
                    i += 4;
                }
                let mut max_v = vmaxvq_f32(vmax);
                while i < k {
                    max_v = max_v.max((*row.add(i)).abs());
                    i += 1;
                }
                let scale = (max_v / 127.0_f32).max(1e-8_f32);
                *xs_slot = scale;
                let inv = 1.0_f32 / scale;
                let vinv = vdupq_n_f32(inv);
                let dst = qp.add(r * k);
                let mut j = 0;
                while j + 16 <= k {
                    let f0 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row.add(j)), vinv));
                    let f1 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row.add(j + 4)), vinv));
                    let f2 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row.add(j + 8)), vinv));
                    let f3 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(row.add(j + 12)), vinv));
                    let p0 = vcombine_s16(vqmovn_s32(f0), vqmovn_s32(f1));
                    let p1 = vcombine_s16(vqmovn_s32(f2), vqmovn_s32(f3));
                    vst1q_s8(dst.add(j), vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1)));
                    j += 16;
                }
                while j < k {
                    *dst.add(j) = (*row.add(j) * inv).round().clamp(-127.0_f32, 127.0_f32) as i8;
                    j += 1;
                }
            }
        }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn store_4(
        yp: *mut f32,
        acc_i32: int32x4_t,
        scale_v: float32x4_t,
        bias_ptr: Option<*const f32>,
        accumulate: bool,
        epilogue: Epilogue,
    ) {
        // SAFETY: caller guarantees `yp` and `bias_ptr` have at least 4 valid elements.
        unsafe {
            let mut v = vmulq_f32(vcvtq_f32_s32(acc_i32), scale_v);
            if let Some(bp) = bias_ptr {
                v = vaddq_f32(v, vld1q_f32(bp));
            }
            if accumulate {
                v = vaddq_f32(v, vld1q_f32(yp));
            }
            vst1q_f32(yp, neon_epilogue_4(v, epilogue));
        }
    }

    #[target_feature(enable = "neon,i8mm")]
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub(super) unsafe fn gemm_w8a8_i8mm(
        layer: &PackedLinearI8,
        xq: &[i8],
        xs: &[f32],
        rows: usize,
        output: &mut [f32],
        accumulate: bool,
        epilogue: Epilogue,
        eff_scales: &[f32],
        eff_bias: Option<&[f32]>,
    ) {
        let k = layer.in_dim;
        let n = layer.out_dim;
        let k8 = k / 8;
        let xp = xq.as_ptr();
        let wp = layer.weights.as_ptr();
        let ws = eff_scales.as_ptr();
        let bp = eff_bias.map(<[f32]>::as_ptr);
        let yp = output.as_mut_ptr();

        let mut r = 0;
        while r + 2 <= rows {
            // SAFETY: `r + 2 <= rows`, `n % 8 == 0`, `k % 8 == 0`.
            unsafe {
                let s0 = vdupq_n_f32(*xs.get_unchecked(r));
                let s1 = vdupq_n_f32(*xs.get_unchecked(r + 1));
                let xr0 = xp.add(r * k);
                let xr1 = xp.add((r + 1) * k);
                for tile in 0..(n / 8) {
                    let wt = wp.add(tile * k8 * 64);
                    let mut c0 = vdupq_n_s32(0);
                    let mut c1 = vdupq_n_s32(0);
                    let mut c2 = vdupq_n_s32(0);
                    let mut c3 = vdupq_n_s32(0);
                    for kk in 0..k8 {
                        let a = vcombine_s8(vld1_s8(xr0.add(kk * 8)), vld1_s8(xr1.add(kk * 8)));
                        let wb = wt.add(kk * 64);
                        c0 = smmla_s32(c0, a, vld1q_s8(wb));
                        c1 = smmla_s32(c1, a, vld1q_s8(wb.add(16)));
                        c2 = smmla_s32(c2, a, vld1q_s8(wb.add(32)));
                        c3 = smmla_s32(c3, a, vld1q_s8(wb.add(48)));
                    }
                    let r0_lo = vcombine_s32(vget_low_s32(c0), vget_low_s32(c1));
                    let r0_hi = vcombine_s32(vget_low_s32(c2), vget_low_s32(c3));
                    let r1_lo = vcombine_s32(vget_high_s32(c0), vget_high_s32(c1));
                    let r1_hi = vcombine_s32(vget_high_s32(c2), vget_high_s32(c3));
                    let oc = tile * 8;
                    let vw0 = vld1q_f32(ws.add(oc));
                    let vw1 = vld1q_f32(ws.add(oc + 4));
                    let b0 = bp.map(|p| p.add(oc));
                    let b1 = bp.map(|p| p.add(oc + 4));
                    store_4(yp.add(r * n + oc), r0_lo, vmulq_f32(vw0, s0), b0, accumulate, epilogue);
                    store_4(yp.add(r * n + oc + 4), r0_hi, vmulq_f32(vw1, s0), b1, accumulate, epilogue);
                    store_4(yp.add((r + 1) * n + oc), r1_lo, vmulq_f32(vw0, s1), b0, accumulate, epilogue);
                    store_4(yp.add((r + 1) * n + oc + 4), r1_hi, vmulq_f32(vw1, s1), b1, accumulate, epilogue);
                }
            }
            r += 2;
        }
        if r < rows {
            // SAFETY: `r < rows`, `n % 8 == 0`, `k % 8 == 0`.
            unsafe {
                let s0 = vdupq_n_f32(*xs.get_unchecked(r));
                let xr0 = xp.add(r * k);
                for tile in 0..(n / 8) {
                    let wt = wp.add(tile * k8 * 64);
                    let mut c0 = vdupq_n_s32(0);
                    let mut c1 = vdupq_n_s32(0);
                    let mut c2 = vdupq_n_s32(0);
                    let mut c3 = vdupq_n_s32(0);
                    for kk in 0..k8 {
                        let x8 = vld1_s8(xr0.add(kk * 8));
                        let a = vcombine_s8(x8, x8);
                        let wb = wt.add(kk * 64);
                        c0 = smmla_s32(c0, a, vld1q_s8(wb));
                        c1 = smmla_s32(c1, a, vld1q_s8(wb.add(16)));
                        c2 = smmla_s32(c2, a, vld1q_s8(wb.add(32)));
                        c3 = smmla_s32(c3, a, vld1q_s8(wb.add(48)));
                    }
                    let r0_lo = vcombine_s32(vget_low_s32(c0), vget_low_s32(c1));
                    let r0_hi = vcombine_s32(vget_low_s32(c2), vget_low_s32(c3));
                    let oc = tile * 8;
                    let vw0 = vld1q_f32(ws.add(oc));
                    let vw1 = vld1q_f32(ws.add(oc + 4));
                    let b0 = bp.map(|p| p.add(oc));
                    let b1 = bp.map(|p| p.add(oc + 4));
                    store_4(yp.add(r * n + oc), r0_lo, vmulq_f32(vw0, s0), b0, accumulate, epilogue);
                    store_4(yp.add(r * n + oc + 4), r0_hi, vmulq_f32(vw1, s0), b1, accumulate, epilogue);
                }
            }
        }
        let _ = (vfmaq_f32, apply_epilogue_scalar);
    }

    #[target_feature(enable = "neon,dotprod")]
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub(super) unsafe fn gemm_w8a8_sdot(
        layer: &PackedLinearI8,
        xq: &[i8],
        xs: &[f32],
        rows: usize,
        output: &mut [f32],
        accumulate: bool,
        epilogue: Epilogue,
        eff_scales: &[f32],
        eff_bias: Option<&[f32]>,
    ) {
        let k = layer.in_dim;
        let n = layer.out_dim;
        let k4 = k / 4;
        let xp = xq.as_ptr();
        let wp = layer.weights.as_ptr();
        let ws = eff_scales.as_ptr();
        let bp = eff_bias.map(<[f32]>::as_ptr);
        let yp = output.as_mut_ptr();

        let mut r = 0;
        while r + 4 <= rows {
            // SAFETY: `r + 4 <= rows`, `n % 4 == 0`, `k % 4 == 0`.
            unsafe {
                let s0 = vdupq_n_f32(*xs.get_unchecked(r));
                let s1 = vdupq_n_f32(*xs.get_unchecked(r + 1));
                let s2 = vdupq_n_f32(*xs.get_unchecked(r + 2));
                let s3 = vdupq_n_f32(*xs.get_unchecked(r + 3));
                let xr0 = xp.add(r * k);
                let xr1 = xp.add((r + 1) * k);
                let xr2 = xp.add((r + 2) * k);
                let xr3 = xp.add((r + 3) * k);
                for tile in 0..(n / 4) {
                    let wt = wp.add(tile * k * 4);
                    let mut a0 = vdupq_n_s32(0);
                    let mut a1 = vdupq_n_s32(0);
                    let mut a2 = vdupq_n_s32(0);
                    let mut a3 = vdupq_n_s32(0);
                    let mut kk = 0;
                    while kk + 4 <= k4 {
                        let x0 = vld1q_s8(xr0.add(kk * 4));
                        let x1 = vld1q_s8(xr1.add(kk * 4));
                        let x2 = vld1q_s8(xr2.add(kk * 4));
                        let x3 = vld1q_s8(xr3.add(kk * 4));
                        macro_rules! step {
                            ($d:expr) => {
                                let wv = vld1q_s8(wt.add((kk + $d) * 16));
                                a0 = sdot_laneq_s32::<$d>(a0, wv, x0);
                                a1 = sdot_laneq_s32::<$d>(a1, wv, x1);
                                a2 = sdot_laneq_s32::<$d>(a2, wv, x2);
                                a3 = sdot_laneq_s32::<$d>(a3, wv, x3);
                            };
                        }
                        step!(0);
                        step!(1);
                        step!(2);
                        step!(3);
                        kk += 4;
                    }
                    if kk + 2 <= k4 {
                        // `k % 8 == 0` => remaining `k4 - kk` is 0 or 2 (`8` bytes). One in-bounds 8-byte load per row!
                        let x0 = vcombine_s8(vld1_s8(xr0.add(kk * 4)), vdup_n_s8(0));
                        let x1 = vcombine_s8(vld1_s8(xr1.add(kk * 4)), vdup_n_s8(0));
                        let x2 = vcombine_s8(vld1_s8(xr2.add(kk * 4)), vdup_n_s8(0));
                        let x3 = vcombine_s8(vld1_s8(xr3.add(kk * 4)), vdup_n_s8(0));
                        let w0 = vld1q_s8(wt.add(kk * 16));
                        let w1 = vld1q_s8(wt.add((kk + 1) * 16));
                        a0 = sdot_laneq_s32::<0>(a0, w0, x0);
                        a1 = sdot_laneq_s32::<0>(a1, w0, x1);
                        a2 = sdot_laneq_s32::<0>(a2, w0, x2);
                        a3 = sdot_laneq_s32::<0>(a3, w0, x3);
                        a0 = sdot_laneq_s32::<1>(a0, w1, x0);
                        a1 = sdot_laneq_s32::<1>(a1, w1, x1);
                        a2 = sdot_laneq_s32::<1>(a2, w1, x2);
                        a3 = sdot_laneq_s32::<1>(a3, w1, x3);
                    }
                    let oc = tile * 4;
                    let vw = vld1q_f32(ws.add(oc));
                    let b0 = bp.map(|p| p.add(oc));
                    store_4(yp.add(r * n + oc), a0, vmulq_f32(vw, s0), b0, accumulate, epilogue);
                    store_4(yp.add((r + 1) * n + oc), a1, vmulq_f32(vw, s1), b0, accumulate, epilogue);
                    store_4(yp.add((r + 2) * n + oc), a2, vmulq_f32(vw, s2), b0, accumulate, epilogue);
                    store_4(yp.add((r + 3) * n + oc), a3, vmulq_f32(vw, s3), b0, accumulate, epilogue);
                }
            }
            r += 4;
        }
        while r < rows {
            // SAFETY: `r < rows`, `n % 4 == 0`, `k % 8 == 0`.
            unsafe {
                let sr = vdupq_n_f32(*xs.get_unchecked(r));
                let xr = xp.add(r * k);
                for tile in 0..(n / 4) {
                    let wt = wp.add(tile * k * 4);
                    let mut a0 = vdupq_n_s32(0);
                    let mut kk = 0;
                    while kk + 4 <= k4 {
                        let xv = vld1q_s8(xr.add(kk * 4));
                        a0 = sdot_laneq_s32::<0>(a0, vld1q_s8(wt.add(kk * 16)), xv);
                        a0 = sdot_laneq_s32::<1>(a0, vld1q_s8(wt.add((kk + 1) * 16)), xv);
                        a0 = sdot_laneq_s32::<2>(a0, vld1q_s8(wt.add((kk + 2) * 16)), xv);
                        a0 = sdot_laneq_s32::<3>(a0, vld1q_s8(wt.add((kk + 3) * 16)), xv);
                        kk += 4;
                    }
                    if kk + 2 <= k4 {
                        let xv = vcombine_s8(vld1_s8(xr.add(kk * 4)), vdup_n_s8(0));
                        a0 = sdot_laneq_s32::<0>(a0, vld1q_s8(wt.add(kk * 16)), xv);
                        a0 = sdot_laneq_s32::<1>(a0, vld1q_s8(wt.add((kk + 1) * 16)), xv);
                    }
                    let oc = tile * 4;
                    let vw = vld1q_f32(ws.add(oc));
                    let b0 = bp.map(|p| p.add(oc));
                    store_4(yp.add(r * n + oc), a0, vmulq_f32(vw, sr), b0, accumulate, epilogue);
                }
            }
            r += 1;
        }
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use super::*;
    use crate::kernels::PackedLinear;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_w8a8_matches_portable_bits() {
        if !crate::kernels::avx2_test_available() {
            return;
        }
        let (rows, n) = (3, 24);
        let scales: Vec<_> = (1..=n).map(|i| i as f32 / 977.0).collect();
        let bias: Vec<_> = (0..n).map(|i| i as f32 / 31.0 - 0.5).collect();
        for k in [8, 16, 24, 448] {
            let weights: Vec<i8> = (i8::MIN..=i8::MAX).cycle().take(n * k).collect();
            let fast = PackedLinearI8::pack_i8(&weights, &scales, None, n, k);
            assert_eq!(fast.backend, I8Backend::Avx2);
            let reference = PackedLinearI8::pack_i8_with_backend(
                &weights, &scales, None, n, k, I8Backend::Scalar,
            );
            // Exactly representable scale 1.0, including halfway cases and both extrema.
            let input = [-127.0, 127.0, -4.5, 0.5, 1.5, -0.5, 0.0, 23.3].repeat(rows * k / 8);
            let quantized = [-127, 127, -5, 1, 2, -1, 0, 23].repeat(rows * k / 8);
            let mut xq = vec![0_i8; rows * k];
            let mut xs = vec![0.0_f32; rows];
            for (accumulate, epilogue) in [(false, Epilogue::None), (true, Epilogue::Silu)] {
                let mut expected = vec![0.375; rows * n];
                let mut got = expected.clone();
                reference.forward_quantized_override(
                    &quantized, &[1.0; 3], rows, &mut expected, accumulate, epilogue, None, Some(&bias),
                );
                fast.forward_with_scratch_override(
                    &input, rows, &mut got, accumulate, epilogue, &mut xq, &mut xs, None, Some(&bias),
                );
                assert_eq!(xq, quantized);
                assert!(xs.iter().all(|s| s.to_bits() == 1.0_f32.to_bits()));
                for (a, b) in got.iter().zip(&expected) {
                    assert_eq!(a.to_bits(), b.to_bits(), "k={k}, epilogue={epilogue:?}");
                }
            }
        }
    }

    #[test]
    fn w8a8_matches_fp32_and_backends_agree() {
        // Test both k % 16 == 0 (32, 48) and k % 16 == 8 (24: waveform head 2D ConvNeXt pw1)
        // across every row remainder class and every runtime-supported backend (including forced dotprod!).
        #[allow(unused_mut)]
        let mut backends = vec![I8Backend::Scalar];
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                backends.push(I8Backend::Dotprod);
            }
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                backends.push(I8Backend::I8mm);
            }
        }

        #[cfg(target_arch = "x86_64")]
        if crate::kernels::has_avx2_fma() {
            backends.push(I8Backend::Avx2);
        }

        for &(out_dim, in_dim) in &[(48_usize, 24_usize), (24, 48), (48, 32)] {
            let w_f32: Vec<f32> = (0..out_dim * in_dim)
                .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.01)
                .collect();
            let bias: Vec<f32> = (0..out_dim).map(|i| (i as f32 - 24.0) * 0.02).collect();

            let fp32 = PackedLinear::pack(&w_f32, Some(&bias), out_dim, in_dim);
            let default_layer = PackedLinearI8::pack_from_f32(&w_f32, Some(&bias), out_dim, in_dim);
            let w_i8 = default_layer.weights_row_major_for_test(&w_f32);

            let scalar_layer = PackedLinearI8::pack_i8_with_backend(
                &w_i8,
                &default_layer.scales,
                Some(&bias),
                out_dim,
                in_dim,
                I8Backend::Scalar,
            );

            for &rows in &[1_usize, 2, 3, 4, 5, 7, 16, 257] {
                let x: Vec<f32> = (0..rows * in_dim)
                    .map(|i| (((i * 19 + 7) % 83) as f32 - 41.0) * 0.03)
                    .collect();
                let mut y_fp32 = vec![0.1_f32; rows * out_dim];
                let mut y_ref = vec![0.1_f32; rows * out_dim];
                let mut xq = vec![0_i8; rows * in_dim];
                let mut xs = vec![0.0_f32; rows];
                fp32.forward(&x, rows, &mut y_fp32, true, Epilogue::Silu);
                scalar_layer.forward_with_scratch(
                    &x,
                    rows,
                    &mut y_ref,
                    true,
                    Epilogue::Silu,
                    &mut xq,
                    &mut xs,
                );
                let fp32_err = y_fp32
                    .iter()
                    .zip(&y_ref)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    fp32_err < 0.03,
                    "shape=({out_dim},{in_dim}) rows={rows} fp32_err={fp32_err}"
                );

                for &backend in &backends {
                    let layer = PackedLinearI8::pack_i8_with_backend(
                        &w_i8,
                        &default_layer.scales,
                        Some(&bias),
                        out_dim,
                        in_dim,
                        backend,
                    );
                    let mut y_got = vec![0.1_f32; rows * out_dim];
                    layer.forward_with_scratch(
                        &x,
                        rows,
                        &mut y_got,
                        true,
                        Epilogue::Silu,
                        &mut xq,
                        &mut xs,
                    );
                    let backend_err = y_ref
                        .iter()
                        .zip(&y_got)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        backend_err < 1e-5,
                        "backend={backend:?} shape=({out_dim},{in_dim}) rows={rows} err={backend_err}"
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "MAX_IN_DIM")]
    fn packed_linear_i8_rejects_in_dim_above_i32_accumulator_safe_limit() {
        let in_dim = PackedLinearI8::MAX_IN_DIM + 8;
        let w = vec![127_i8; 8 * in_dim];
        let s = vec![1.0_f32; 8];
        let _ = PackedLinearI8::pack_i8(&w, &s, None, 8, in_dim);
    }
}
