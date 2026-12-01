//! `AArch64` NEON FP32 microkernels for packed TM GEMM, depthwise 1D convolution, and `RMSNorm`.

use core::arch::aarch64::{
    float32x4_t, vabsq_f32, vaddq_f32, vaddq_s32, vaddvq_f32, vbslq_f32, vcgeq_f32, vcltq_f32,
    vcvtq_s32_f32, vdivq_f32, vdupq_n_f32, vdupq_n_s32, vfmaq_f32, vfmaq_laneq_f32, vfmsq_f32,
    vld1q_f32, vmaxq_f32, vminq_f32, vmulq_f32, vnegq_f32, vreinterpretq_f32_s32, vrndnq_f32,
    vshlq_n_s32, vst1q_f32,
};

use super::{Epilogue, PackedLinear, silu_scalar};

#[inline]
fn apply_epilogue_scalar(v: f32, epilogue: Epilogue) -> f32 {
    match epilogue {
        Epilogue::None => v,
        Epilogue::Silu => silu_scalar(v),
    }
}

/// Fast 4-wide NEON `exp(x)` for non-positive inputs `x <= 0` via Cody-Waite `ln(2)` reduction +
/// degree-5 polynomial (`|exp(x) - exp_f64(x)| / exp_f64(x) < 3e-7` over `[-87.3, 0.0]`, exact
/// `0.0` for `x < -87.33654`).
///
/// # Safety
///
/// Requires `AArch64` Advanced SIMD (`neon`).
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::excessive_precision, clippy::many_single_char_names)]
unsafe fn neon_exp_nonpos_4(x: float32x4_t) -> float32x4_t {
    const INV_LN2: f32 = core::f32::consts::LOG2_E;
    const LN2_HI: f32 = f32::from_bits(0x3f31_7200); // 0.693145751953125
    const LN2_LO: f32 = f32::from_bits(0x35bf_be8e); // 1.428606765330187e-6
    // ln(2^-126) = -87.33654475: smallest normal binary32 power of 2 without subnormal underflow.
    const MIN_X: f32 = -87.336_54_f32;
    const C2: f32 = 0.5_f32;
    const C3: f32 = 0.166_666_67_f32;
    const C4: f32 = 0.041_666_668_f32;
    const C5: f32 = 0.008_333_334_f32;
    const C6: f32 = 0.001_388_889_f32;

    let min_v = vdupq_n_f32(MIN_X);
    let in_range = vcgeq_f32(x, min_v);
    let xc = vmaxq_f32(vminq_f32(x, vdupq_n_f32(0.0)), min_v);
    let n = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(INV_LN2)));
    let r = vfmsq_f32(xc, n, vdupq_n_f32(LN2_HI));
    let r = vfmsq_f32(r, n, vdupq_n_f32(LN2_LO));

    let p = vfmaq_f32(vdupq_n_f32(C5), r, vdupq_n_f32(C6));
    let p = vfmaq_f32(vdupq_n_f32(C4), r, p);
    let p = vfmaq_f32(vdupq_n_f32(C3), r, p);
    let p = vfmaq_f32(vdupq_n_f32(C2), r, p);
    let poly = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0), r), vmulq_f32(r, r), p);

    let ni = vcvtq_s32_f32(n);
    let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ni, vdupq_n_s32(127))));
    let raw = vmulq_f32(poly, pow2n);
    vbslq_f32(in_range, raw, vdupq_n_f32(0.0))
}

/// Evaluates `x * sigmoid(gate)` across 4 lanes using only non-positive `exp(-|gate|)`, preserving
/// exact saturation (`-0.0` for `gate < -87.33654`, `x` for `gate > 87.33654`) across the entire
/// `f32` range including `±f32::MAX`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn neon_gated_mul_4(x: float32x4_t, gate: float32x4_t) -> float32x4_t {
    const NEG_SAT: f32 = -87.336_54_f32;
    let e = unsafe { neon_exp_nonpos_4(vnegq_f32(vabsq_f32(gate))) };
    let denom = vaddq_f32(vdupq_n_f32(1.0), e);
    let ge_zero = vcgeq_f32(gate, vdupq_n_f32(0.0));
    let neg_sat = vcltq_f32(gate, vdupq_n_f32(NEG_SAT));
    let num = vbslq_f32(ge_zero, x, vmulq_f32(x, e));
    let out = vdivq_f32(num, denom);
    vbslq_f32(neg_sat, vdupq_n_f32(-0.0), out)
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) unsafe fn neon_epilogue_4(v: float32x4_t, epilogue: Epilogue) -> float32x4_t {
    match epilogue {
        Epilogue::None => v,
        Epilogue::Silu => unsafe { neon_gated_mul_4(v, v) },
    }
}


pub(super) fn packed_linear_neon(
    layer: &PackedLinear,
    input: &[f32],
    rows: usize,
    output: &mut [f32],
    accumulate: bool,
    epilogue: Epilogue,
) {
    // SAFETY: Advanced SIMD is mandatory on AArch64; slice bounds are verified in `kernels::mod`.
    unsafe { packed_linear_impl(layer, input, rows, output, accumulate, epilogue) }
}

/// Time-major packed GEMM (`16 Cout x 4 rows` and `8 Cout x 4 rows` NEON microkernels).
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_lines, clippy::similar_names)]
unsafe fn packed_linear_impl(
    layer: &PackedLinear,
    input: &[f32],
    rows: usize,
    output: &mut [f32],
    accumulate: bool,
    epilogue: Epilogue,
) {
    let k_dim = layer.in_dim;
    let out_dim = layer.out_dim;
    let tiles = layer.out_pad8 / 8;
    let x_ptr = input.as_ptr();
    let w_base = layer.weights.as_ptr();

    let mut r = 0;
    // 4-row main loop.
    while r + 4 <= rows {
        let mut tile = 0;
        // 16-output x 4-row kernel (16 accumulators + 4 weights + 4 inputs = 24 regs).
        while tile + 2 <= tiles && (tile + 2) * 8 <= out_dim {
            let oc = tile * 8;
            let wt0 = w_base.wrapping_add(tile * k_dim * 8);
            let wt1 = w_base.wrapping_add((tile + 1) * k_dim * 8);
            let (mut c00, mut c01, mut c02, mut c03);
            let (mut c10, mut c11, mut c12, mut c13);
            let (mut c20, mut c21, mut c22, mut c23);
            let (mut c30, mut c31, mut c32, mut c33);
            // SAFETY: `r + 4 <= rows` and `oc + 16 <= out_dim`.
            unsafe {
                let (b0, b1, b2, b3) = if let Some(bias) = &layer.bias {
                    let bp = bias.as_ptr().add(oc);
                    (
                        vld1q_f32(bp),
                        vld1q_f32(bp.add(4)),
                        vld1q_f32(bp.add(8)),
                        vld1q_f32(bp.add(12)),
                    )
                } else {
                    let z = vdupq_n_f32(0.0);
                    (z, z, z, z)
                };
                if accumulate {
                    let y0 = output.as_ptr().add(r * out_dim + oc);
                    let y1 = output.as_ptr().add((r + 1) * out_dim + oc);
                    let y2 = output.as_ptr().add((r + 2) * out_dim + oc);
                    let y3 = output.as_ptr().add((r + 3) * out_dim + oc);
                    c00 = vaddq_f32(vld1q_f32(y0), b0);
                    c01 = vaddq_f32(vld1q_f32(y0.add(4)), b1);
                    c02 = vaddq_f32(vld1q_f32(y0.add(8)), b2);
                    c03 = vaddq_f32(vld1q_f32(y0.add(12)), b3);
                    c10 = vaddq_f32(vld1q_f32(y1), b0);
                    c11 = vaddq_f32(vld1q_f32(y1.add(4)), b1);
                    c12 = vaddq_f32(vld1q_f32(y1.add(8)), b2);
                    c13 = vaddq_f32(vld1q_f32(y1.add(12)), b3);
                    c20 = vaddq_f32(vld1q_f32(y2), b0);
                    c21 = vaddq_f32(vld1q_f32(y2.add(4)), b1);
                    c22 = vaddq_f32(vld1q_f32(y2.add(8)), b2);
                    c23 = vaddq_f32(vld1q_f32(y2.add(12)), b3);
                    c30 = vaddq_f32(vld1q_f32(y3), b0);
                    c31 = vaddq_f32(vld1q_f32(y3.add(4)), b1);
                    c32 = vaddq_f32(vld1q_f32(y3.add(8)), b2);
                    c33 = vaddq_f32(vld1q_f32(y3.add(12)), b3);
                } else {
                    c00 = b0;
                    c01 = b1;
                    c02 = b2;
                    c03 = b3;
                    c10 = b0;
                    c11 = b1;
                    c12 = b2;
                    c13 = b3;
                    c20 = b0;
                    c21 = b1;
                    c22 = b2;
                    c23 = b3;
                    c30 = b0;
                    c31 = b1;
                    c32 = b2;
                    c33 = b3;
                }
                let xr0 = x_ptr.add(r * k_dim);
                let xr1 = x_ptr.add((r + 1) * k_dim);
                let xr2 = x_ptr.add((r + 2) * k_dim);
                let xr3 = x_ptr.add((r + 3) * k_dim);
                let mut k = 0;
                while k + 4 <= k_dim {
                    let xv0 = vld1q_f32(xr0.add(k));
                    let xv1 = vld1q_f32(xr1.add(k));
                    let xv2 = vld1q_f32(xr2.add(k));
                    let xv3 = vld1q_f32(xr3.add(k));
                    macro_rules! step_k {
                        ($dk:expr, $lane:expr) => {
                            let kk = k + $dk;
                            let w0 = vld1q_f32(wt0.add(kk * 8));
                            let w1 = vld1q_f32(wt0.add(kk * 8 + 4));
                            let w2 = vld1q_f32(wt1.add(kk * 8));
                            let w3 = vld1q_f32(wt1.add(kk * 8 + 4));
                            c00 = vfmaq_laneq_f32::<$lane>(c00, w0, xv0);
                            c01 = vfmaq_laneq_f32::<$lane>(c01, w1, xv0);
                            c02 = vfmaq_laneq_f32::<$lane>(c02, w2, xv0);
                            c03 = vfmaq_laneq_f32::<$lane>(c03, w3, xv0);
                            c10 = vfmaq_laneq_f32::<$lane>(c10, w0, xv1);
                            c11 = vfmaq_laneq_f32::<$lane>(c11, w1, xv1);
                            c12 = vfmaq_laneq_f32::<$lane>(c12, w2, xv1);
                            c13 = vfmaq_laneq_f32::<$lane>(c13, w3, xv1);
                            c20 = vfmaq_laneq_f32::<$lane>(c20, w0, xv2);
                            c21 = vfmaq_laneq_f32::<$lane>(c21, w1, xv2);
                            c22 = vfmaq_laneq_f32::<$lane>(c22, w2, xv2);
                            c23 = vfmaq_laneq_f32::<$lane>(c23, w3, xv2);
                            c30 = vfmaq_laneq_f32::<$lane>(c30, w0, xv3);
                            c31 = vfmaq_laneq_f32::<$lane>(c31, w1, xv3);
                            c32 = vfmaq_laneq_f32::<$lane>(c32, w2, xv3);
                            c33 = vfmaq_laneq_f32::<$lane>(c33, w3, xv3);
                        };
                    }
                    step_k!(0, 0);
                    step_k!(1, 1);
                    step_k!(2, 2);
                    step_k!(3, 3);
                    k += 4;
                }
                while k < k_dim {
                    let w0 = vld1q_f32(wt0.add(k * 8));
                    let w1 = vld1q_f32(wt0.add(k * 8 + 4));
                    let w2 = vld1q_f32(wt1.add(k * 8));
                    let w3 = vld1q_f32(wt1.add(k * 8 + 4));

                    let x0 = vdupq_n_f32(*xr0.add(k));
                    c00 = vfmaq_f32(c00, x0, w0);
                    c01 = vfmaq_f32(c01, x0, w1);
                    c02 = vfmaq_f32(c02, x0, w2);
                    c03 = vfmaq_f32(c03, x0, w3);

                    let x1 = vdupq_n_f32(*xr1.add(k));
                    c10 = vfmaq_f32(c10, x1, w0);
                    c11 = vfmaq_f32(c11, x1, w1);
                    c12 = vfmaq_f32(c12, x1, w2);
                    c13 = vfmaq_f32(c13, x1, w3);

                    let x2 = vdupq_n_f32(*xr2.add(k));
                    c20 = vfmaq_f32(c20, x2, w0);
                    c21 = vfmaq_f32(c21, x2, w1);
                    c22 = vfmaq_f32(c22, x2, w2);
                    c23 = vfmaq_f32(c23, x2, w3);

                    let x3 = vdupq_n_f32(*xr3.add(k));
                    c30 = vfmaq_f32(c30, x3, w0);
                    c31 = vfmaq_f32(c31, x3, w1);
                    c32 = vfmaq_f32(c32, x3, w2);
                    c33 = vfmaq_f32(c33, x3, w3);
                    k += 1;
                }
                let rows_out = [
                    (0usize, c00, c01, c02, c03),
                    (1, c10, c11, c12, c13),
                    (2, c20, c21, c22, c23),
                    (3, c30, c31, c32, c33),
                ];
                for (dr, v0, v1, v2, v3) in rows_out {
                    let yp = output.as_mut_ptr().add((r + dr) * out_dim + oc);
                    if epilogue == Epilogue::None {
                        vst1q_f32(yp, v0);
                        vst1q_f32(yp.add(4), v1);
                        vst1q_f32(yp.add(8), v2);
                        vst1q_f32(yp.add(12), v3);
                    } else {
                        vst1q_f32(yp, neon_epilogue_4(v0, epilogue));
                        vst1q_f32(yp.add(4), neon_epilogue_4(v1, epilogue));
                        vst1q_f32(yp.add(8), neon_epilogue_4(v2, epilogue));
                        vst1q_f32(yp.add(12), neon_epilogue_4(v3, epilogue));
                    }
                }
            }
            tile += 2;
        }
        // Remaining 8-output tile(s) (handles odd tiles and partial tail tiles).
        while tile < tiles {
            let oc = tile * 8;
            let wt = w_base.wrapping_add(tile * k_dim * 8);
            for dr in 0..4 {
                let row = r + dr;
                // SAFETY: `row < rows` and `tile < tiles`.
                unsafe {
                    let (mut a0, mut a1) = if let Some(bias) = &layer.bias {
                        let bp = bias.as_ptr().add(oc);
                        (vld1q_f32(bp), vld1q_f32(bp.add(4)))
                    } else {
                        (vdupq_n_f32(0.0), vdupq_n_f32(0.0))
                    };
                    if accumulate {
                        let mut cur = [0.0_f32; 8];
                        for lane in 0..8 {
                            if oc + lane < out_dim {
                                cur[lane] = output[row * out_dim + oc + lane];
                            }
                        }
                        a0 = vaddq_f32(a0, vld1q_f32(cur.as_ptr()));
                        a1 = vaddq_f32(a1, vld1q_f32(cur.as_ptr().add(4)));
                    }
                    let xr = x_ptr.add(row * k_dim);
                    for k in 0..k_dim {
                        let xv = vdupq_n_f32(*xr.add(k));
                        a0 = vfmaq_f32(a0, xv, vld1q_f32(wt.add(k * 8)));
                        a1 = vfmaq_f32(a1, xv, vld1q_f32(wt.add(k * 8 + 4)));
                    }
                    let mut tmp = [0.0_f32; 8];
                    vst1q_f32(tmp.as_mut_ptr(), a0);
                    vst1q_f32(tmp.as_mut_ptr().add(4), a1);
                    for (lane, &val) in tmp.iter().enumerate() {
                        if oc + lane < out_dim {
                            output[row * out_dim + oc + lane] =
                                apply_epilogue_scalar(val, epilogue);
                        }
                    }
                }
            }
            tile += 1;
        }
        r += 4;
    }

    // Remainder rows (0..3 rows).
    while r < rows {
        for tile in 0..tiles {
            let oc = tile * 8;
            let wt = w_base.wrapping_add(tile * k_dim * 8);
            // SAFETY: `r < rows` and `tile < tiles`.
            unsafe {
                let (mut a0, mut a1) = if let Some(bias) = &layer.bias {
                    let bp = bias.as_ptr().add(oc);
                    (vld1q_f32(bp), vld1q_f32(bp.add(4)))
                } else {
                    (vdupq_n_f32(0.0), vdupq_n_f32(0.0))
                };
                if accumulate {
                    let mut cur = [0.0_f32; 8];
                    for lane in 0..8 {
                        if oc + lane < out_dim {
                            cur[lane] = output[r * out_dim + oc + lane];
                        }
                    }
                    a0 = vaddq_f32(a0, vld1q_f32(cur.as_ptr()));
                    a1 = vaddq_f32(a1, vld1q_f32(cur.as_ptr().add(4)));
                }
                let xr = x_ptr.add(r * k_dim);
                for k in 0..k_dim {
                    let xv = vdupq_n_f32(*xr.add(k));
                    a0 = vfmaq_f32(a0, xv, vld1q_f32(wt.add(k * 8)));
                    a1 = vfmaq_f32(a1, xv, vld1q_f32(wt.add(k * 8 + 4)));
                }
                let mut tmp = [0.0_f32; 8];
                vst1q_f32(tmp.as_mut_ptr(), a0);
                vst1q_f32(tmp.as_mut_ptr().add(4), a1);
                for (lane, &val) in tmp.iter().enumerate() {
                    if oc + lane < out_dim {
                        output[r * out_dim + oc + lane] = apply_epilogue_scalar(val, epilogue);
                    }
                }
            }
        }
        r += 1;
    }
}

pub(super) fn rmsnorm_unit_rows_neon(
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    dim: usize,
    eps: f32,
) {
    // SAFETY: Advanced SIMD is mandatory on AArch64; slice bounds are verified in `kernels::mod`.
    unsafe { rmsnorm_unit_rows_impl(input, output, rows, dim, eps) }
}

#[target_feature(enable = "neon")]
unsafe fn rmsnorm_unit_rows_impl(
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    dim: usize,
    eps: f32,
) {
    let vec_end = dim / 4 * 4;
    #[allow(clippy::cast_precision_loss)]
    let inv_dim = 1.0_f32 / (dim as f32);
    for r in 0..rows {
        let src = input.as_ptr().wrapping_add(r * dim);
        let dst = output.as_mut_ptr().wrapping_add(r * dim);
        let mut acc = vdupq_n_f32(0.0);
        let mut c = 0;
        while c < vec_end {
            // SAFETY: `c + 4 <= dim`.
            unsafe {
                let v = vld1q_f32(src.add(c));
                acc = vfmaq_f32(acc, v, v);
            }
            c += 4;
        }
        let mut sum_sq = vaddvq_f32(acc);
        while c < dim {
            // SAFETY: `c < dim`.
            unsafe {
                let v = *src.add(c);
                sum_sq = v.mul_add(v, sum_sq);
            }
            c += 1;
        }
        let inv = 1.0_f32 / (sum_sq * inv_dim + eps).sqrt();
        let vinv = vdupq_n_f32(inv);
        c = 0;
        while c < vec_end {
            // SAFETY: `c + 4 <= dim`.
            unsafe {
                vst1q_f32(dst.add(c), vmulq_f32(vld1q_f32(src.add(c)), vinv));
            }
            c += 4;
        }
        while c < dim {
            // SAFETY: `c < dim`.
            unsafe {
                *dst.add(c) = *src.add(c) * inv;
            }
            c += 1;
        }
    }
}


#[allow(clippy::too_many_arguments)]
pub(super) fn depthwise_conv1d_tm_neon(
    input_with_hist: &[f32],
    output: &mut [f32],
    frames: usize,
    ch: usize,
    kernel: usize,
    dilation: usize,
    weights_tap_major: &[f32],
    bias: Option<&[f32]>,
) {
    // SAFETY: Advanced SIMD is mandatory on AArch64; slice bounds are verified in `kernels::mod`.
    unsafe {
        depthwise_conv1d_tm_impl(
            input_with_hist,
            output,
            frames,
            ch,
            kernel,
            dilation,
            weights_tap_major,
            bias,
        );
    }
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn depthwise_conv1d_tm_impl(
    input_with_hist: &[f32],
    output: &mut [f32],
    frames: usize,
    ch: usize,
    kernel: usize,
    dilation: usize,
    weights_tap_major: &[f32],
    bias: Option<&[f32]>,
) {
    let tiles16 = ch / 16 * 16;
    let x_ptr = input_with_hist.as_ptr();
    let w_ptr = weights_tap_major.as_ptr();
    let y_ptr = output.as_mut_ptr();

    for t in 0..frames {
        let mut c = 0;
        while c < tiles16 {
            // SAFETY: `c + 16 <= ch` and `t < frames`.
            unsafe {
                let (mut a0, mut a1, mut a2, mut a3) = if let Some(b) = bias {
                    let bp = b.as_ptr().add(c);
                    (
                        vld1q_f32(bp),
                        vld1q_f32(bp.add(4)),
                        vld1q_f32(bp.add(8)),
                        vld1q_f32(bp.add(12)),
                    )
                } else {
                    let z = vdupq_n_f32(0.0);
                    (z, z, z, z)
                };
                for tap in 0..kernel {
                    let xp = x_ptr.add((t + tap * dilation) * ch + c);
                    let wp = w_ptr.add(tap * ch + c);
                    a0 = vfmaq_f32(a0, vld1q_f32(xp), vld1q_f32(wp));
                    a1 = vfmaq_f32(a1, vld1q_f32(xp.add(4)), vld1q_f32(wp.add(4)));
                    a2 = vfmaq_f32(a2, vld1q_f32(xp.add(8)), vld1q_f32(wp.add(8)));
                    a3 = vfmaq_f32(a3, vld1q_f32(xp.add(12)), vld1q_f32(wp.add(12)));
                }
                let yp = y_ptr.add(t * ch + c);
                vst1q_f32(yp, a0);
                vst1q_f32(yp.add(4), a1);
                vst1q_f32(yp.add(8), a2);
                vst1q_f32(yp.add(12), a3);
            }
            c += 16;
        }
        while c < ch {
            let mut acc = bias.map_or(0.0, |b| b[c]);
            for tap in 0..kernel {
                acc = input_with_hist[(t + tap * dilation) * ch + c]
                    .mul_add(weights_tap_major[tap * ch + c], acc);
            }
            output[t * ch + c] = acc;
            c += 1;
        }
    }
}
