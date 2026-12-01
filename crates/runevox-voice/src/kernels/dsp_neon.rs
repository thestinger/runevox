//! `AArch64` NEON DSP microkernels for `RuneVox` v8 `H1024Full513Slim` (`44.1 kHz`):
//! 1. Real-packed `256`-pt and `512`-pt complex FFT / iFFT (`512`-pt and `1024`-pt real signals).
//! 2. Causal 2D depthwise conv (`kt=3, kf=7, F=513, C=16`) with 4x4-wide register accumulators.

use core::arch::aarch64::{
    vaddq_f32, vfmaq_f32, vfmsq_f32, vld1q_f32, vmulq_f32, vst1q_f32, vsubq_f32,
};

/// Executes an in-place `256`-pt complex FFT (`inverse = false` or `true`, unnormalized) using
/// 4-wide NEON butterflies for stages 3..8 (`half = 4, 8, 16, 32, 64, 128`).
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn fft256_complex_neon(
    re: &mut [f32; 256],
    im: &mut [f32; 256],
    tw_re: &[f32; 128],
    tw_im: &[f32; 128],
) {
    // Stage 1 (half=1) & Stage 2 (half=2) scalar
    for half in [1_usize, 2] {
        let step = half << 1;
        let stride = 256 / step;
        let mut base = 0;
        while base < 256 {
            for j in 0..half {
                let wr = tw_re[j * stride];
                let wi = tw_im[j * stride];
                let i0 = base + j;
                let i1 = i0 + half;
                let xr = re[i1];
                let xi = im[i1];
                let tr = wr * xr - wi * xi;
                let ti = wr * xi + wi * xr;
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
            }
            base += step;
        }
    }

    // Stages 3..8 (half = 4, 8, 16, 32, 64, 128): 4-wide NEON
    let mut half = 4_usize;
    while half < 256 {
        let step = half << 1;
        let stride = 256 / step;
        let mut base = 0;
        while base < 256 {
            let mut j = 0;
            while j < half {
                // SAFETY: `j + 4 <= half <= 128` and `base + j + half + 4 <= 256`.
                unsafe {
                    let wr = if stride == 1 {
                        vld1q_f32(tw_re.as_ptr().add(j))
                    } else {
                        let a = [
                            tw_re[j * stride],
                            tw_re[(j + 1) * stride],
                            tw_re[(j + 2) * stride],
                            tw_re[(j + 3) * stride],
                        ];
                        vld1q_f32(a.as_ptr())
                    };
                    let wi = if stride == 1 {
                        vld1q_f32(tw_im.as_ptr().add(j))
                    } else {
                        let a = [
                            tw_im[j * stride],
                            tw_im[(j + 1) * stride],
                            tw_im[(j + 2) * stride],
                            tw_im[(j + 3) * stride],
                        ];
                        vld1q_f32(a.as_ptr())
                    };
                    let p0r = re.as_mut_ptr().add(base + j);
                    let p0i = im.as_mut_ptr().add(base + j);
                    let p1r = p0r.add(half);
                    let p1i = p0i.add(half);
                    let ar = vld1q_f32(p0r);
                    let ai = vld1q_f32(p0i);
                    let br = vld1q_f32(p1r);
                    let bi = vld1q_f32(p1i);
                    let tr = vfmsq_f32(vmulq_f32(wr, br), wi, bi);
                    let ti = vfmaq_f32(vmulq_f32(wr, bi), wi, br);
                    vst1q_f32(p0r, vaddq_f32(ar, tr));
                    vst1q_f32(p0i, vaddq_f32(ai, ti));
                    vst1q_f32(p1r, vsubq_f32(ar, tr));
                    vst1q_f32(p1i, vsubq_f32(ai, ti));
                }
                j += 4;
            }
            base += step;
        }
        half = step;
    }
}

/// Safe `AArch64` NEON wrapper for in-place `512`-pt complex FFT (NEON is mandatory on `AArch64`).
pub(crate) fn fft512_complex_neon(
    re: &mut [f32; 512],
    im: &mut [f32; 512],
    tw_re: &[f32; 256],
    tw_im: &[f32; 256],
) {
    // SAFETY: NEON is baseline on all AArch64 targets; array lengths are fixed at compile time.
    unsafe { fft512_complex_neon_inner(re, im, tw_re, tw_im) }
}

/// Executes an in-place `512`-pt complex FFT (`inverse = false` or `true`, unnormalized) using
/// 4-wide NEON butterflies for stages 3..9 (`half = 4..=256`), powering `44.1 kHz` `FastRfft1024`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn fft512_complex_neon_inner(
    re: &mut [f32; 512],
    im: &mut [f32; 512],
    tw_re: &[f32; 256],
    tw_im: &[f32; 256],
) {
    for half in [1_usize, 2] {
        let step = half << 1;
        let stride = 512 / step;
        let mut base = 0;
        while base < 512 {
            for j in 0..half {
                let wr = tw_re[j * stride];
                let wi = tw_im[j * stride];
                let i0 = base + j;
                let i1 = i0 + half;
                let xr = re[i1];
                let xi = im[i1];
                let tr = wr * xr - wi * xi;
                let ti = wr * xi + wi * xr;
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
            }
            base += step;
        }
    }

    let mut half = 4_usize;
    while half < 512 {
        let step = half << 1;
        let stride = 512 / step;
        let mut base = 0;
        while base < 512 {
            let mut j = 0;
            while j < half {
                // SAFETY: `j + 4 <= half <= 256` and `base + j + half + 4 <= 512`.
                unsafe {
                    let wr = if stride == 1 {
                        vld1q_f32(tw_re.as_ptr().add(j))
                    } else {
                        let a = [
                            tw_re[j * stride],
                            tw_re[(j + 1) * stride],
                            tw_re[(j + 2) * stride],
                            tw_re[(j + 3) * stride],
                        ];
                        vld1q_f32(a.as_ptr())
                    };
                    let wi = if stride == 1 {
                        vld1q_f32(tw_im.as_ptr().add(j))
                    } else {
                        let a = [
                            tw_im[j * stride],
                            tw_im[(j + 1) * stride],
                            tw_im[(j + 2) * stride],
                            tw_im[(j + 3) * stride],
                        ];
                        vld1q_f32(a.as_ptr())
                    };
                    let p0r = re.as_mut_ptr().add(base + j);
                    let p0i = im.as_mut_ptr().add(base + j);
                    let p1r = p0r.add(half);
                    let p1i = p0i.add(half);
                    let ar = vld1q_f32(p0r);
                    let ai = vld1q_f32(p0i);
                    let br = vld1q_f32(p1r);
                    let bi = vld1q_f32(p1i);
                    let tr = vfmsq_f32(vmulq_f32(wr, br), wi, bi);
                    let ti = vfmaq_f32(vmulq_f32(wr, bi), wi, br);
                    vst1q_f32(p0r, vaddq_f32(ar, tr));
                    vst1q_f32(p0i, vaddq_f32(ai, ti));
                    vst1q_f32(p1r, vsubq_f32(ar, tr));
                    vst1q_f32(p1i, vsubq_f32(ai, ti));
                }
                j += 4;
            }
            base += step;
        }
        half = step;
    }
}

/// Safe `AArch64` NEON wrapper for causal 2D depthwise conv (`kt=3, kf=7, F=513, C=16`).
///
/// Enforces exact slice lengths in all build profiles before entering the NEON pointer kernel.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub(crate) fn dw2d_c16_f513_neon(
    src0: &[f32],
    src1: &[f32],
    src2: &[f32],
    w_tfc: &[f32],
    bias: &[f32; 16],
    dst: &mut [f32],
    df: usize,
) {
    const N_BINS_44K: usize = 513;
    assert_eq!(src0.len(), N_BINS_44K * 16);
    assert_eq!(src1.len(), N_BINS_44K * 16);
    assert_eq!(src2.len(), N_BINS_44K * 16);
    assert_eq!(w_tfc.len(), 3 * 7 * 16);
    assert_eq!(dst.len(), N_BINS_44K * 16);
    assert!(df <= N_BINS_44K);
    // SAFETY: NEON is baseline on all AArch64 targets and every slice length is asserted above.
    unsafe { dw2d_c16_f513_neon_inner(src0, src1, src2, w_tfc, bias, dst, df) }
}

/// Causal 2D depthwise conv (`kt=3, kf=7, F=513, C=16`) with 4x4-wide NEON register-resident accumulators
/// for `RuneVox` v8 `H1024Full513Slim` (`44.1 kHz`).
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments, clippy::similar_names)]
unsafe fn dw2d_c16_f513_neon_inner(
    src0: &[f32],
    src1: &[f32],
    src2: &[f32],
    w_tfc: &[f32],
    bias: &[f32; 16],
    dst: &mut [f32],
    df: usize,
) {
    const N_BINS_44K: usize = 513;

    let f_pad = (3 * df).cast_signed();
    let srcs = [src0.as_ptr(), src1.as_ptr(), src2.as_ptr()];
    let dp = dst.as_mut_ptr();
    let wp = w_tfc.as_ptr();
    let bp = bias.as_ptr();
    for f in 0..N_BINS_44K {
        // SAFETY: `f < 513`, `bias` has 16 elements, `src*` and `dst` have `513 * 16` elements.
        unsafe {
            let mut c0 = vld1q_f32(bp);
            let mut c1 = vld1q_f32(bp.add(4));
            let mut c2 = vld1q_f32(bp.add(8));
            let mut c3 = vld1q_f32(bp.add(12));
            for (tt, &sp) in srcs.iter().enumerate() {
                for ft in 0..7 {
                    let fs = f.cast_signed() + (ft * df).cast_signed() - f_pad;
                    if fs >= 0 && fs < N_BINS_44K.cast_signed() {
                        let x = sp.add(fs.cast_unsigned() * 16);
                        let wv = wp.add((tt * 7 + ft) * 16);
                        c0 = vfmaq_f32(c0, vld1q_f32(x), vld1q_f32(wv));
                        c1 = vfmaq_f32(c1, vld1q_f32(x.add(4)), vld1q_f32(wv.add(4)));
                        c2 = vfmaq_f32(c2, vld1q_f32(x.add(8)), vld1q_f32(wv.add(8)));
                        c3 = vfmaq_f32(c3, vld1q_f32(x.add(12)), vld1q_f32(wv.add(12)));
                    }
                }
            }
            let d = dp.add(f * 16);
            vst1q_f32(d, c0);
            vst1q_f32(d.add(4), c1);
            vst1q_f32(d.add(8), c2);
            vst1q_f32(d.add(12), c3);
        }
    }
}
