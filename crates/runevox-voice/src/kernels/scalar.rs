//! Portable safe FP32 reference implementations of `RuneVox` v6 kernels.

#![cfg_attr(target_arch = "aarch64", allow(dead_code))]

use super::{Epilogue, PackedLinear, silu_scalar};

#[inline]
fn apply_epilogue(v: f32, epilogue: Epilogue) -> f32 {
    match epilogue {
        Epilogue::None => v,
        Epilogue::Silu => silu_scalar(v),
    }
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
pub(super) fn packed_linear_scalar(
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
    for r in 0..rows {
        let x_row = &input[r * k_dim..(r + 1) * k_dim];
        let y_row = &mut output[r * out_dim..(r + 1) * out_dim];
        for tile in 0..tiles {
            let oc_base = tile * 8;
            let mut acc = [0.0_f32; 8];
            if accumulate {
                for (lane, slot) in acc.iter_mut().enumerate() {
                    if oc_base + lane < out_dim {
                        *slot = y_row[oc_base + lane];
                    }
                }
            }
            if let Some(bias) = &layer.bias {
                for (lane, slot) in acc.iter_mut().enumerate() {
                    *slot += bias[oc_base + lane];
                }
            }
            let w_tile = &layer.weights[tile * k_dim * 8..(tile + 1) * k_dim * 8];
            for (k, &xv) in x_row.iter().enumerate() {
                let w_k = &w_tile[k * 8..(k + 1) * 8];
                for lane in 0..8 {
                    acc[lane] = xv.mul_add(w_k[lane], acc[lane]);
                }
            }
            for (lane, &val) in acc.iter().enumerate() {
                if oc_base + lane < out_dim {
                    y_row[oc_base + lane] = apply_epilogue(val, epilogue);
                }
            }
        }
    }
}

#[cfg_attr(target_arch = "x86_64", inline(always))]
pub(super) fn rmsnorm_unit_rows_scalar(
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    dim: usize,
    eps: f32,
) {
    for r in 0..rows {
        let src = &input[r * dim..(r + 1) * dim];
        let dst = &mut output[r * dim..(r + 1) * dim];
        let mut sum_sq = 0.0_f32;
        for &v in src {
            sum_sq = v.mul_add(v, sum_sq);
        }
        #[allow(clippy::cast_precision_loss)]
        let inv = 1.0_f32 / (sum_sq / (dim as f32) + eps).sqrt();
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s * inv;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub(super) fn depthwise_conv1d_tm_scalar(
    input_with_hist: &[f32],
    output: &mut [f32],
    frames: usize,
    ch: usize,
    kernel: usize,
    dilation: usize,
    weights_tap_major: &[f32],
    bias: Option<&[f32]>,
) {
    for t in 0..frames {
        let dst = &mut output[t * ch..(t + 1) * ch];
        if let Some(b) = bias {
            dst.copy_from_slice(b);
        } else {
            dst.fill(0.0);
        }
        for tap in 0..kernel {
            let src_row = &input_with_hist[(t + tap * dilation) * ch..(t + tap * dilation + 1) * ch];
            let w_row = &weights_tap_major[tap * ch..(tap + 1) * ch];
            for ((d, &s), &w) in dst.iter_mut().zip(src_row).zip(w_row) {
                *d = s.mul_add(w, *d);
            }
        }
    }
}
