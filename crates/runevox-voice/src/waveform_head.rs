//! Fast `512`-point real FFT / iFFT primitive consumed by the `RuneVox` v8 `44.1 kHz`
//! `H1024Full513Slim` waveform head for its `22.05 kHz` harmonic excitation STFT.

use core::f64::consts::TAU;

use crate::schema::{N_BINS, N_FFT};

/// Fast real-packed `512`-point real FFT / iFFT via a `256`-point complex FFT (`~2.25 µs` on `AArch64` NEON).
#[derive(Clone, Debug)]
pub struct FastRfft512 {
    bitrev256: [u8; 256],
    tw256_fwd_re: [f32; 128],
    tw256_fwd_im: [f32; 128],
    tw256_inv_re: [f32; 128],
    tw256_inv_im: [f32; 128],
    unpack_re: [f32; 128],
    unpack_im: [f32; 128],
    hann_win: [f32; N_FFT],
}

impl Default for FastRfft512 {
    fn default() -> Self {
        Self::new()
    }
}

impl FastRfft512 {
    /// Precomputes bit-reversal indices, `256`-pt + unpack twiddles, and the periodic Hann window.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn new() -> Self {
        let mut bitrev256 = [0_u8; 256];
        for (i, slot) in bitrev256.iter_mut().enumerate() {
            let mut v = i;
            let mut r = 0_usize;
            for _ in 0..8 {
                r = (r << 1) | (v & 1);
                v >>= 1;
            }
            *slot = r as u8;
        }
        let mut tw256_fwd_re = [0.0_f32; 128];
        let mut tw256_fwd_im = [0.0_f32; 128];
        let mut tw256_inv_re = [0.0_f32; 128];
        let mut tw256_inv_im = [0.0_f32; 128];
        for k in 0..128 {
            let a = -TAU * (k as f64) / 256.0;
            let c = libm::cos(a) as f32;
            let s = libm::sin(a) as f32;
            tw256_fwd_re[k] = c;
            tw256_fwd_im[k] = s;
            tw256_inv_re[k] = c;
            tw256_inv_im[k] = -s;
        }
        let mut unpack_re = [0.0_f32; 128];
        let mut unpack_im = [0.0_f32; 128];
        for k in 0..128 {
            let a = -TAU * (k as f64) / (N_FFT as f64);
            unpack_re[k] = libm::cos(a) as f32;
            unpack_im[k] = libm::sin(a) as f32;
        }
        let mut hann_win = [0.0_f32; N_FFT];
        for (n, slot) in hann_win.iter_mut().enumerate() {
            *slot = (0.5 - 0.5 * libm::cos(TAU * (n as f64) / (N_FFT as f64))) as f32;
        }
        Self {
            bitrev256,
            tw256_fwd_re,
            tw256_fwd_im,
            tw256_inv_re,
            tw256_inv_im,
            unpack_re,
            unpack_im,
            hann_win,
        }
    }

    fn fft256_inplace(&self, re: &mut [f32; 256], im: &mut [f32; 256], inverse: bool) {
        let (tw_re, tw_im) = if inverse {
            (&self.tw256_inv_re, &self.tw256_inv_im)
        } else {
            (&self.tw256_fwd_re, &self.tw256_fwd_im)
        };
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on AArch64; arrays are fixed-size [f32; 256] / [f32; 128].
            #[allow(unsafe_code)]
            unsafe {
                crate::kernels::dsp_neon::fft256_complex_neon(re, im, tw_re, tw_im);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut half = 1_usize;
            while half < 256 {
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
                half = step;
            }
        }
    }

    /// Computes forward `512`-pt real FFT (`input[512]` -> `out_re[257]`, `out_im[257]`).
    pub fn rfft(
        &self,
        input: &[f32; N_FFT],
        out_re: &mut [f32; N_BINS],
        out_im: &mut [f32; N_BINS],
        buf_re: &mut [f32; 256],
        buf_im: &mut [f32; 256],
    ) {
        for i in 0..256 {
            let j = usize::from(self.bitrev256[i]);
            buf_re[j] = input[2 * i];
            buf_im[j] = input[2 * i + 1];
        }
        self.fft256_inplace(buf_re, buf_im, false);

        out_re[0] = buf_re[0] + buf_im[0];
        out_im[0] = 0.0;
        out_re[256] = buf_re[0] - buf_im[0];
        out_im[256] = 0.0;
        out_re[128] = buf_re[128];
        out_im[128] = -buf_im[128];
        for k in 1..128 {
            let rk = buf_re[k];
            let ik = buf_im[k];
            let rnk = buf_re[256 - k];
            let ink = buf_im[256 - k];
            let er = f32::midpoint(rk, rnk);
            let ei = 0.5 * (ik - ink);
            let or = f32::midpoint(ik, ink);
            let oi = 0.5 * (rnk - rk);
            let wr = self.unpack_re[k];
            let wi = self.unpack_im[k];
            let tr = wr * or - wi * oi;
            let ti = wr * oi + wi * or;
            out_re[k] = er + tr;
            out_im[k] = ei + ti;
            out_re[256 - k] = er - tr;
            out_im[256 - k] = ti - ei;
        }
    }

    /// Computes inverse `512`-pt real FFT (`in_re[257]`, `in_im[257]` -> `output[512]`).
    pub fn irfft(
        &self,
        in_re: &[f32; N_BINS],
        in_im: &[f32; N_BINS],
        output: &mut [f32; N_FFT],
        buf_re: &mut [f32; 256],
        buf_im: &mut [f32; 256],
    ) {
        // Pack Hermitian spectrum into 256-pt complex spectrum `Z[k]` in bit-reversed order.
        let j0 = usize::from(self.bitrev256[0]);
        buf_re[j0] = f32::midpoint(in_re[0], in_re[256]);
        buf_im[j0] = 0.5 * (in_re[0] - in_re[256]);

        let j128 = usize::from(self.bitrev256[128]);
        buf_re[j128] = in_re[128];
        buf_im[j128] = -in_im[128];

        for k in 1..128 {
            let er = f32::midpoint(in_re[k], in_re[256 - k]);
            let ei = 0.5 * (in_im[k] - in_im[256 - k]);
            let dr = 0.5 * (in_re[k] - in_re[256 - k]);
            let di = f32::midpoint(in_im[k], in_im[256 - k]);
            let wr = self.unpack_re[k];
            let wi = -self.unpack_im[k];
            let or = dr * wr - di * wi;
            let oi = dr * wi + di * wr;
            let jk = usize::from(self.bitrev256[k]);
            let jnk = usize::from(self.bitrev256[256 - k]);
            buf_re[jk] = er - oi;
            buf_im[jk] = ei + or;
            buf_re[jnk] = er + oi;
            buf_im[jnk] = or - ei;
        }
        self.fft256_inplace(buf_re, buf_im, true);
        let inv_n = 1.0_f32 / 256.0_f32;
        for i in 0..256 {
            output[2 * i] = buf_re[i] * inv_n;
            output[2 * i + 1] = buf_im[i] * inv_n;
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn hann_win(&self) -> &[f32; N_FFT] {
        &self.hann_win
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn fast_rfft512_matches_exact_dft_and_roundtrips() {
        let fft = FastRfft512::new();
        let mut x = [0.0_f32; N_FFT];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = libm::sinf(i as f32 * 0.13) + 0.4 * libm::cosf(i as f32 * 0.37) - 0.15;
        }
        let mut out_re = [0.0_f32; N_BINS];
        let mut out_im = [0.0_f32; N_BINS];
        let mut b_re = [0.0_f32; 256];
        let mut b_im = [0.0_f32; 256];
        fft.rfft(&x, &mut out_re, &mut out_im, &mut b_re, &mut b_im);

        // Check selected bins against exact f64 DFT
        for &k in &[0_usize, 1, 7, 64, 128, 129, 200, 255, 256] {
            let mut dr = 0.0_f64;
            let mut di = 0.0_f64;
            for (n, &xn) in x.iter().enumerate() {
                let ang = -TAU * (k as f64) * (n as f64) / (N_FFT as f64);
                dr += f64::from(xn) * libm::cos(ang);
                di += f64::from(xn) * libm::sin(ang);
            }
            assert!(
                (f64::from(out_re[k]) - dr).abs() < 2e-4
                    && (f64::from(out_im[k]) - di).abs() < 2e-4,
                "bin {k}: got ({}, {}), exp ({dr}, {di})",
                out_re[k],
                out_im[k]
            );
        }

        // Exact irfft roundtrip
        let mut rec = [0.0_f32; N_FFT];
        fft.irfft(&out_re, &out_im, &mut rec, &mut b_re, &mut b_im);
        let max_err = x
            .iter()
            .zip(&rec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 2e-6, "irfft roundtrip max_err={max_err}");
    }
}
