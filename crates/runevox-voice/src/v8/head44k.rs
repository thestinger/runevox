//! Native `44.1 kHz` strictly-causal `H1024Full513Slim` waveform head (`4.65M` MACs/frame,
//! `1024/256` periodic-Hann 75%-overlap OLA, zero cepstral FFT, zero-MAC per-voice EQ + `sub_bias`).

use core::f64::consts::{PI, TAU};

use runevox_model::Archive;

use crate::kernels::{
    Epilogue, LinearLayer, PackedLinear, depthwise_conv1d_tm, rmsnorm_unit_rows,
    transpose_dw_weights,
};
use crate::schema::{SchemaError, load_linear_layer, read_f32_tensor};
use crate::v8::schema::{
    HOP_SAMPLES_44K, N_BINS_44K, N_FFT_44K, SUB_HOP_SAMPLES_44K, TRUNK_DIM_V8,
};
use crate::waveform_head::FastRfft512;

const N_ANCHORS: usize = 65;
const COND_CH: usize = 8;
const SPEC_IN_CH: usize = COND_CH + 8; // 16
const C_MID: usize = 16;
const C_EXP: usize = 24;
const N_LF_BINS: usize = 257;
const OLA_LAG_44K: usize = 3 * SUB_HOP_SAMPLES_44K; // 768 samples (17.41 ms)
const HARM_LAG_22K: usize = 384;
const WIN_SQ_SUM: f32 = 1.5;
const F0_MIN_HZ_V8: f64 = 50.0;
const F0_MAX_HZ_V8: f64 = 550.0;
const MAX_HARMONICS_22K: usize = 216; // floor(0.49 * 22050 / 50)

const BLOCK_SPECS: [(usize, usize, usize, usize); 3] = [
    (3, 7, 1, 1),
    (3, 7, 1, 2),
    (3, 7, 2, 4),
];

/// Fast real-packed `1024`-point real FFT / iFFT via a `512`-point complex FFT (`~4.8 µs` on `AArch64` NEON).
#[derive(Clone, Debug)]
pub struct FastRfft1024 {
    bitrev512: [u16; 512],
    tw512_fwd_re: [f32; 256],
    tw512_fwd_im: [f32; 256],
    tw512_inv_re: [f32; 256],
    tw512_inv_im: [f32; 256],
    unpack_re: [f32; 256],
    unpack_im: [f32; 256],
    hann_win: [f32; N_FFT_44K],
    hann_syn: [f32; N_FFT_44K],
}

impl Default for FastRfft1024 {
    fn default() -> Self {
        Self::new()
    }
}

impl FastRfft1024 {
    /// Precomputes bit-reversal indices, `512`-pt + unpack twiddles, and the `1024`-pt periodic Hann windows.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn new() -> Self {
        let mut bitrev512 = [0_u16; 512];
        for (i, slot) in bitrev512.iter_mut().enumerate() {
            let mut v = i;
            let mut r = 0_usize;
            for _ in 0..9 {
                r = (r << 1) | (v & 1);
                v >>= 1;
            }
            *slot = r as u16;
        }
        let mut tw512_fwd_re = [0.0_f32; 256];
        let mut tw512_fwd_im = [0.0_f32; 256];
        let mut tw512_inv_re = [0.0_f32; 256];
        let mut tw512_inv_im = [0.0_f32; 256];
        for k in 0..256 {
            let a = -TAU * (k as f64) / 512.0;
            let c = libm::cos(a) as f32;
            let s = libm::sin(a) as f32;
            tw512_fwd_re[k] = c;
            tw512_fwd_im[k] = s;
            tw512_inv_re[k] = c;
            tw512_inv_im[k] = -s;
        }
        let mut unpack_re = [0.0_f32; 256];
        let mut unpack_im = [0.0_f32; 256];
        for k in 0..256 {
            let a = -TAU * (k as f64) / (N_FFT_44K as f64);
            unpack_re[k] = libm::cos(a) as f32;
            unpack_im[k] = libm::sin(a) as f32;
        }
        let mut hann_win = [0.0_f32; N_FFT_44K];
        let mut hann_syn = [0.0_f32; N_FFT_44K];
        for n in 0..N_FFT_44K {
            let w = (0.5 - 0.5 * libm::cos(TAU * (n as f64) / (N_FFT_44K as f64))) as f32;
            hann_win[n] = w;
            hann_syn[n] = w / WIN_SQ_SUM;
        }
        Self {
            bitrev512,
            tw512_fwd_re,
            tw512_fwd_im,
            tw512_inv_re,
            tw512_inv_im,
            unpack_re,
            unpack_im,
            hann_win,
            hann_syn,
        }
    }

    fn fft512_inplace(&self, re: &mut [f32; 512], im: &mut [f32; 512], inverse: bool) {
        let (tw_re, tw_im) = if inverse {
            (&self.tw512_inv_re, &self.tw512_inv_im)
        } else {
            (&self.tw512_fwd_re, &self.tw512_fwd_im)
        };
        #[cfg(target_arch = "aarch64")]
        crate::kernels::dsp_neon::fft512_complex_neon(re, im, tw_re, tw_im);
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut half = 1_usize;
            while half < 512 {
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
                half = step;
            }
        }
    }

    /// Forward `1024`-pt real FFT (`input[1024]` -> `out_re[513]`, `out_im[513]`).
    pub fn rfft(
        &self,
        input: &[f32; N_FFT_44K],
        out_re: &mut [f32; N_BINS_44K],
        out_im: &mut [f32; N_BINS_44K],
        work_re: &mut [f32; 512],
        work_im: &mut [f32; 512],
    ) {
        for i in 0..512 {
            let r = usize::from(self.bitrev512[i]);
            work_re[r] = input[2 * i];
            work_im[r] = input[2 * i + 1];
        }
        self.fft512_inplace(work_re, work_im, false);

        let z0r = work_re[0];
        let z0i = work_im[0];
        out_re[0] = z0r + z0i;
        out_im[0] = 0.0;
        out_re[512] = z0r - z0i;
        out_im[512] = 0.0;
        out_re[256] = work_re[256];
        out_im[256] = -work_im[256];

        for k in 1..256 {
            let m = 512 - k;
            let zkr = work_re[k];
            let zki = work_im[k];
            let zmr = work_re[m];
            let zmi = work_im[m];

            let er = f32::midpoint(zkr, zmr);
            let ei = 0.5 * (zki - zmi);
            let or = f32::midpoint(zki, zmi);
            let oi = 0.5 * (zmr - zkr);

            let wr = self.unpack_re[k];
            let wi = self.unpack_im[k];
            let tr = wr * or - wi * oi;
            let ti = wr * oi + wi * or;

            out_re[k] = er + tr;
            out_im[k] = ei + ti;
            out_re[m] = er - tr;
            out_im[m] = ti - ei;
        }
    }

    /// Inverse `1024`-pt real FFT (`in_re[513]`, `in_im[513]` -> `output[1024]`, exact `1/1024` scaling).
    #[allow(clippy::too_many_arguments)]
    pub fn irfft(
        &self,
        in_re: &[f32; N_BINS_44K],
        in_im: &[f32; N_BINS_44K],
        output: &mut [f32; N_FFT_44K],
        work_re: &mut [f32; 512],
        work_im: &mut [f32; 512],
        tmp_re: &mut [f32; 512],
        tmp_im: &mut [f32; 512],
    ) {
        const INV_512: f32 = 1.0 / 512.0;
        tmp_re[0] = f32::midpoint(in_re[0], in_re[512]);
        tmp_im[0] = 0.5 * (in_re[0] - in_re[512]);
        tmp_re[256] = in_re[256];
        tmp_im[256] = -in_im[256];

        for k in 1..256 {
            let m = 512 - k;
            let xkr = in_re[k];
            let xki = in_im[k];
            let xmr = in_re[m];
            let xmi = in_im[m];

            let er = f32::midpoint(xkr, xmr);
            let ei = 0.5 * (xki - xmi);
            let dr = 0.5 * (xkr - xmr);
            let di = f32::midpoint(xki, xmi);

            let wr = self.unpack_re[k];
            let wi = -self.unpack_im[k];
            let or = wr * dr - wi * di;
            let oi = wr * di + wi * dr;

            tmp_re[k] = er - oi;
            tmp_im[k] = ei + or;
            tmp_re[m] = er + oi;
            tmp_im[m] = or - ei;
        }

        for i in 0..512 {
            let r = usize::from(self.bitrev512[i]);
            work_re[r] = tmp_re[i];
            work_im[r] = tmp_im[i];
        }
        self.fft512_inplace(work_re, work_im, true);

        for i in 0..512 {
            output[2 * i] = work_re[i] * INV_512;
            output[2 * i + 1] = work_im[i] * INV_512;
        }
    }

    /// Returns the `1024`-pt periodic Hann analysis window.
    #[inline]
    #[must_use]
    pub fn hann_win(&self) -> &[f32; N_FFT_44K] {
        &self.hann_win
    }

    /// Returns the `1024`-pt normalized periodic Hann OLA synthesis window (`hann / 1.5`).
    #[inline]
    #[must_use]
    pub fn hann_syn(&self) -> &[f32; N_FFT_44K] {
        &self.hann_syn
    }
}

/// Stateless `44.1 kHz` unit-RMS Irwin-Hall counter noise using ONE `SplitMix64` hash per sample (3x21-bit),
/// bit-exact with `source44k.py::counter_noise_44k_f32`.
#[inline]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn counter_noise_44k_sample(sample_idx: u64, seed: u64) -> f32 {
    const C1: u64 = 0x9E37_79B9_7F4A_7C15;
    const MASK21: u64 = (1_u64 << 21) - 1;
    const INV21: f64 = 1.0 / ((1_u64 << 21) as f64);
    let mut z = sample_idx.wrapping_add(seed).wrapping_add(C1);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u0 = ((z & MASK21) as f64) * INV21 - 0.5;
    let u1 = (((z >> 21) & MASK21) as f64) * INV21 - 0.5;
    let u2 = (((z >> 42) & MASK21) as f64) * INV21 - 0.5;
    ((u0 + u1 + u2) * 2.0) as f32
}

/// Exact `44.1 kHz` streaming excitation state (hybrid `22.05 kHz` `HarmOsc` + `44.1 kHz` counter noise).
#[derive(Clone, Debug)]
pub struct SourceState44k {
    /// Phase-continuous `22.05 kHz` harmonic oscillator phase in radians (`[0, 2π)`).
    phase_f64: f64,
    /// Previous acoustic frame F0 in Hz.
    prev_f0_hz: f32,
    /// Previous acoustic frame voicing probability in `[0, 1]`.
    prev_voiced: f32,
    /// Whether at least one acoustic frame has been processed in the current utterance.
    started: bool,
    /// Monotonic `44.1 kHz` sample index for stateless counter-based noise.
    pub noise_sample_index: u64,
}

impl Default for SourceState44k {
    fn default() -> Self {
        Self::new()
    }
}

impl SourceState44k {
    /// Initializes an idle excitation state at the start of an utterance.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase_f64: 0.0,
            prev_f0_hz: 180.0,
            prev_voiced: 0.0,
            started: false,
            noise_sample_index: 0,
        }
    }

    /// Resets oscillator phase and noise sample counter for a new utterance.
    pub fn reset(&mut self) {
        self.phase_f64 = 0.0;
        self.prev_f0_hz = 180.0;
        self.prev_voiced = 0.0;
        self.started = false;
        self.noise_sample_index = 0;
    }
}

/// Synthesizes one `256`-sample `22.05 kHz` band-limited harmonic frame (`50..550 Hz` safe!) +
/// one `512`-sample `44.1 kHz` counter-noise frame.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]
fn synthesize_source_44k_frame(
    f0_hz: f32,
    voiced: f32,
    seed: u64,
    st: &mut SourceState44k,
    inv_sqrt_h: &[f32; MAX_HARMONICS_22K],
    raised_cos: &[f64; 256],
    harm_22k_out: &mut [f32; 256],
    noise_44k_out: &mut [f32; HOP_SAMPLES_44K],
) {
    const SR22: f64 = 22_050.0;
    const NYQ_LO: f64 = 0.45 * SR22;
    const NYQ_HI: f64 = 0.49 * SR22;
    const NYQ_SPAN_INV: f64 = 0.5 * PI / (NYQ_HI - NYQ_LO);
    const TWO_PI_OVER_SR: f64 = TAU / SR22;
    const INV_HOP: f64 = 1.0 / 256.0;

    let f0_clamped = f64::from(f0_hz).clamp(F0_MIN_HZ_V8, F0_MAX_HZ_V8);
    let cur_v = f64::from(voiced).clamp(0.0, 1.0);
    let is_v = cur_v >= 0.5;
    let was_v = st.prev_voiced >= 0.5;
    let prev_f = if st.started {
        f64::from(st.prev_f0_hz).clamp(F0_MIN_HZ_V8, F0_MAX_HZ_V8)
    } else {
        f0_clamped
    };
    let cur_f = if is_v { f0_clamped } else { prev_f };
    let f_start = if is_v && !was_v { cur_f } else { prev_f };
    let prev_v = f64::from(st.prev_voiced).clamp(0.0, 1.0);

    let mut phi = st.phase_f64;
    for s in 0..256 {
        let alpha = ((s + 1) as f64) * INV_HOP;
        let f0_s = f_start * (1.0 - alpha) + cur_f * alpha;
        phi += TWO_PI_OVER_SR * f0_s;
        let phi_w = phi.rem_euclid(TAU);
        let vs = (prev_v * (1.0 - raised_cos[s]) + cur_v * raised_cos[s]) as f32;
        if vs <= 0.0 {
            harm_22k_out[s] = 0.0;
            continue;
        }
        let h_max = ((NYQ_HI / f0_s) as usize).min(MAX_HARMONICS_22K);
        let p32 = phi_w as f32;
        let cos1 = libm::cosf(p32);
        let sin1 = libm::sinf(p32);
        let mut ch = cos1;
        let mut sh = sin1;
        let mut sum = 0.0_f32;
        let mut pwr = 0.0_f32;
        for h in 1..=h_max {
            let freq = f0_s * (h as f64);
            let taper = if freq <= NYQ_LO {
                1.0_f32
            } else if freq >= NYQ_HI {
                0.0_f32
            } else {
                let c = libm::cos((freq - NYQ_LO) * NYQ_SPAN_INV) as f32;
                c * c
            };
            let amp = taper * inv_sqrt_h[h - 1];
            pwr = amp.mul_add(amp, pwr);
            sum = ch.mul_add(amp, sum);
            let nc = ch * cos1 - sh * sin1;
            let ns = sh * cos1 + ch * sin1;
            ch = nc;
            sh = ns;
        }
        let rms = libm::sqrtf(0.5 * pwr).max(1.0_f32);
        harm_22k_out[s] = (sum / rms) * vs;
    }
    st.phase_f64 = phi.rem_euclid(TAU);
    st.prev_f0_hz = cur_f as f32;
    st.prev_voiced = cur_v as f32;
    st.started = true;

    let base_idx = st.noise_sample_index;
    for (s, dst) in noise_44k_out.iter_mut().enumerate() {
        *dst = counter_noise_44k_sample(base_idx + (s as u64), seed);
    }
    st.noise_sample_index = base_idx + (HOP_SAMPLES_44K as u64);
}

struct Conv2dBlockSlim {
    dt: usize,
    df: usize,
    dw_w_tfc: Vec<f32>, // [3, 7, 16]
    dw_b: [f32; C_MID],
    pw1: LinearLayer, // [24, 16]
    pw2: LinearLayer, // [16, 24]
}

/// Immutable packed weights for `H1024Full513Slim` (`44.1 kHz`, `4.65M` MACs/frame).
pub struct WaveformHead44k {
    fft512: FastRfft512,
    fft1024: FastRfft1024,
    inv_sqrt_h: [f32; MAX_HARMONICS_22K],
    raised_cos: [f64; 256],
    up_proj: LinearLayer,
    up_dw_tm: Vec<f32>, // [3, 256]
    gain_proj_w: PackedLinear,
    gain_proj_b: Vec<f32>, // [1026]
    cond_proj: LinearLayer,
    spec_in: PackedLinear,
    freq_pos: Vec<f32>,      // [513, 16] freq-major
    static_rot_h_re: Vec<f32>, // [257]
    static_rot_h_im: Vec<f32>, // [257]
    blocks: [Conv2dBlockSlim; 3],
    phase_out: PackedLinear,
    anchor_left: [usize; N_BINS_44K],
    anchor_alpha: [f32; N_BINS_44K],
}

impl WaveformHead44k {
    /// Loads `H1024Full513Slim` weights from a validated `RuneVox` v8 base archive.
    ///
    /// # Errors
    ///
    /// Returns a schema error if any tensor is missing or invalid.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub(crate) fn from_archive(archive: &Archive<'_>) -> Result<Self, SchemaError> {
        let rd = |name: &str| read_f32_tensor(archive, name);
        let up_proj = load_linear_layer(archive, "head.up_proj", None, 2 * TRUNK_DIM_V8, TRUNK_DIM_V8)?;
        let up_dw_tm = transpose_dw_weights(&rd("head.up_dw")?, TRUNK_DIM_V8, 3);
        let gain_proj_b = rd("head.gain_proj_b")?;
        let gain_proj_w = PackedLinear::pack(&rd("head.gain_proj_w")?, None, 2 * N_BINS_44K, TRUNK_DIM_V8);
        let cond_proj = load_linear_layer(archive, "head.cond_proj", None, N_ANCHORS * COND_CH, TRUNK_DIM_V8)?;
        let spec_in = PackedLinear::pack(&rd("head.spec_in_w")?, Some(&rd("head.spec_in_b")?), C_MID, SPEC_IN_CH);

        // Transpose freq_pos [16, 513] -> [513, 16]
        let fp_cf = rd("head.freq_pos")?;
        let mut freq_pos = vec![0.0_f32; N_BINS_44K * C_MID];
        for c in 0..C_MID {
            for f in 0..N_BINS_44K {
                freq_pos[f * C_MID + c] = fp_cf[c * N_BINS_44K + f];
            }
        }
        let sr = rd("head.static_rot_h")?;
        let static_rot_h_re = sr[..N_LF_BINS].to_vec();
        let static_rot_h_im = sr[N_LF_BINS..2 * N_LF_BINS].to_vec();

        let load_blk = |i: usize| -> Result<Conv2dBlockSlim, SchemaError> {
            let (_, _, dt, df) = BLOCK_SPECS[i];
            let dw_raw = rd(&format!("head.block.{i}.dw_w"))?; // [16, 7, 3] (C, kf, kt)
            let mut dw_w_tfc = vec![0.0_f32; 3 * 7 * C_MID];
            for c in 0..C_MID {
                for tt in 0..3 {
                    for ft in 0..7 {
                        dw_w_tfc[(tt * 7 + ft) * C_MID + c] = dw_raw[(c * 7 + ft) * 3 + tt];
                    }
                }
            }
            let b_raw = rd(&format!("head.block.{i}.dw_b"))?;
            let mut dw_b = [0.0_f32; C_MID];
            dw_b.copy_from_slice(&b_raw);
            Ok(Conv2dBlockSlim {
                dt,
                df,
                dw_w_tfc,
                dw_b,
                pw1: load_linear_layer(archive, &format!("head.block.{i}.pw1"), None, C_EXP, C_MID)?,
                pw2: load_linear_layer(archive, &format!("head.block.{i}.pw2"), None, C_MID, C_EXP)?,
            })
        };
        let blocks = [load_blk(0)?, load_blk(1)?, load_blk(2)?];
        let phase_out = PackedLinear::pack(&rd("head.phase_out_w")?, Some(&rd("head.phase_out_b")?), 4, C_MID);

        let mut inv_sqrt_h = [0.0_f32; MAX_HARMONICS_22K];
        for (i, slot) in inv_sqrt_h.iter_mut().enumerate() {
            *slot = (1.0 / libm::sqrt((i + 1) as f64)) as f32;
        }
        let mut raised_cos = [0.0_f64; 256];
        for (s, slot) in raised_cos.iter_mut().enumerate() {
            let t = ((s + 1) as f64) / 256.0;
            *slot = 0.5 - 0.5 * libm::cos(PI * t);
        }

        // Anchor linear interpolation table (`33` anchors -> `513` bins, stride 16)
        let mut anchor_left = [0_usize; N_BINS_44K];
        let mut anchor_alpha = [0.0_f32; N_BINS_44K];
        for f in 0..N_BINS_44K {
            let pos = (f as f64) * ((N_ANCHORS - 1) as f64) / ((N_BINS_44K - 1) as f64);
            let lo = (pos.floor() as usize).min(N_ANCHORS - 2);
            anchor_left[f] = lo;
            anchor_alpha[f] = (pos - (lo as f64)) as f32;
        }

        Ok(Self {
            fft512: FastRfft512::new(),
            fft1024: FastRfft1024::new(),
            inv_sqrt_h,
            raised_cos,
            up_proj,
            up_dw_tm,
            gain_proj_w,
            gain_proj_b,
            cond_proj,
            spec_in,
            freq_pos,
            static_rot_h_re,
            static_rot_h_im,
            blocks,
            phase_out,
            anchor_left,
            anchor_alpha,
        })
    }

    /// Returns base `gain_proj_b` (`[1026]`) so `PreparedVoiceV8` can pre-fold per-voice `hd_eq_h/n` once!
    #[must_use]
    pub fn gain_proj_bias(&self) -> &[f32] {
        &self.gain_proj_b
    }

    /// Streams `chunk_frames` acoustic frames (`z: [chunk_frames, 256]`) -> `44.1 kHz` PCM samples.
    ///
    /// # Panics
    ///
    /// Panics if slice lengths do not match `f0_hz.len()` or `f0_hz.len() > st.max_chunk`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::similar_names)]
    pub fn stream_step(
        &self,
        z: &[f32],
        f0_hz: &[f32],
        voiced: &[f32],
        seed: u64,
        hd_sub_bias: &[f32],
        eff_gain_proj_b: &[f32],
        st: &mut WaveformHead44kState,
        pcm_out: &mut Vec<f32>,
    ) {
        let frames = f0_hz.len();
        if frames == 0 {
            return;
        }
        assert_eq!(z.len(), frames * TRUNK_DIM_V8);
        assert_eq!(voiced.len(), frames);
        assert!(frames <= st.max_chunk);
        assert_eq!(hd_sub_bias.len(), TRUNK_DIM_V8);
        assert_eq!(eff_gain_proj_b.len(), 2 * N_BINS_44K);

        // 1. Unit-RMSNorm(z) -> up_proj -> deinterleave to 2*frames subframes
        let zn = &mut st.z_norm[..frames * TRUNK_DIM_V8];
        rmsnorm_unit_rows(z, zn, frames, TRUNK_DIM_V8, 1e-5);
        let up_raw = &mut st.up_raw[..frames * 2 * TRUNK_DIM_V8];
        self.up_proj.forward_with_scratch(
            zn,
            frames,
            up_raw,
            false,
            Epilogue::None,
            &mut st.xq_scratch,
            &mut st.xs_scratch,
        );

        let sub_n = 2 * frames;
        let up_work = &mut st.up_work[..(2 + sub_n) * TRUNK_DIM_V8];
        up_work[..2 * TRUNK_DIM_V8].copy_from_slice(&st.up_hist);
        for t in 0..frames {
            let base = t * 2 * TRUNK_DIM_V8;
            let dst0 = (2 + 2 * t) * TRUNK_DIM_V8;
            let dst1 = (2 + 2 * t + 1) * TRUNK_DIM_V8;
            up_work[dst0..dst0 + TRUNK_DIM_V8].copy_from_slice(&up_raw[base..base + TRUNK_DIM_V8]);
            up_work[dst1..dst1 + TRUNK_DIM_V8]
                .copy_from_slice(&up_raw[base + TRUNK_DIM_V8..base + 2 * TRUNK_DIM_V8]);
        }
        st.up_hist
            .copy_from_slice(&up_work[sub_n * TRUNK_DIM_V8..(2 + sub_n) * TRUNK_DIM_V8]);

        let sub_dw = &mut st.sub_dw[..sub_n * TRUNK_DIM_V8];
        depthwise_conv1d_tm(up_work, sub_dw, sub_n, TRUNK_DIM_V8, 3, 1, &self.up_dw_tm, None);
        // Add zero-MAC per-voice `hd_sub_bias` before `sub_norm`!
        for s in 0..sub_n {
            let row = &mut sub_dw[s * TRUNK_DIM_V8..(s + 1) * TRUNK_DIM_V8];
            for (d, &b) in row.iter_mut().zip(hd_sub_bias) {
                *d += b;
            }
        }
        let sub_norm = &mut st.sub_norm[..sub_n * TRUNK_DIM_V8];
        rmsnorm_unit_rows(sub_dw, sub_norm, sub_n, TRUNK_DIM_V8, 1e-5);

        {
            let gains = &mut st.gains[..sub_n * 2 * N_BINS_44K];
            self.gain_proj_w
                .forward(sub_norm, sub_n, gains, false, Epilogue::None);
            for s in 0..sub_n {
                let row = &mut gains[s * 2 * N_BINS_44K..(s + 1) * 2 * N_BINS_44K];
                for (g, &eb) in row.iter_mut().zip(eff_gain_proj_b) {
                    *g = (*g + eb).clamp(-14.0, 4.0);
                }
            }
            let anchors = &mut st.anchors[..sub_n * N_ANCHORS * COND_CH];
            self.cond_proj.forward_with_scratch(
                sub_norm,
                sub_n,
                anchors,
                false,
                Epilogue::None,
                &mut st.xq_scratch,
                &mut st.xs_scratch,
            );
        }

        // 2. Process frame-by-frame (2 subframes/frame): source -> STFT -> 2D ConvNeXt -> 1024/256 OLA
        let s_h = 1.0_f32 / libm::sqrtf(512.0);
        let s_n = 1.0_f32 / libm::sqrtf(1024.0);

        for t in 0..frames {
            let mut harm_22k = [0.0_f32; 256];
            let mut noise_44k = [0.0_f32; HOP_SAMPLES_44K];
            synthesize_source_44k_frame(
                f0_hz[t],
                voiced[t],
                seed,
                &mut st.src,
                &self.inv_sqrt_h,
                &self.raised_cos,
                &mut harm_22k,
                &mut noise_44k,
            );

            for sub in 0..2 {
                let s_idx = 2 * t + sub;
                // Analysis 512-pt harmonic (22.05 kHz, 128-sample hop)
                let h_slice = &harm_22k[sub * 128..(sub + 1) * 128];
                let mut h_win = [0.0_f32; 512];
                for i in 0..384 {
                    h_win[i] = st.harm_tail_22k[i] * self.fft512.hann_win()[i];
                }
                for i in 0..128 {
                    h_win[384 + i] = h_slice[i] * self.fft512.hann_win()[384 + i];
                }
                st.harm_tail_22k.copy_within(128..384, 0);
                st.harm_tail_22k[256..384].copy_from_slice(h_slice);
                self.fft512.rfft(
                    &h_win,
                    &mut st.ph_re,
                    &mut st.ph_im,
                    &mut st.fft256_re,
                    &mut st.fft256_im,
                );

                // Analysis 1024-pt noise (44.1 kHz, 256-sample hop)
                let n_slice = &noise_44k[sub * 256..(sub + 1) * 256];
                let mut n_win = [0.0_f32; N_FFT_44K];
                for i in 0..OLA_LAG_44K {
                    n_win[i] = st.noise_tail_44k[i] * self.fft1024.hann_win()[i];
                }
                for i in 0..256 {
                    n_win[OLA_LAG_44K + i] = n_slice[i] * self.fft1024.hann_win()[OLA_LAG_44K + i];
                }
                st.noise_tail_44k.copy_within(256..OLA_LAG_44K, 0);
                st.noise_tail_44k[512..OLA_LAG_44K].copy_from_slice(n_slice);
                self.fft1024.rfft(
                    &n_win,
                    &mut st.pn_re,
                    &mut st.pn_im,
                    &mut st.fft512_re,
                    &mut st.fft512_im,
                );

                // Build [513, 16] spec_in features: 8 interpolated cond + 8 excitation/gain cues
                {
                    let g_row = &st.gains[s_idx * 2 * N_BINS_44K..(s_idx + 1) * 2 * N_BINS_44K];
                    let base_gh = &g_row[..N_BINS_44K];
                    let base_gn = &g_row[N_BINS_44K..];
                    let a_row = &st.anchors[s_idx * N_ANCHORS * COND_CH..(s_idx + 1) * N_ANCHORS * COND_CH];

                    for f in 0..N_BINS_44K {
                        let lo = self.anchor_left[f];
                        let al = self.anchor_alpha[f];
                        let dst = &mut st.spec_feat[f * SPEC_IN_CH..(f + 1) * SPEC_IN_CH];
                        for c in 0..COND_CH {
                            let v0 = a_row[c * N_ANCHORS + lo];
                            let v1 = a_row[c * N_ANCHORS + lo + 1];
                            dst[c] = v0 + al * (v1 - v0);
                        }
                        let (phr, phi, phlm) = if f < N_LF_BINS {
                            let r = st.ph_re[f] * s_h;
                            let i = st.ph_im[f] * s_h;
                            (r, i, libm::logf(libm::sqrtf(r * r + i * i + 1e-8) + 1e-4) * 0.25)
                        } else {
                            (0.0, 0.0, 0.0)
                        };
                        let pnr = st.pn_re[f] * s_n;
                        let pni = st.pn_im[f] * s_n;
                        let pnlm = libm::logf(libm::sqrtf(pnr * pnr + pni * pni + 1e-8) + 1e-4) * 0.25;
                        dst[8] = phr;
                        dst[9] = phi;
                        dst[10] = phlm;
                        dst[11] = pnr;
                        dst[12] = pni;
                        dst[13] = pnlm;
                        dst[14] = base_gh[f] * 0.25;
                        dst[15] = base_gn[f] * 0.25;
                    }
                }

                self.spec_in
                    .forward(&st.spec_feat, N_BINS_44K, &mut st.h2d, false, Epilogue::None);
                for (h, &fp) in st.h2d.iter_mut().zip(&self.freq_pos) {
                    *h += fp;
                }

                // 3x causal 2D ConvNeXt blocks (`C=16, exp=24, F=513`)
                for (bi, blk) in self.blocks.iter().enumerate() {
                    rmsnorm_unit_rows(&st.h2d, &mut st.h2d_norm, N_BINS_44K, C_MID, 1e-5);
                    let ring = &mut st.blk_hist[bi];
                    let dt = blk.dt;
                    let hist_len = 2 * dt;
                    // Copy normalized current frame into ring and run 3-tap causal DW2D
                    let (src0, src1) = if dt == 1 {
                        (&ring[0..N_BINS_44K * C_MID], &ring[N_BINS_44K * C_MID..2 * N_BINS_44K * C_MID])
                    } else {
                        // dt == 2: taps are t-4 (slot 0), t-2 (slot 2), t (h2d_norm)
                        (&ring[0..N_BINS_44K * C_MID], &ring[2 * N_BINS_44K * C_MID..3 * N_BINS_44K * C_MID])
                    };

                    #[cfg(target_arch = "aarch64")]
                    crate::kernels::dsp_neon::dw2d_c16_f513_neon(
                        src0,
                        src1,
                        &st.h2d_norm,
                        &blk.dw_w_tfc,
                        &blk.dw_b,
                        &mut st.dw2d_out,
                        blk.df,
                    );
                    #[cfg(not(target_arch = "aarch64"))]
                    crate::kernels::dispatch!({
                        dw2d_c16_f513_scalar(
                            src0,
                            src1,
                            &st.h2d_norm,
                            &blk.dw_w_tfc,
                            &blk.dw_b,
                            &mut st.dw2d_out,
                            blk.df,
                        );
                    });

                    // Shift ring buffer left by 1 subframe and append h2d_norm
                    let stride = N_BINS_44K * C_MID;
                    ring.copy_within(stride..hist_len * stride, 0);
                    ring[(hist_len - 1) * stride..hist_len * stride].copy_from_slice(&st.h2d_norm);

                    blk.pw1.forward_with_scratch(
                        &st.dw2d_out,
                        N_BINS_44K,
                        &mut st.pw1_out,
                        false,
                        Epilogue::Silu,
                        &mut st.xq_scratch,
                        &mut st.xs_scratch,
                    );
                    blk.pw2.forward_with_scratch(
                        &st.pw1_out,
                        N_BINS_44K,
                        &mut st.h2d,
                        true,
                        Epilogue::None,
                        &mut st.xq_scratch,
                        &mut st.xs_scratch,
                    );
                }

                rmsnorm_unit_rows(&st.h2d, &mut st.h2d_norm, N_BINS_44K, C_MID, 1e-5);
                self.phase_out
                    .forward(&st.h2d_norm, N_BINS_44K, &mut st.phase_raw, false, Epilogue::None);

                // Compute log_gh_lf, smoothed log_gn, Cayley rotations -> compose 513-bin spectrum!
                let mut y_re = [0.0_f32; N_BINS_44K];
                let mut y_im = [0.0_f32; N_BINS_44K];
                {
                    let g_row = &st.gains[s_idx * 2 * N_BINS_44K..(s_idx + 1) * 2 * N_BINS_44K];
                    let base_gh = &g_row[..N_BINS_44K];
                    let base_gn = &g_row[N_BINS_44K..];
                    let mut log_gn_raw = [0.0_f32; N_BINS_44K];
                    for f in 0..N_BINS_44K {
                        let o = &st.phase_raw[f * 4..(f + 1) * 4];
                        let d_gn = 1.5 * libm::tanhf(o[1] / 1.5);
                        log_gn_raw[f] = (base_gn[f] + d_gn).clamp(-14.0, 4.0);
                    }

                    for f in 0..N_BINS_44K {
                        let o = &st.phase_raw[f * 4..(f + 1) * 4];
                        let prev = if f == 0 { log_gn_raw[0] } else { log_gn_raw[f - 1] };
                        let next = if f + 1 == N_BINS_44K {
                            log_gn_raw[N_BINS_44K - 1]
                        } else {
                            log_gn_raw[f + 1]
                        };
                        let gn = libm::expf(0.25 * prev + 0.5 * log_gn_raw[f] + 0.25 * next);

                        let an = 0.25 * libm::tanhf(o[3]);
                        let inv_n = 1.0 / (1.0 + an * an);
                        let mut rn_r = (1.0 - an * an) * inv_n;
                        let mut rn_i = (2.0 * an) * inv_n;
                        if f == 0 || f + 1 == N_BINS_44K {
                            rn_r = if rn_r >= 0.0 { 1.0 } else { -1.0 };
                            rn_i = 0.0;
                        }
                        let nr = gn * rn_r;
                        let ni = gn * rn_i;
                        let mut out_r = nr * st.pn_re[f] - ni * st.pn_im[f];
                        let mut out_i = nr * st.pn_im[f] + ni * st.pn_re[f];

                        st.last_gn_r[f] = nr;
                        st.last_gn_i[f] = ni;

                        if f < N_LF_BINS {
                            let d_gh = 3.0 * libm::tanhf(o[0] / 3.0);
                            let gh = if f + 1 == N_LF_BINS {
                                0.0
                            } else {
                                libm::expf((base_gh[f] + d_gh).clamp(-12.0, 4.0))
                            };
                            let ah = o[2];
                            let (cr, ci) = if ah.abs() > 1e8_f32 {
                                (-1.0_f32, 0.0_f32)
                            } else {
                                let inv_h = 1.0 / (1.0 + ah * ah);
                                ((1.0 - ah * ah) * inv_h, (2.0 * ah) * inv_h)
                            };
                            let sr_r = self.static_rot_h_re[f];
                            let sr_i = self.static_rot_h_im[f];
                            let mut rh_r = cr * sr_r - ci * sr_i;
                            let mut rh_i = cr * sr_i + ci * sr_r;
                            if f == 0 || f + 1 == N_LF_BINS {
                                rh_r = if rh_r >= 0.0 { 1.0 } else { -1.0 };
                                rh_i = 0.0;
                            }
                            let hr = 2.0 * gh * rh_r;
                            let hi = 2.0 * gh * rh_i;
                            out_r += hr * st.ph_re[f] - hi * st.ph_im[f];
                            out_i += hr * st.ph_im[f] + hi * st.ph_re[f];
                            st.last_gh_r[f] = hr;
                            st.last_gh_i[f] = hi;
                        }
                        y_re[f] = out_r;
                        y_im[f] = out_i;
                    }
                }
                st.has_last_tf = true;

                // 1024-pt iRFFT + exact 75%-overlap causal OLA
                self.ola_emit_subframe(&y_re, &y_im, st, pcm_out);
            }
        }
    }

    /// Flushes trailing 3 zero-input EOS subframes (`768` samples) holding the last transfer function.
    pub fn stream_flush(&self, st: &mut WaveformHead44kState, pcm_out: &mut Vec<f32>) {
        if st.ola_primes == 0 || !st.has_last_tf {
            return;
        }
        let emit_target = st.ola_primes.min(3);
        let mut emitted = 0_usize;
        for _ in 0..3 {
            let mut h_win = [0.0_f32; 512];
            for i in 0..384 {
                h_win[i] = st.harm_tail_22k[i] * self.fft512.hann_win()[i];
            }
            st.harm_tail_22k.copy_within(128..384, 0);
            st.harm_tail_22k[256..384].fill(0.0);
            self.fft512.rfft(
                &h_win,
                &mut st.ph_re,
                &mut st.ph_im,
                &mut st.fft256_re,
                &mut st.fft256_im,
            );

            let mut n_win = [0.0_f32; N_FFT_44K];
            for i in 0..OLA_LAG_44K {
                n_win[i] = st.noise_tail_44k[i] * self.fft1024.hann_win()[i];
            }
            st.noise_tail_44k.copy_within(256..OLA_LAG_44K, 0);
            st.noise_tail_44k[512..OLA_LAG_44K].fill(0.0);
            self.fft1024.rfft(
                &n_win,
                &mut st.pn_re,
                &mut st.pn_im,
                &mut st.fft512_re,
                &mut st.fft512_im,
            );

            let mut y_re = [0.0_f32; N_BINS_44K];
            let mut y_im = [0.0_f32; N_BINS_44K];
            for f in 0..N_BINS_44K {
                let mut r = st.last_gn_r[f] * st.pn_re[f] - st.last_gn_i[f] * st.pn_im[f];
                let mut i = st.last_gn_r[f] * st.pn_im[f] + st.last_gn_i[f] * st.pn_re[f];
                if f < N_LF_BINS {
                    r += st.last_gh_r[f] * st.ph_re[f] - st.last_gh_i[f] * st.ph_im[f];
                    i += st.last_gh_r[f] * st.ph_im[f] + st.last_gh_i[f] * st.ph_re[f];
                }
                y_re[f] = r;
                y_im[f] = i;
            }
            let before = pcm_out.len();
            self.ola_emit_subframe(&y_re, &y_im, st, pcm_out);
            if pcm_out.len() > before {
                emitted += 1;
            }
        }
        if emitted < emit_target {
            let need = emit_target - emitted;
            pcm_out.extend_from_slice(&st.ola_buf[..need * SUB_HOP_SAMPLES_44K]);
        }
        st.ola_primes = 0;
        st.has_last_tf = false;
    }

    fn ola_emit_subframe(
        &self,
        y_re: &[f32; N_BINS_44K],
        y_im: &[f32; N_BINS_44K],
        st: &mut WaveformHead44kState,
        pcm_out: &mut Vec<f32>,
    ) {
        let mut frame = [0.0_f32; N_FFT_44K];
        self.fft1024.irfft(
            y_re,
            y_im,
            &mut frame,
            &mut st.fft512_re,
            &mut st.fft512_im,
            &mut st.ifft512_re,
            &mut st.ifft512_im,
        );
        let syn = self.fft1024.hann_syn();
        for (x, &w) in frame.iter_mut().zip(syn) {
            *x *= w;
        }
        if st.ola_primes >= 3 {
            for i in 0..SUB_HOP_SAMPLES_44K {
                pcm_out.push(st.ola_buf[i] + frame[i]);
            }
        } else {
            st.ola_primes += 1;
        }
        for i in 0..(OLA_LAG_44K - SUB_HOP_SAMPLES_44K) {
            st.ola_buf[i] = st.ola_buf[i + SUB_HOP_SAMPLES_44K] + frame[i + SUB_HOP_SAMPLES_44K];
        }
        st.ola_buf[OLA_LAG_44K - SUB_HOP_SAMPLES_44K..OLA_LAG_44K]
            .copy_from_slice(&frame[OLA_LAG_44K..N_FFT_44K]);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::similar_names)]
#[allow(clippy::inline_always, reason = "inline the loop into the AVX2 + FMA target")]
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn dw2d_c16_f513_scalar(
    src0: &[f32],
    src1: &[f32],
    src2: &[f32],
    w_tfc: &[f32],
    bias: &[f32; C_MID],
    dst: &mut [f32],
    df: usize,
) {
    let f_pad = (3 * df).cast_signed();
    let srcs = [src0, src1, src2];
    for f in 0..N_BINS_44K {
        let mut out = *bias;
        for (tt, src) in srcs.iter().enumerate() {
            for ft in 0..7 {
                let fs = f.cast_signed() + (ft * df).cast_signed() - f_pad;
                if fs >= 0 && fs < N_BINS_44K.cast_signed() {
                    let x = &src[fs.cast_unsigned() * C_MID..(fs.cast_unsigned() + 1) * C_MID];
                    let w = &w_tfc[(tt * 7 + ft) * C_MID..(tt * 7 + ft + 1) * C_MID];
                    for c in 0..C_MID {
                        out[c] = x[c].mul_add(w[c], out[c]);
                    }
                }
            }
        }
        dst[f * C_MID..(f + 1) * C_MID].copy_from_slice(&out);
    }
}

/// Preallocated zero-allocation streaming state and scratchpad for `WaveformHead44k`.
pub struct WaveformHead44kState {
    max_chunk: usize,
    src: SourceState44k,
    harm_tail_22k: [f32; HARM_LAG_22K],
    noise_tail_44k: [f32; OLA_LAG_44K],
    up_hist: Vec<f32>,
    blk_hist: [Vec<f32>; 3],
    ola_buf: [f32; OLA_LAG_44K],
    ola_primes: usize,
    has_last_tf: bool,
    last_gh_r: [f32; N_LF_BINS],
    last_gh_i: [f32; N_LF_BINS],
    last_gn_r: [f32; N_BINS_44K],
    last_gn_i: [f32; N_BINS_44K],
    // Scratch buffers
    z_norm: Vec<f32>,
    up_raw: Vec<f32>,
    up_work: Vec<f32>,
    sub_dw: Vec<f32>,
    sub_norm: Vec<f32>,
    gains: Vec<f32>,
    anchors: Vec<f32>,
    spec_feat: Vec<f32>,
    h2d: Vec<f32>,
    h2d_norm: Vec<f32>,
    dw2d_out: Vec<f32>,
    pw1_out: Vec<f32>,
    phase_raw: Vec<f32>,
    xq_scratch: Vec<i8>,
    xs_scratch: Vec<f32>,
    ph_re: [f32; N_LF_BINS],
    ph_im: [f32; N_LF_BINS],
    pn_re: [f32; N_BINS_44K],
    pn_im: [f32; N_BINS_44K],
    fft256_re: [f32; 256],
    fft256_im: [f32; 256],
    fft512_re: [f32; 512],
    fft512_im: [f32; 512],
    ifft512_re: [f32; 512],
    ifft512_im: [f32; 512],
}

impl WaveformHead44kState {
    /// Preallocates all `44.1 kHz` head histories and scratchpads once for chunks up to `max_chunk`.
    #[must_use]
    pub fn new(max_chunk: usize) -> Self {
        let mc = max_chunk.max(1);
        let sub_mc = 2 * mc;
        let blk_hist = core::array::from_fn(|i| {
            let dt = BLOCK_SPECS[i].2;
            vec![0.0_f32; 2 * dt * N_BINS_44K * C_MID]
        });
        Self {
            max_chunk: mc,
            src: SourceState44k::default(),
            harm_tail_22k: [0.0; HARM_LAG_22K],
            noise_tail_44k: [0.0; OLA_LAG_44K],
            up_hist: vec![0.0; 2 * TRUNK_DIM_V8],
            blk_hist,
            ola_buf: [0.0; OLA_LAG_44K],
            ola_primes: 0,
            has_last_tf: false,
            last_gh_r: [0.0; N_LF_BINS],
            last_gh_i: [0.0; N_LF_BINS],
            last_gn_r: [0.0; N_BINS_44K],
            last_gn_i: [0.0; N_BINS_44K],
            z_norm: vec![0.0; mc * TRUNK_DIM_V8],
            up_raw: vec![0.0; mc * 2 * TRUNK_DIM_V8],
            up_work: vec![0.0; (2 + sub_mc) * TRUNK_DIM_V8],
            sub_dw: vec![0.0; sub_mc * TRUNK_DIM_V8],
            sub_norm: vec![0.0; sub_mc * TRUNK_DIM_V8],
            gains: vec![0.0; sub_mc * 2 * N_BINS_44K],
            anchors: vec![0.0; sub_mc * N_ANCHORS * COND_CH],
            spec_feat: vec![0.0; N_BINS_44K * SPEC_IN_CH],
            h2d: vec![0.0; N_BINS_44K * C_MID],
            h2d_norm: vec![0.0; N_BINS_44K * C_MID],
            dw2d_out: vec![0.0; N_BINS_44K * C_MID],
            pw1_out: vec![0.0; N_BINS_44K * C_EXP],
            phase_raw: vec![0.0; N_BINS_44K * 4],
            xq_scratch: vec![0; (sub_mc * TRUNK_DIM_V8).max(N_BINS_44K * C_EXP)],
            xs_scratch: vec![0.0; sub_mc.max(N_BINS_44K)],
            ph_re: [0.0; N_LF_BINS],
            ph_im: [0.0; N_LF_BINS],
            pn_re: [0.0; N_BINS_44K],
            pn_im: [0.0; N_BINS_44K],
            fft256_re: [0.0; 256],
            fft256_im: [0.0; 256],
            fft512_re: [0.0; 512],
            fft512_im: [0.0; 512],
            ifft512_re: [0.0; 512],
            ifft512_im: [0.0; 512],
        }
    }

    /// Resets all causal histories and OLA buffers to zero for a new utterance.
    pub fn reset(&mut self) {
        self.src.reset();
        self.harm_tail_22k.fill(0.0);
        self.noise_tail_44k.fill(0.0);
        self.up_hist.fill(0.0);
        for h in &mut self.blk_hist {
            h.fill(0.0);
        }
        self.ola_buf.fill(0.0);
        self.ola_primes = 0;
        self.has_last_tf = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn avx2_dw2d_matches_portable_bits_at_edges() {
        if !crate::kernels::avx2_test_available() {
            return;
        }
        let len = N_BINS_44K * C_MID;
        let src: Vec<_> = (0..3 * len).map(|i| (i % 71) as f32 / 39.0 - 1.0).collect();
        let mut expected = vec![0.0; len];
        let mut got = vec![0.0; len];
        for df in [1, 2, 4] {
            let (s0, s1, s2) = (&src[..len], &src[len..2 * len], &src[2 * len..]);
            let weights = &src[..21 * C_MID];
            let bias = [0.125; C_MID];
            dw2d_c16_f513_scalar(s0, s1, s2, weights, &bias, &mut expected, df);
            crate::kernels::dispatch!(dw2d_c16_f513_scalar(s0, s1, s2, weights, &bias, &mut got, df));
            for (a, b) in got.iter().zip(&expected) {
                assert_eq!(a.to_bits(), b.to_bits(), "df={df}");
            }
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn fast_rfft1024_roundtrips_and_matches_dft() {
        let fft = FastRfft1024::new();
        let mut x = [0.0_f32; N_FFT_44K];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = libm::sinf((i as f32) * 0.13) + 0.4 * libm::cosf((i as f32) * 0.71);
        }
        let mut re = [0.0_f32; N_BINS_44K];
        let mut im = [0.0_f32; N_BINS_44K];
        let mut w_re = [0.0_f32; 512];
        let mut w_im = [0.0_f32; 512];
        let mut t_re = [0.0_f32; 512];
        let mut t_im = [0.0_f32; 512];
        fft.rfft(&x, &mut re, &mut im, &mut w_re, &mut w_im);

        // Spot-check exact DFT on 4 bins (DC, 7, 256, 512)
        for &k in &[0_usize, 7, 256, 512] {
            let mut dr = 0.0_f64;
            let mut di = 0.0_f64;
            for (n, &xn) in x.iter().enumerate() {
                let ang = -TAU * ((k * n) as f64) / (N_FFT_44K as f64);
                dr += f64::from(xn) * libm::cos(ang);
                di += f64::from(xn) * libm::sin(ang);
            }
            assert!((f64::from(re[k]) - dr).abs() < 1e-3, "re mismatch bin {k}");
            assert!((f64::from(im[k]) - di).abs() < 1e-3, "im mismatch bin {k}");
        }

        let mut rec = [0.0_f32; N_FFT_44K];
        fft.irfft(&re, &im, &mut rec, &mut w_re, &mut w_im, &mut t_re, &mut t_im);
        let max_err = x
            .iter()
            .zip(&rec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-5, "FastRfft1024 roundtrip err={max_err}");
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn source_state_44k_is_chirp_free_and_unvoiced_zero() {
        let mut inv_sqrt_h = [0.0_f32; MAX_HARMONICS_22K];
        for (i, slot) in inv_sqrt_h.iter_mut().enumerate() {
            *slot = (1.0_f64 / libm::sqrt((i + 1) as f64)) as f32;
        }
        let mut raised_cos = [0.0_f64; 256];
        for (i, slot) in raised_cos.iter_mut().enumerate() {
            *slot = 0.5 - 0.5 * libm::cos(PI * ((i + 1) as f64) / 256.0);
        }
        let mut st = SourceState44k::new();
        let mut h = [0.0_f32; 256];
        let mut n = [0.0_f32; HOP_SAMPLES_44K];

        synthesize_source_44k_frame(50.0, 0.0, 42, &mut st, &inv_sqrt_h, &raised_cos, &mut h, &mut n);
        assert!(h.iter().all(|&v| v == 0.0));
        assert!(n.iter().all(|v| v.is_finite()));
        assert_eq!(st.noise_sample_index, HOP_SAMPLES_44K as u64);

        // UV -> V onset at 220 Hz must advance phase at flat 220 Hz (no 50->220 chirp).
        let phase_before = st.phase_f64;
        synthesize_source_44k_frame(220.0, 1.0, 42, &mut st, &inv_sqrt_h, &raised_cos, &mut h, &mut n);
        let expected_phi = (phase_before + (TAU / 22_050.0) * 256.0 * 220.0).rem_euclid(TAU);
        assert!(
            (st.phase_f64 - expected_phi).abs() < 1e-10,
            "UV->V onset phase mismatch: {} vs {expected_phi}",
            st.phase_f64
        );

        // V -> UV fade-out with dummy 50 Hz must hold 220 Hz flat.
        let phase_v = st.phase_f64;
        synthesize_source_44k_frame(50.0, 0.0, 42, &mut st, &inv_sqrt_h, &raised_cos, &mut h, &mut n);
        let expected_fade = (phase_v + (TAU / 22_050.0) * 256.0 * 220.0).rem_euclid(TAU);
        assert!(
            (st.phase_f64 - expected_fade).abs() < 1e-10,
            "V->UV fade phase mismatch: {} vs {expected_fade}",
            st.phase_f64
        );
    }
}
