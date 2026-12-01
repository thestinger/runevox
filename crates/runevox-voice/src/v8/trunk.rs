//! `RuneVox` v8 strictly-causal multi-speaker acoustic trunk (`8x 256/448`, `L=1` free lookahead,
//! zero-MAC output-side `FiLM` folded directly into the `W8A8` GEMM epilogue).

use runevox_model::Archive;

use crate::kernels::{
    Epilogue, LinearLayer, PackedLinear, depthwise_conv1d_tm, rmsnorm_unit_rows,
    transpose_dw_weights,
};
use crate::planner::PhrasePlan;
use crate::schema::{SchemaError, load_linear_layer, read_f32_tensor};
use crate::v8::schema::{TRUNK_DIM_V8, TRUNK_EXP_V8, VoicePackV8};

const DILATIONS: [usize; 8] = [1, 2, 4, 8, 1, 2, 4, 8];
const INPUT_LOOKAHEAD: usize = 1;

struct CausalBlockV8 {
    dilation: usize,
    left_pad: usize,
    dw_tap_major: Vec<f32>,
    pw1: LinearLayer,
    pw2: LinearLayer,
}

/// Per-block pre-folded `FiLM` parameters for a plugged-in `.rvvoice` (`0` extra hot-path MACs).
#[derive(Clone, Debug)]
pub struct PreparedTrunkBlockFilm {
    /// Output-side `pw1` `FiLM` scale (`[448]`, used on FP32 path).
    pub pw1_gamma: Vec<f32>,
    /// Pre-folded `base_pw1_scales * pw1_gamma` (`[448]`, used on `W8A8` path).
    pub pw1_eff_i8_scales: Vec<f32>,
    /// Output-side `pw1` `FiLM` bias (`[448]`).
    pub pw1_bias: Vec<f32>,
    /// Output-side `pw2` `FiLM` scale (`[256]`, used on FP32 path).
    pub pw2_gamma: Vec<f32>,
    /// Pre-folded `base_pw2_scales * pw2_gamma` (`[256]`, used on `W8A8` path).
    pub pw2_eff_i8_scales: Vec<f32>,
    /// Output-side `pw2` `FiLM` bias (`[256]`).
    pub pw2_bias: Vec<f32>,
}

/// Pre-folded trunk `FiLM` table computed once when attaching a `.rvvoice` pack to a `UnifiedTrunkV8`.
#[derive(Clone, Debug)]
pub struct PreparedTrunkVoice {
    /// Acoustic trunk input bias (`[256]`).
    pub tr_in_bias: Vec<f32>,
    /// Per-block pre-folded `FiLM` controls for the 8 causal trunk blocks.
    pub blocks: [PreparedTrunkBlockFilm; 8],
}

/// Immutable packed weights for `UnifiedCausalTrunkV8` (`8x 256/448`, shared across all voices).
pub struct UnifiedTrunkV8 {
    in_proj_frame: PackedLinear,
    blocks: [CausalBlockV8; 8],
}

impl UnifiedTrunkV8 {
    /// Loads and packs `UnifiedCausalTrunkV8` weights from a validated `RuneVox` v8 base archive.
    ///
    /// # Errors
    ///
    /// Returns a schema error if any required tensor is missing or invalid.
    pub(crate) fn from_archive(archive: &Archive<'_>) -> Result<Self, SchemaError> {
        let rd = |name: &str| read_f32_tensor(archive, name);
        let in_proj_frame = PackedLinear::pack(&rd("trunk.in_proj_frame")?, None, TRUNK_DIM_V8, 8);

        let load_blk = |i: usize| -> Result<CausalBlockV8, SchemaError> {
            let dil = DILATIONS[i];
            Ok(CausalBlockV8 {
                dilation: dil,
                left_pad: 4 * dil,
                dw_tap_major: transpose_dw_weights(
                    &rd(&format!("trunk.block.{i}.dw"))?,
                    TRUNK_DIM_V8,
                    5,
                ),
                pw1: load_linear_layer(
                    archive,
                    &format!("trunk.block.{i}.pw1"),
                    None,
                    TRUNK_EXP_V8,
                    TRUNK_DIM_V8,
                )?,
                pw2: load_linear_layer(
                    archive,
                    &format!("trunk.block.{i}.pw2"),
                    None,
                    TRUNK_DIM_V8,
                    TRUNK_EXP_V8,
                )?,
            })
        };
        let blocks = [
            load_blk(0)?,
            load_blk(1)?,
            load_blk(2)?,
            load_blk(3)?,
            load_blk(4)?,
            load_blk(5)?,
            load_blk(6)?,
            load_blk(7)?,
        ];
        Ok(Self {
            in_proj_frame,
            blocks,
        })
    }

    /// Pre-folds per-voice `pw1`/`pw2` output-side `FiLM` scales into this trunk's `W8A8` per-row
    /// dequantization scales once (`< 5 µs`, `0` weight copies, `0` extra hot-path MACs).
    ///
    /// # Errors
    ///
    /// Returns a schema error if any folded scale overflows or becomes non-finite or non-positive.
    pub fn prepare_voice(&self, pack: &VoicePackV8) -> Result<PreparedTrunkVoice, SchemaError> {
        let mut blocks_vec = Vec::with_capacity(8);
        for i in 0..8 {
            let blk = &self.blocks[i];
            let fold_scales = |layer: &LinearLayer, gamma: &[f32], label: &str| -> Result<Vec<f32>, SchemaError> {
                match layer.i8_scales() {
                    None => Ok(Vec::new()),
                    Some(base_sc) => {
                        let mut out = Vec::with_capacity(base_sc.len());
                        for (oc, (&s, &g)) in base_sc.iter().zip(gamma).enumerate() {
                            let eff = s * g;
                            if !eff.is_finite() || eff <= 0.0 || !(eff * 128.0_f32).is_finite() {
                                return Err(SchemaError::new(format!(
                                    "non-finite or invalid folded W8 scale {label}[{oc}]={eff}"
                                )));
                            }
                            out.push(eff);
                        }
                        Ok(out)
                    }
                }
            };
            let pw1_eff_i8_scales = fold_scales(&blk.pw1, &pack.tr_pw1_scale[i], &format!("trunk.{i}.pw1"))?;
            let pw2_eff_i8_scales = fold_scales(&blk.pw2, &pack.tr_pw2_scale[i], &format!("trunk.{i}.pw2"))?;
            blocks_vec.push(PreparedTrunkBlockFilm {
                pw1_gamma: pack.tr_pw1_scale[i].clone(),
                pw1_eff_i8_scales,
                pw1_bias: pack.tr_pw1_bias[i].clone(),
                pw2_gamma: pack.tr_pw2_scale[i].clone(),
                pw2_eff_i8_scales,
                pw2_bias: pack.tr_pw2_bias[i].clone(),
            });
        }
        let blocks: [PreparedTrunkBlockFilm; 8] = blocks_vec
            .try_into()
            .map_err(|_| SchemaError::new("internal trunk block count mismatch"))?;
        Ok(PreparedTrunkVoice {
            tr_in_bias: pack.tr_in_bias.clone(),
            blocks,
        })
    }

    /// Streams `chunk_frames` acoustic latent frames `z[chunk_frames, 256]` for the active voice.
    ///
    /// # Panics
    ///
    /// Panics if `start + chunk_frames > plan.num_frames`, `chunk_frames > state.max_chunk`,
    /// or `z_out.len() != chunk_frames * TRUNK_DIM_V8`.
    pub fn stream_chunk(
        &self,
        plan: &PhrasePlan,
        voice: &PreparedTrunkVoice,
        start: usize,
        chunk_frames: usize,
        state: &mut TrunkStateV8,
        z_out: &mut [f32],
    ) {
        if chunk_frames == 0 {
            return;
        }
        assert!(start + chunk_frames <= plan.num_frames);
        assert!(chunk_frames <= state.max_chunk);
        assert_eq!(z_out.len(), chunk_frames * TRUNK_DIM_V8);

        let last_frame = plan.num_frames - 1;
        let frame_ctrl = &mut state.frame_ctrl[..chunk_frames * 8];
        for t in 0..chunk_frames {
            let g_la = (start + t + INPUT_LOOKAHEAD).min(last_frame);
            let fc = &mut frame_ctrl[t * 8..(t + 1) * 8];
            fc[0] = plan.v_hard[g_la];
            fc[1] = plan.f0_std[g_la];
            fc[2] = plan.rms[g_la];
            fc[3..8].copy_from_slice(&plan.timing[g_la * 5..(g_la + 1) * 5]);
        }
        self.in_proj_frame
            .forward(frame_ctrl, chunk_frames, z_out, false, Epilogue::None);

        for t in 0..chunk_frames {
            let g_la = (start + t + INPUT_LOOKAHEAD).min(last_frame);
            let p = plan.phone_idx[g_la];
            let p_row = &plan.phone_proj[p * TRUNK_DIM_V8..(p + 1) * TRUNK_DIM_V8];
            let x_row = &mut z_out[t * TRUNK_DIM_V8..(t + 1) * TRUNK_DIM_V8];
            for ((dst, &pr), &tb) in x_row.iter_mut().zip(p_row).zip(&voice.tr_in_bias) {
                *dst += pr + tb;
            }
        }

        let dw_out = &mut state.dw_out[..chunk_frames * TRUNK_DIM_V8];
        let ff_mid = &mut state.ff_mid[..chunk_frames * TRUNK_EXP_V8];
        for (bi, blk) in self.blocks.iter().enumerate() {
            let film = &voice.blocks[bi];
            let lp = blk.left_pad;
            let hist_work = &mut state.bb_work[..(lp + chunk_frames) * TRUNK_DIM_V8];
            hist_work[..lp * TRUNK_DIM_V8].copy_from_slice(&state.bb_hist[bi]);
            rmsnorm_unit_rows(
                z_out,
                &mut hist_work[lp * TRUNK_DIM_V8..],
                chunk_frames,
                TRUNK_DIM_V8,
                1e-5,
            );
            state.bb_hist[bi].copy_from_slice(
                &hist_work[chunk_frames * TRUNK_DIM_V8..(lp + chunk_frames) * TRUNK_DIM_V8],
            );

            depthwise_conv1d_tm(
                hist_work,
                dw_out,
                chunk_frames,
                TRUNK_DIM_V8,
                5,
                blk.dilation,
                &blk.dw_tap_major,
                None,
            );
            blk.pw1.forward_with_film(
                dw_out,
                chunk_frames,
                ff_mid,
                false,
                Epilogue::Silu,
                &mut state.xq_scratch,
                &mut state.xs_scratch,
                &film.pw1_gamma,
                &film.pw1_eff_i8_scales,
                &film.pw1_bias,
                &mut state.fp32_film_tmp,
            );
            blk.pw2.forward_with_film(
                ff_mid,
                chunk_frames,
                z_out,
                true,
                Epilogue::None,
                &mut state.xq_scratch,
                &mut state.xs_scratch,
                &film.pw2_gamma,
                &film.pw2_eff_i8_scales,
                &film.pw2_bias,
                &mut state.fp32_film_tmp,
            );
        }
    }
}

/// Preallocated zero-allocation streaming state and scratchpad for `UnifiedTrunkV8`.
pub struct TrunkStateV8 {
    max_chunk: usize,
    bb_hist: Vec<Vec<f32>>,
    frame_ctrl: Vec<f32>,
    bb_work: Vec<f32>,
    dw_out: Vec<f32>,
    ff_mid: Vec<f32>,
    fp32_film_tmp: Vec<f32>,
    xq_scratch: Vec<i8>,
    xs_scratch: Vec<f32>,
}

impl TrunkStateV8 {
    /// Allocates all streaming histories and scratchpads once for chunks up to `max_chunk` frames.
    #[must_use]
    pub fn new(max_chunk: usize) -> Self {
        let mc = max_chunk.max(1);
        let max_lp = 4 * 8;
        let bb_hist = DILATIONS
            .iter()
            .map(|&d| vec![0.0_f32; 4 * d * TRUNK_DIM_V8])
            .collect();
        Self {
            max_chunk: mc,
            bb_hist,
            frame_ctrl: vec![0.0_f32; mc * 8],
            bb_work: vec![0.0_f32; (max_lp + mc) * TRUNK_DIM_V8],
            dw_out: vec![0.0_f32; mc * TRUNK_DIM_V8],
            ff_mid: vec![0.0_f32; mc * TRUNK_EXP_V8],
            fp32_film_tmp: vec![0.0_f32; mc * TRUNK_EXP_V8],
            xq_scratch: vec![0_i8; mc * TRUNK_EXP_V8],
            xs_scratch: vec![0.0_f32; mc],
        }
    }

    /// Resets all causal histories to zero for a new utterance (no allocation).
    pub fn reset(&mut self) {
        for h in &mut self.bb_hist {
            h.fill(0.0);
        }
    }
}
