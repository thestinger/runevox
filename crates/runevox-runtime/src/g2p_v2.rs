//! Executes the arbitrary-length Inkling 2 Mini `PonderNet` G2P v2 model in `#![forbid(unsafe_code)]` Rust.
//!
//! Architecture:
//! - Unique Entry: `src_emb + left_emb + right_emb -> RMSNorm -> DWConv(k=5) + PW -> 1L BiGRU`
//! - Looped Core (up to `K_MAX = 5` passes): every pass re-anchors to `h_entry`, applies
//!   depth-query `CrossPassController` messaging over all previous-pass core outputs (`k >= 1`),
//!   and runs 2 `LocalAttnBlock`s (`window = 8`, `DWConv k=5`, `FFN 416`).
//! - Learned Per-Word Halting Gate (`PonderNet`): exits early once cumulative halt probability
//!   `cdf >= halt_threshold`, running the unique Exit `LocalAttnBlock` once.
//! - Stateless Monotonic RNN-T Transducer (`P1 + P2 + PF`) with width-4 beam search and soft
//!   primary-stress constraint over the exact 74-token reversible folded-stress IPA inventory.

use runevox_model::Archive;
use runevox_model::g2p::{
    self, V2_ATTENTION_HEADS, V2_CORE_BLOCKS, V2_EDGE_CAP, V2_FF_CHANNELS, V2_GATE_RANK,
    V2_HEAD_DIM, V2_LOCAL_WINDOW, V2_MAX_GRAPHEMES, V2_MAX_LOOPS, V2_MAX_SOURCE_TOKENS,
    V2_MODEL_CHANNELS, V2_PRIMARY_ID_END, V2_PRIMARY_ID_START, V2_REL_BIAS_LEN, V2_SRC_VOCAB_SIZE,
    V2_TARGET_TOKENS, V2_TGT_VOCAB_SIZE,
};

use crate::dynamic_matrix::float32_projection;
use crate::g2p::G2pError;

const V2_BOS_SRC: u8 = 1;
const V2_EOS_SRC: u8 = 2;
const V2_APOS_SRC: u8 = 3;
const V2_A_SRC: u8 = 4;
const V2_RMS_EPS: f32 = 1e-5;
const V2_GRU_HIDDEN: usize = V2_MODEL_CHANNELS / 2;
const V2_GRU_GATES: usize = 3 * V2_GRU_HIDDEN;
const V2_QKV_CHANNELS: usize = 3 * V2_MODEL_CHANNELS;
const V2_BEAM_SIZE: usize = 4;
const V2_MAX_PER_FRAME: usize = 3;
const V2_MAX_EMIT_TOKENS: usize = V2_MAX_SOURCE_TOKENS * V2_MAX_PER_FRAME;
const V2_DUP_PRIMARY_PENALTY: f32 = 1.2;
const V2_NO_PRIMARY_PENALTY: f32 = 1.0;

#[derive(Clone, Copy)]
struct TokenSeq {
    len: u8,
    buf: [u8; V2_MAX_EMIT_TOKENS],
}

impl TokenSeq {
    const fn empty() -> Self {
        Self {
            len: 0,
            buf: [0; V2_MAX_EMIT_TOKENS],
        }
    }

    fn as_slice(&self) -> &[u8] {
        &self.buf[..usize::from(self.len)]
    }

    fn with_pushed(mut self, tok: u8) -> Self {
        let idx = usize::from(self.len);
        debug_assert!(idx < V2_MAX_EMIT_TOKENS);
        self.buf[idx] = tok;
        self.len += 1;
        self
    }
}

#[derive(Clone, Copy)]
struct BeamEntry {
    score: f32,
    toks: TokenSeq,
    a: usize,
    pa: usize,
    has_prim: usize,
}

/// Owns all unpacked float32 weights for G2P v2 (`Inkling2PonderTransducer`).
pub(crate) struct Inkling2Model {
    halt_threshold: f32,
    halt_step_bias: [f32; V2_MAX_LOOPS],
    src_emb: Vec<f32>,
    left_emb: Vec<f32>,
    right_emb: Vec<f32>,
    emb_norm: Vec<f32>,
    entry_dw_w: Vec<f32>,
    entry_dw_b: Vec<f32>,
    entry_pw: LinearLayer,
    entry_norm: Vec<f32>,
    bigru_fwd: GruDirection,
    bigru_rev: GruDirection,
    core: [LocalAttnBlock; V2_CORE_BLOCKS],
    controllers: [CrossPassController; V2_CORE_BLOCKS],
    halt_norm: Vec<f32>,
    halt_proj_w: Vec<f32>,
    halt_proj_b: f32,
    exit_block: LocalAttnBlock,
    enc_norm: Vec<f32>,
    enc_proj: LinearLayer,
    p1_emb: Vec<f32>,
    p2_emb: Vec<f32>,
    pf_emb: Vec<f32>,
    joint_out: LinearLayer,
}

struct LinearLayer {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    in_dim: usize,
    out_dim: usize,
}

impl LinearLayer {
    fn from_archive(
        archive: &Archive<'_>,
        weight_name: &str,
        bias_name: Option<&str>,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self, G2pError> {
        let weight = read_tensor(archive, weight_name)?;
        let bias = match bias_name {
            Some(b) => Some(read_tensor(archive, b)?),
            None => None,
        };
        Ok(Self {
            weight,
            bias,
            in_dim,
            out_dim,
        })
    }

    fn run(&self, input: &[f32], rows: usize, output: &mut Vec<f32>) {
        debug_assert_eq!(input.len(), rows * self.in_dim);
        output.resize(rows * self.out_dim, 0.0);
        float32_projection(
            input,
            rows,
            self.in_dim,
            self.out_dim,
            &self.weight,
            true,
            self.bias.as_deref(),
            output,
        );
    }
}

struct GruDirection {
    w_ih: LinearLayer,
    w_hh: LinearLayer,
}

impl GruDirection {
    fn from_archive(archive: &Archive<'_>, suffix: &str) -> Result<Self, G2pError> {
        Ok(Self {
            w_ih: LinearLayer::from_archive(
                archive,
                &format!("entry_bigru.weight_ih_l0{suffix}"),
                Some(&format!("entry_bigru.bias_ih_l0{suffix}")),
                V2_MODEL_CHANNELS,
                V2_GRU_GATES,
            )?,
            w_hh: LinearLayer::from_archive(
                archive,
                &format!("entry_bigru.weight_hh_l0{suffix}"),
                Some(&format!("entry_bigru.bias_hh_l0{suffix}")),
                V2_GRU_HIDDEN,
                V2_GRU_GATES,
            )?,
        })
    }
}

struct LocalAttnBlock {
    rel_bias: Vec<f32>,
    norm1: Vec<f32>,
    qkv: LinearLayer,
    out_proj: LinearLayer,
    norm_conv: Vec<f32>,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    pwconv: LinearLayer,
    norm2: Vec<f32>,
    ff1: LinearLayer,
    ff2: LinearLayer,
}

impl LocalAttnBlock {
    fn from_archive(archive: &Archive<'_>, prefix: &str) -> Result<Self, G2pError> {
        Ok(Self {
            rel_bias: read_tensor(archive, &format!("{prefix}.rel_bias"))?,
            norm1: read_tensor(archive, &format!("{prefix}.norm1.weight"))?,
            qkv: LinearLayer::from_archive(
                archive,
                &format!("{prefix}.qkv.weight"),
                None,
                V2_MODEL_CHANNELS,
                V2_QKV_CHANNELS,
            )?,
            out_proj: LinearLayer::from_archive(
                archive,
                &format!("{prefix}.out_proj.weight"),
                None,
                V2_MODEL_CHANNELS,
                V2_MODEL_CHANNELS,
            )?,
            norm_conv: read_tensor(archive, &format!("{prefix}.norm_conv.weight"))?,
            dw_w: read_tensor(archive, &format!("{prefix}.dwconv.weight"))?,
            dw_b: read_tensor(archive, &format!("{prefix}.dwconv.bias"))?,
            pwconv: LinearLayer::from_archive(
                archive,
                &format!("{prefix}.pwconv.weight"),
                Some(&format!("{prefix}.pwconv.bias")),
                V2_MODEL_CHANNELS,
                V2_MODEL_CHANNELS,
            )?,
            norm2: read_tensor(archive, &format!("{prefix}.norm2.weight"))?,
            ff1: LinearLayer::from_archive(
                archive,
                &format!("{prefix}.ff1.weight"),
                Some(&format!("{prefix}.ff1.bias")),
                V2_MODEL_CHANNELS,
                V2_FF_CHANNELS,
            )?,
            ff2: LinearLayer::from_archive(
                archive,
                &format!("{prefix}.ff2.weight"),
                Some(&format!("{prefix}.ff2.bias")),
                V2_FF_CHANNELS,
                V2_MODEL_CHANNELS,
            )?,
        })
    }
}

struct CrossPassController {
    h_norm: Vec<f32>,
    m_norm: Vec<f32>,
    query_proj: LinearLayer,
    fg_down: LinearLayer,
    fg_up: LinearLayer,
    in_down: LinearLayer,
    in_up: LinearLayer,
}

impl CrossPassController {
    fn from_archive(archive: &Archive<'_>, prefix: &str) -> Result<Self, G2pError> {
        Ok(Self {
            h_norm: read_tensor(archive, &format!("{prefix}.h_norm.weight"))?,
            m_norm: read_tensor(archive, &format!("{prefix}.m_norm.weight"))?,
            query_proj: LinearLayer::from_archive(
                archive,
                &format!("{prefix}.query_proj.weight"),
                None,
                V2_MODEL_CHANNELS,
                V2_MODEL_CHANNELS,
            )?,
            fg_down: LinearLayer::from_archive(
                archive,
                &format!("{prefix}.fg_down.weight"),
                Some(&format!("{prefix}.fg_down.bias")),
                2 * V2_MODEL_CHANNELS,
                V2_GATE_RANK,
            )?,
            fg_up: LinearLayer::from_archive(
                archive,
                &format!("{prefix}.fg_up.weight"),
                Some(&format!("{prefix}.fg_up.bias")),
                V2_GATE_RANK,
                V2_MODEL_CHANNELS,
            )?,
            in_down: LinearLayer::from_archive(
                archive,
                &format!("{prefix}.in_down.weight"),
                Some(&format!("{prefix}.in_down.bias")),
                2 * V2_MODEL_CHANNELS,
                V2_GATE_RANK,
            )?,
            in_up: LinearLayer::from_archive(
                archive,
                &format!("{prefix}.in_up.weight"),
                Some(&format!("{prefix}.in_up.bias")),
                V2_GATE_RANK,
                V2_MODEL_CHANNELS,
            )?,
        })
    }
}

/// Reusable scratch buffers for zero-allocation G2P v2 inference across words.
pub(crate) struct WorkspaceV2 {
    h_entry: Vec<f32>,
    h: Vec<f32>,
    norm_buf: Vec<f32>,
    conv_buf: Vec<f32>,
    proj_buf: Vec<f32>,
    qkv: Vec<f32>,
    attn_out: Vec<f32>,
    ff_buf: Vec<f32>,
    gru_gi: Vec<f32>,
    gru_gh: Vec<f32>,
    gru_state: [f32; V2_GRU_HIDDEN],
    prev_stack: [Vec<f32>; V2_CORE_BLOCKS],
    cur_stack: [Vec<f32>; V2_CORE_BLOCKS],
    ctrl_q: Vec<f32>,
    ctrl_msg: Vec<f32>,
    ctrl_mn: Vec<f32>,
    ctrl_pair: Vec<f32>,
    ctrl_rank: Vec<f32>,
    ctrl_gate_fg: Vec<f32>,
    ctrl_gate_in: Vec<f32>,
    enc_h: Vec<f32>,
    joint_in: [f32; V2_MODEL_CHANNELS],
    joint_logits: Vec<f32>,
    attn_scores: [f32; V2_REL_BIAS_LEN],
    beams: Vec<BeamEntry>,
    active: Vec<BeamEntry>,
    finished: Vec<BeamEntry>,
    next_active: Vec<BeamEntry>,
    merged: Vec<BeamEntry>,
}

impl WorkspaceV2 {
    pub(crate) fn new() -> Self {
        let cap_d = V2_MAX_SOURCE_TOKENS * V2_MODEL_CHANNELS;
        Self {
            h_entry: Vec::with_capacity(cap_d),
            h: Vec::with_capacity(cap_d),
            norm_buf: Vec::with_capacity(cap_d),
            conv_buf: Vec::with_capacity(cap_d),
            proj_buf: Vec::with_capacity(cap_d),
            qkv: Vec::with_capacity(V2_MAX_SOURCE_TOKENS * V2_QKV_CHANNELS),
            attn_out: Vec::with_capacity(cap_d),
            ff_buf: Vec::with_capacity(V2_MAX_SOURCE_TOKENS * V2_FF_CHANNELS),
            gru_gi: Vec::with_capacity(V2_MAX_SOURCE_TOKENS * V2_GRU_GATES),
            gru_gh: Vec::with_capacity(V2_GRU_GATES),
            gru_state: [0.0; V2_GRU_HIDDEN],
            prev_stack: [Vec::with_capacity(cap_d), Vec::with_capacity(cap_d)],
            cur_stack: [Vec::with_capacity(cap_d), Vec::with_capacity(cap_d)],
            ctrl_q: Vec::with_capacity(cap_d),
            ctrl_msg: Vec::with_capacity(cap_d),
            ctrl_mn: Vec::with_capacity(cap_d),
            ctrl_pair: Vec::with_capacity(cap_d * 2),
            ctrl_rank: Vec::with_capacity(V2_MAX_SOURCE_TOKENS * V2_GATE_RANK),
            ctrl_gate_fg: Vec::with_capacity(cap_d),
            ctrl_gate_in: Vec::with_capacity(cap_d),
            enc_h: Vec::with_capacity(cap_d),
            joint_in: [0.0; V2_MODEL_CHANNELS],
            joint_logits: Vec::with_capacity(V2_TGT_VOCAB_SIZE),
            attn_scores: [0.0; V2_REL_BIAS_LEN],
            beams: Vec::with_capacity(V2_BEAM_SIZE),
            active: Vec::with_capacity(V2_BEAM_SIZE * V2_BEAM_SIZE),
            finished: Vec::with_capacity(V2_BEAM_SIZE * (V2_MAX_PER_FRAME + 1)),
            next_active: Vec::with_capacity(V2_BEAM_SIZE * V2_BEAM_SIZE),
            merged: Vec::with_capacity(V2_BEAM_SIZE * (V2_MAX_PER_FRAME + 1)),
        }
    }
}

impl Inkling2Model {
    /// Loads and unpacks all G2P v2 parameters from a validated schema v2 archive.
    pub(crate) fn from_archive(archive: &Archive<'_>) -> Result<Self, G2pError> {
        let halt_threshold_vec = read_tensor(archive, "halt_threshold")?;
        let halt_step_bias_vec = read_tensor(archive, "halt_step_bias")?;
        let mut halt_step_bias = [0.0_f32; V2_MAX_LOOPS];
        halt_step_bias.copy_from_slice(&halt_step_bias_vec);

        let halt_proj_b_vec = read_tensor(archive, "halt_proj.bias")?;
        Ok(Self {
            halt_threshold: halt_threshold_vec[0],
            halt_step_bias,
            src_emb: read_tensor(archive, "src_emb.weight")?,
            left_emb: read_tensor(archive, "left_emb.weight")?,
            right_emb: read_tensor(archive, "right_emb.weight")?,
            emb_norm: read_tensor(archive, "emb_norm.weight")?,
            entry_dw_w: read_tensor(archive, "entry_dw.weight")?,
            entry_dw_b: read_tensor(archive, "entry_dw.bias")?,
            entry_pw: LinearLayer::from_archive(
                archive,
                "entry_pw.weight",
                Some("entry_pw.bias"),
                V2_MODEL_CHANNELS,
                V2_MODEL_CHANNELS,
            )?,
            entry_norm: read_tensor(archive, "entry_norm.weight")?,
            bigru_fwd: GruDirection::from_archive(archive, "")?,
            bigru_rev: GruDirection::from_archive(archive, "_reverse")?,
            core: [
                LocalAttnBlock::from_archive(archive, "core.0")?,
                LocalAttnBlock::from_archive(archive, "core.1")?,
            ],
            controllers: [
                CrossPassController::from_archive(archive, "controllers.0")?,
                CrossPassController::from_archive(archive, "controllers.1")?,
            ],
            halt_norm: read_tensor(archive, "halt_norm.weight")?,
            halt_proj_w: read_tensor(archive, "halt_proj.weight")?,
            halt_proj_b: halt_proj_b_vec[0],
            exit_block: LocalAttnBlock::from_archive(archive, "exit_block")?,
            enc_norm: read_tensor(archive, "enc_norm.weight")?,
            enc_proj: LinearLayer::from_archive(
                archive,
                "enc_proj.weight",
                Some("enc_proj.bias"),
                V2_MODEL_CHANNELS,
                V2_MODEL_CHANNELS,
            )?,
            p1_emb: read_tensor(archive, "p1_emb.weight")?,
            p2_emb: read_tensor(archive, "p2_emb.weight")?,
            pf_emb: read_tensor(archive, "pf_emb.weight")?,
            joint_out: LinearLayer::from_archive(
                archive,
                "joint_out.weight",
                Some("joint_out.bias"),
                V2_MODEL_CHANNELS,
                V2_TGT_VOCAB_SIZE,
            )?,
        })
    }

    /// Encodes one word (`1..=64` ASCII letters/apostrophes) into folded target token IDs (`1..=74`).
    pub(crate) fn predict_ids(
        &self,
        word: &str,
        ws: &mut WorkspaceV2,
    ) -> Result<Vec<u8>, G2pError> {
        let mut src_ids = [0_u8; V2_MAX_SOURCE_TOKENS];
        let src_len = encode_word_into(word, &mut src_ids)?;
        self.encode_adaptive(&src_ids[..src_len], ws);
        Ok(self.decode_beam(src_len, ws).as_slice().to_vec())
    }

    /// Phonemizes an arbitrary-length word into unfolded IPA (`V2_TARGET_TOKENS`).
    ///
    /// Words up to `V2_MAX_GRAPHEMES` (64 chars) execute in a single pass with zero chunking;
    /// longer pathological strings are safely processed in 64-char windows.
    pub(crate) fn phonemize(&self, word: &str, ws: &mut WorkspaceV2) -> String {
        let mut filtered = [0_u8; V2_MAX_GRAPHEMES];
        let mut flen = 0_usize;
        let mut out = String::with_capacity(word.len().saturating_mul(2));

        let mut flush = |buf: &[u8], out: &mut String| {
            if buf.is_empty() {
                return;
            }
            let mut src_ids = [0_u8; V2_MAX_SOURCE_TOKENS];
            src_ids[0] = V2_BOS_SRC;
            src_ids[1..=buf.len()].copy_from_slice(buf);
            src_ids[buf.len() + 1] = V2_EOS_SRC;
            let src_len = buf.len() + 2;
            self.encode_adaptive(&src_ids[..src_len], ws);
            let seq = self.decode_beam(src_len, ws);
            for &id in seq.as_slice() {
                if id > 0
                    && let Some(&tok) = V2_TARGET_TOKENS.get(usize::from(id))
                {
                    out.push_str(tok);
                }
            }
        };

        for b in word.bytes() {
            if let Some(id) = ascii_to_src_id(b) {
                filtered[flen] = id;
                flen += 1;
                if flen == V2_MAX_GRAPHEMES {
                    flush(&filtered[..flen], &mut out);
                    flen = 0;
                }
            }
        }
        if flen > 0 {
            flush(&filtered[..flen], &mut out);
        }
        out
    }

    /// Executes the Entry + `PonderNet` Looped Core + Exit encoder into `ws.enc_h` (`[T, D]`).
    fn encode_adaptive(&self, src_ids: &[u8], ws: &mut WorkspaceV2) {
        let rows = src_ids.len();
        let total = rows * V2_MODEL_CHANNELS;

        // 1. Embeddings + saturating edge-distance embeddings + emb_norm
        ws.h_entry.resize(total, 0.0);
        for (t, &sid) in src_ids.iter().enumerate() {
            let sid_u = usize::from(sid);
            debug_assert!(sid_u < V2_SRC_VOCAB_SIZE);
            let lid = t.min(V2_EDGE_CAP);
            let rid = (rows - 1 - t).min(V2_EDGE_CAP);
            let s_off = sid_u * V2_MODEL_CHANNELS;
            let l_off = lid * V2_MODEL_CHANNELS;
            let r_off = rid * V2_MODEL_CHANNELS;
            let dst = &mut ws.h_entry[t * V2_MODEL_CHANNELS..(t + 1) * V2_MODEL_CHANNELS];
            for (c, out) in dst.iter_mut().enumerate() {
                *out =
                    self.src_emb[s_off + c] + self.left_emb[l_off + c] + self.right_emb[r_off + c];
            }
        }
        rmsnorm_inplace(&mut ws.h_entry, &self.emb_norm, rows);

        // 2. Entry DWConv(k=5) + SiLU + PW residual
        rmsnorm_into(&ws.h_entry, &self.entry_norm, rows, &mut ws.norm_buf);
        depthwise_conv1d_k5(
            &ws.norm_buf,
            &self.entry_dw_w,
            &self.entry_dw_b,
            rows,
            &mut ws.conv_buf,
        );
        silu_inplace(&mut ws.conv_buf);
        self.entry_pw.run(&ws.conv_buf, rows, &mut ws.proj_buf);
        add_residual(&mut ws.h_entry, &ws.proj_buf);

        // 3. Entry 1L BiGRU residual (`h_entry = x + g_out`)
        ws.norm_buf.clear();
        ws.norm_buf.extend_from_slice(&ws.h_entry);
        run_bigru_residual(
            &self.bigru_fwd,
            &self.bigru_rev,
            &ws.norm_buf,
            rows,
            &mut ws.h_entry,
            &mut ws.gru_gi,
            &mut ws.gru_gh,
            &mut ws.gru_state,
        );

        // 4. Inkling 2 Mini Looped Core with PonderNet adaptive early-exit
        let mut has_prev = false;
        let mut remain = 1.0_f32;
        let mut cdf = 0.0_f32;

        for k in 0..V2_MAX_LOOPS {
            ws.h.clear();
            ws.h.extend_from_slice(&ws.h_entry);

            for li in 0..V2_CORE_BLOCKS {
                if has_prev {
                    run_cross_pass_controller(&self.controllers[li], rows, ws);
                }
                run_local_attn_block(&self.core[li], rows, ws);
                ws.cur_stack[li].clear();
                ws.cur_stack[li].extend_from_slice(&ws.h);
            }

            std::mem::swap(&mut ws.prev_stack, &mut ws.cur_stack);
            has_prev = true;

            if k + 1 < V2_MAX_LOOPS {
                let lam = self.halt_prob(&ws.h, rows, k, &mut ws.norm_buf);
                let q_k = lam * remain;
                remain *= 1.0 - lam;
                cdf += q_k;
                if cdf >= self.halt_threshold {
                    break;
                }
            }
        }

        // 5. Unique Exit block + final enc_norm + enc_proj
        run_local_attn_block(&self.exit_block, rows, ws);
        rmsnorm_inplace(&mut ws.h, &self.enc_norm, rows);
        self.enc_proj.run(&ws.h, rows, &mut ws.enc_h);
    }

    /// Computes `PonderNet` halting hazard `lam_k = sigmoid(halt_proj([mean(hn); max(hn)]) + step_bias[k])`.
    #[allow(clippy::cast_precision_loss)]
    fn halt_prob(&self, h: &[f32], rows: usize, step_k: usize, norm_buf: &mut Vec<f32>) -> f32 {
        rmsnorm_into(h, &self.halt_norm, rows, norm_buf);
        let inv_t = (rows as f32).recip();
        let mut acc = self.halt_proj_b + self.halt_step_bias[step_k];
        for c in 0..V2_MODEL_CHANNELS {
            let mut sum = 0.0_f32;
            let mut max_v = f32::NEG_INFINITY;
            for t in 0..rows {
                let v = norm_buf[t * V2_MODEL_CHANNELS + c];
                sum += v;
                if v > max_v {
                    max_v = v;
                }
            }
            let mean_v = sum * inv_t;
            acc += mean_v * self.halt_proj_w[c];
            acc += max_v * self.halt_proj_w[V2_MODEL_CHANNELS + c];
        }
        sigmoid(acc)
    }

    /// Stateless Monotonic RNN-T width-4 beam search with exact log-sum-exp alignment merging
    /// and pre-pruning duplicate-primary stress scoring (zero heap allocations per call).
    fn decode_beam(&self, rows: usize, ws: &mut WorkspaceV2) -> TokenSeq {
        let bos = V2_TGT_VOCAB_SIZE;
        ws.beams.clear();
        ws.beams.push(BeamEntry {
            score: 0.0,
            toks: TokenSeq::empty(),
            a: bos,
            pa: bos,
            has_prim: 0,
        });
        let mut topk: [(f32, usize); V2_BEAM_SIZE] = [(f32::NEG_INFINITY, 0); V2_BEAM_SIZE];

        for t in 0..rows {
            ws.finished.clear();
            ws.active.clear();
            ws.active.extend_from_slice(&ws.beams);

            for step in 0..=V2_MAX_PER_FRAME {
                if ws.active.is_empty() {
                    break;
                }
                ws.next_active.clear();
                for bi in 0..ws.active.len() {
                    let beam = ws.active[bi];
                    self.eval_joint_log_probs(t, beam, ws);
                    let sc_blk = beam.score + ws.joint_logits[0];
                    upsert_logaddexp(
                        &mut ws.finished,
                        sc_blk,
                        beam.toks,
                        beam.a,
                        beam.pa,
                        beam.has_prim,
                    );
                    if step < V2_MAX_PER_FRAME {
                        select_penalized_nonblank_topk(
                            &ws.joint_logits,
                            beam.has_prim == 1,
                            &mut topk,
                        );
                        expand_beam_topk(beam, &topk, &mut ws.next_active);
                    }
                }
                ws.next_active.sort_by(|a, b| b.score.total_cmp(&a.score));
                ws.next_active.truncate(V2_BEAM_SIZE);
                std::mem::swap(&mut ws.active, &mut ws.next_active);
            }
            merge_frame_beams(&mut ws.finished, &mut ws.merged, &mut ws.beams);
        }

        ws.beams
            .iter()
            .copied()
            .max_by(|a, b| final_beam_score(*a).total_cmp(&final_beam_score(*b)))
            .map_or_else(TokenSeq::empty, |b| b.toks)
    }

    fn eval_joint_log_probs(&self, t: usize, beam: BeamEntry, ws: &mut WorkspaceV2) {
        let et = &ws.enc_h[t * V2_MODEL_CHANNELS..(t + 1) * V2_MODEL_CHANNELS];
        let p1 = &self.p1_emb[beam.a * V2_MODEL_CHANNELS..(beam.a + 1) * V2_MODEL_CHANNELS];
        let p2 = &self.p2_emb[beam.pa * V2_MODEL_CHANNELS..(beam.pa + 1) * V2_MODEL_CHANNELS];
        let pf = &self.pf_emb
            [beam.has_prim * V2_MODEL_CHANNELS..(beam.has_prim + 1) * V2_MODEL_CHANNELS];
        for c in 0..V2_MODEL_CHANNELS {
            ws.joint_in[c] = (et[c] + p1[c] + p2[c] + pf[c]).tanh();
        }
        self.joint_out.run(&ws.joint_in, 1, &mut ws.joint_logits);
        log_softmax_inplace(&mut ws.joint_logits);
    }
}

/// Selects the top `V2_BEAM_SIZE` non-blank tokens AFTER applying the duplicate-primary penalty
/// so penalized duplicate stressed vowels never crowd out higher-ranking consonants.
fn select_penalized_nonblank_topk(
    log_probs: &[f32],
    has_primary: bool,
    topk: &mut [(f32, usize); V2_BEAM_SIZE],
) {
    topk.fill((f32::NEG_INFINITY, 0));
    for (nid, &lp) in log_probs.iter().enumerate().skip(1) {
        let is_prim = (V2_PRIMARY_ID_START..=V2_PRIMARY_ID_END).contains(&nid);
        let adj = if has_primary && is_prim {
            lp - V2_DUP_PRIMARY_PENALTY
        } else {
            lp
        };
        if adj > topk[V2_BEAM_SIZE - 1].0 {
            topk[V2_BEAM_SIZE - 1] = (adj, nid);
            let mut j = V2_BEAM_SIZE - 1;
            while j > 0 && topk[j].0 > topk[j - 1].0 {
                topk.swap(j, j - 1);
                j -= 1;
            }
        }
    }
}

fn expand_beam_topk(
    beam: BeamEntry,
    topk: &[(f32, usize); V2_BEAM_SIZE],
    next_active: &mut Vec<BeamEntry>,
) {
    for &(adj_lp, nid) in topk {
        if nid == 0 || !adj_lp.is_finite() {
            continue;
        }
        let is_prim = (V2_PRIMARY_ID_START..=V2_PRIMARY_ID_END).contains(&nid);
        let n_sc = beam.score + adj_lp;
        let nf = usize::from(beam.has_prim == 1 || is_prim);
        let ntoks = beam
            .toks
            .with_pushed(u8::try_from(nid).expect("target vocab fits u8"));
        upsert_logaddexp(next_active, n_sc, ntoks, nid, beam.a, nf);
    }
}

fn merge_frame_beams(
    finished: &mut Vec<BeamEntry>,
    merged: &mut Vec<BeamEntry>,
    beams: &mut Vec<BeamEntry>,
) {
    merged.clear();
    for cand in finished.drain(..) {
        if let Some(existing) = merged
            .iter_mut()
            .find(|m| m.toks.as_slice() == cand.toks.as_slice())
        {
            existing.score = log_add_exp(existing.score, cand.score);
        } else {
            merged.push(cand);
        }
    }
    merged.sort_by(|a, b| b.score.total_cmp(&a.score));
    merged.truncate(V2_BEAM_SIZE);
    beams.clear();
    beams.extend_from_slice(merged);
}

fn final_beam_score(beam: BeamEntry) -> f32 {
    if beam.has_prim == 0 && beam.toks.len >= 2 {
        beam.score - V2_NO_PRIMARY_PENALTY
    } else {
        beam.score
    }
}

#[inline]
fn log_add_exp(a: f32, b: f32) -> f32 {
    let m = a.max(b);
    if !m.is_finite() {
        return m;
    }
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn upsert_logaddexp(
    list: &mut Vec<BeamEntry>,
    score: f32,
    toks: TokenSeq,
    a: usize,
    pa: usize,
    has_prim: usize,
) {
    if let Some(existing) = list.iter_mut().find(|b| {
        b.a == a && b.pa == pa && b.has_prim == has_prim && b.toks.as_slice() == toks.as_slice()
    }) {
        existing.score = log_add_exp(existing.score, score);
    } else {
        list.push(BeamEntry {
            score,
            toks,
            a,
            pa,
            has_prim,
        });
    }
}

fn read_tensor(archive: &Archive<'_>, name: &str) -> Result<Vec<f32>, G2pError> {
    g2p::read_v2_tensor(archive, name).map_err(G2pError::from_error)
}

fn ascii_to_src_id(b: u8) -> Option<u8> {
    let lower = b.to_ascii_lowercase();
    if lower == b'\'' {
        Some(V2_APOS_SRC)
    } else if lower.is_ascii_lowercase() {
        Some(V2_A_SRC + (lower - b'a'))
    } else {
        None
    }
}

fn encode_word_into(word: &str, dst: &mut [u8; V2_MAX_SOURCE_TOKENS]) -> Result<usize, G2pError> {
    let mut len = 0_usize;
    dst[0] = V2_BOS_SRC;
    for b in word.bytes() {
        let Some(id) = ascii_to_src_id(b) else {
            return Err(G2pError::new(
                "G2P v2 direct input must contain only ASCII letters or apostrophes",
            ));
        };
        if len == V2_MAX_GRAPHEMES {
            return Err(G2pError::new(
                "G2P v2 direct input must contain 1 through 64 ASCII letters or apostrophes",
            ));
        }
        dst[len + 1] = id;
        len += 1;
    }
    if len == 0 {
        return Err(G2pError::new(
            "G2P v2 direct input must contain 1 through 64 ASCII letters or apostrophes",
        ));
    }
    dst[len + 1] = V2_EOS_SRC;
    Ok(len + 2)
}

#[allow(clippy::cast_precision_loss)]
fn rmsnorm_inplace(values: &mut [f32], weight: &[f32], rows: usize) {
    debug_assert_eq!(values.len(), rows * V2_MODEL_CHANNELS);
    let inv_d = (V2_MODEL_CHANNELS as f32).recip();
    for r in 0..rows {
        let row = &mut values[r * V2_MODEL_CHANNELS..(r + 1) * V2_MODEL_CHANNELS];
        let sq: f32 = row.iter().map(|&v| v * v).sum();
        let inv_rms = (sq * inv_d + V2_RMS_EPS).sqrt().recip();
        for (v, &w) in row.iter_mut().zip(weight) {
            *v *= inv_rms * w;
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn rmsnorm_into(input: &[f32], weight: &[f32], rows: usize, out: &mut Vec<f32>) {
    debug_assert_eq!(input.len(), rows * V2_MODEL_CHANNELS);
    out.resize(rows * V2_MODEL_CHANNELS, 0.0);
    let inv_d = (V2_MODEL_CHANNELS as f32).recip();
    for r in 0..rows {
        let src = &input[r * V2_MODEL_CHANNELS..(r + 1) * V2_MODEL_CHANNELS];
        let dst = &mut out[r * V2_MODEL_CHANNELS..(r + 1) * V2_MODEL_CHANNELS];
        let sq: f32 = src.iter().map(|&v| v * v).sum();
        let inv_rms = (sq * inv_d + V2_RMS_EPS).sqrt().recip();
        for c in 0..V2_MODEL_CHANNELS {
            dst[c] = src[c] * inv_rms * weight[c];
        }
    }
}

fn depthwise_conv1d_k5(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    rows: usize,
    out: &mut Vec<f32>,
) {
    debug_assert_eq!(input.len(), rows * V2_MODEL_CHANNELS);
    debug_assert_eq!(weight.len(), V2_MODEL_CHANNELS * 5);
    out.resize(rows * V2_MODEL_CHANNELS, 0.0);
    for t in 0..rows {
        let dst = &mut out[t * V2_MODEL_CHANNELS..(t + 1) * V2_MODEL_CHANNELS];
        dst.copy_from_slice(bias);
        for k in 0..5_usize {
            let Some(src_t) = (t + k).checked_sub(2) else {
                continue;
            };
            if src_t >= rows {
                continue;
            }
            let src = &input[src_t * V2_MODEL_CHANNELS..(src_t + 1) * V2_MODEL_CHANNELS];
            for c in 0..V2_MODEL_CHANNELS {
                dst[c] += src[c] * weight[c * 5 + k];
            }
        }
    }
}

fn silu_inplace(values: &mut [f32]) {
    for v in values.iter_mut() {
        *v *= sigmoid(*v);
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    (1.0_f32 + (-x).exp()).recip()
}

fn add_residual(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

fn log_softmax_inplace(values: &mut [f32]) {
    let max_v = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = values.iter().map(|&v| (v - max_v).exp()).sum();
    let log_z = max_v + sum_exp.ln();
    for v in values.iter_mut() {
        *v -= log_z;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_bigru_residual(
    fwd: &GruDirection,
    rev: &GruDirection,
    x_orig: &[f32],
    rows: usize,
    h_entry: &mut [f32],
    input_gates: &mut Vec<f32>,
    hidden_gates: &mut Vec<f32>,
    state: &mut [f32; V2_GRU_HIDDEN],
) {
    // Forward direction: adds into h_entry[t, 0..H]
    fwd.w_ih.run(x_orig, rows, input_gates);
    state.fill(0.0);
    for t in 0..rows {
        fwd.w_hh.run(state, 1, hidden_gates);
        let gi = &input_gates[t * V2_GRU_GATES..(t + 1) * V2_GRU_GATES];
        let dst = &mut h_entry[t * V2_MODEL_CHANNELS..t * V2_MODEL_CHANNELS + V2_GRU_HIDDEN];
        for c in 0..V2_GRU_HIDDEN {
            let r = sigmoid(gi[c] + hidden_gates[c]);
            let z = sigmoid(gi[V2_GRU_HIDDEN + c] + hidden_gates[V2_GRU_HIDDEN + c]);
            let n = (gi[2 * V2_GRU_HIDDEN + c] + r * hidden_gates[2 * V2_GRU_HIDDEN + c]).tanh();
            let h_new = (1.0 - z).mul_add(n, z * state[c]);
            state[c] = h_new;
            dst[c] += h_new;
        }
    }

    // Reverse direction: adds into h_entry[t, H..2H]
    rev.w_ih.run(x_orig, rows, input_gates);
    state.fill(0.0);
    for t in (0..rows).rev() {
        rev.w_hh.run(state, 1, hidden_gates);
        let gi = &input_gates[t * V2_GRU_GATES..(t + 1) * V2_GRU_GATES];
        let dst = &mut h_entry[t * V2_MODEL_CHANNELS + V2_GRU_HIDDEN..(t + 1) * V2_MODEL_CHANNELS];
        for c in 0..V2_GRU_HIDDEN {
            let r = sigmoid(gi[c] + hidden_gates[c]);
            let z = sigmoid(gi[V2_GRU_HIDDEN + c] + hidden_gates[V2_GRU_HIDDEN + c]);
            let n = (gi[2 * V2_GRU_HIDDEN + c] + r * hidden_gates[2 * V2_GRU_HIDDEN + c]).tanh();
            let h_new = (1.0 - z).mul_add(n, z * state[c]);
            state[c] = h_new;
            dst[c] += h_new;
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn run_cross_pass_controller(ctrl: &CrossPassController, rows: usize, ws: &mut WorkspaceV2) {
    let scale = (V2_MODEL_CHANNELS as f32).sqrt().recip();
    rmsnorm_into(&ws.h, &ctrl.h_norm, rows, &mut ws.norm_buf);
    ctrl.query_proj.run(&ws.norm_buf, rows, &mut ws.ctrl_q);

    ws.ctrl_msg.resize(rows * V2_MODEL_CHANNELS, 0.0);
    let p0 = &ws.prev_stack[0];
    let p1 = &ws.prev_stack[1];
    for t in 0..rows {
        let off = t * V2_MODEL_CHANNELS;
        let q = &ws.ctrl_q[off..off + V2_MODEL_CHANNELS];
        let v0 = &p0[off..off + V2_MODEL_CHANNELS];
        let v1 = &p1[off..off + V2_MODEL_CHANNELS];
        let mut s0 = 0.0_f32;
        let mut s1 = 0.0_f32;
        for c in 0..V2_MODEL_CHANNELS {
            s0 += v0[c] * q[c];
            s1 += v1[c] * q[c];
        }
        s0 *= scale;
        s1 *= scale;
        let m = s0.max(s1);
        let e0 = (s0 - m).exp();
        let e1 = (s1 - m).exp();
        let inv = (e0 + e1).recip();
        let w0 = e0 * inv;
        let w1 = e1 * inv;
        let dst = &mut ws.ctrl_msg[off..off + V2_MODEL_CHANNELS];
        for c in 0..V2_MODEL_CHANNELS {
            dst[c] = w0 * v0[c] + w1 * v1[c];
        }
    }

    rmsnorm_into(&ws.ctrl_msg, &ctrl.m_norm, rows, &mut ws.ctrl_mn);
    ws.ctrl_pair.resize(rows * 2 * V2_MODEL_CHANNELS, 0.0);
    for t in 0..rows {
        let off = t * V2_MODEL_CHANNELS;
        let p_off = t * 2 * V2_MODEL_CHANNELS;
        ws.ctrl_pair[p_off..p_off + V2_MODEL_CHANNELS]
            .copy_from_slice(&ws.norm_buf[off..off + V2_MODEL_CHANNELS]);
        ws.ctrl_pair[p_off + V2_MODEL_CHANNELS..p_off + 2 * V2_MODEL_CHANNELS]
            .copy_from_slice(&ws.ctrl_mn[off..off + V2_MODEL_CHANNELS]);
    }

    ctrl.fg_down.run(&ws.ctrl_pair, rows, &mut ws.ctrl_rank);
    silu_inplace(&mut ws.ctrl_rank);
    ctrl.fg_up.run(&ws.ctrl_rank, rows, &mut ws.ctrl_gate_fg);

    ctrl.in_down.run(&ws.ctrl_pair, rows, &mut ws.ctrl_rank);
    silu_inplace(&mut ws.ctrl_rank);
    ctrl.in_up.run(&ws.ctrl_rank, rows, &mut ws.ctrl_gate_in);

    for i in 0..rows * V2_MODEL_CHANNELS {
        let g_fg = sigmoid(ws.ctrl_gate_fg[i]);
        let g_in = sigmoid(ws.ctrl_gate_in[i]);
        ws.h[i] = g_fg.mul_add(ws.h[i], g_in * ws.ctrl_msg[i]);
    }
}

#[allow(clippy::cast_precision_loss)]
fn run_local_attn_block(blk: &LocalAttnBlock, rows: usize, ws: &mut WorkspaceV2) {
    let attn_scale = (V2_HEAD_DIM as f32).sqrt().recip();

    // 1. Bounded local relative-bias self-attention (`|j - i| <= V2_LOCAL_WINDOW`)
    rmsnorm_into(&ws.h, &blk.norm1, rows, &mut ws.norm_buf);
    blk.qkv.run(&ws.norm_buf, rows, &mut ws.qkv);
    ws.attn_out.resize(rows * V2_MODEL_CHANNELS, 0.0);
    ws.attn_out.fill(0.0);

    for i in 0..rows {
        let j_lo = i.saturating_sub(V2_LOCAL_WINDOW);
        let j_hi = (i + V2_LOCAL_WINDOW).min(rows - 1);
        let win_len = j_hi - j_lo + 1;

        for head in 0..V2_ATTENTION_HEADS {
            let h_off = head * V2_HEAD_DIM;
            let q = &ws.qkv[i * V2_QKV_CHANNELS + h_off..i * V2_QKV_CHANNELS + h_off + V2_HEAD_DIM];
            let rb = &blk.rel_bias[head * V2_REL_BIAS_LEN..(head + 1) * V2_REL_BIAS_LEN];

            let mut max_s = f32::NEG_INFINITY;
            for (slot, j) in (j_lo..=j_hi).enumerate() {
                let k = &ws.qkv[j * V2_QKV_CHANNELS + V2_MODEL_CHANNELS + h_off
                    ..j * V2_QKV_CHANNELS + V2_MODEL_CHANNELS + h_off + V2_HEAD_DIM];
                let mut dot = 0.0_f32;
                for c in 0..V2_HEAD_DIM {
                    dot += q[c] * k[c];
                }
                let rel_idx = (j + V2_LOCAL_WINDOW) - i;
                let s = dot * attn_scale + rb[rel_idx];
                ws.attn_scores[slot] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0_f32;
            for score in ws.attn_scores.iter_mut().take(win_len) {
                let e = (*score - max_s).exp();
                *score = e;
                sum_e += e;
            }
            let inv_e = sum_e.recip();
            let dst = &mut ws.attn_out
                [i * V2_MODEL_CHANNELS + h_off..i * V2_MODEL_CHANNELS + h_off + V2_HEAD_DIM];
            for (slot, j) in (j_lo..=j_hi).enumerate() {
                let w = ws.attn_scores[slot] * inv_e;
                let v = &ws.qkv[j * V2_QKV_CHANNELS + 2 * V2_MODEL_CHANNELS + h_off
                    ..j * V2_QKV_CHANNELS + 2 * V2_MODEL_CHANNELS + h_off + V2_HEAD_DIM];
                for c in 0..V2_HEAD_DIM {
                    dst[c] += w * v[c];
                }
            }
        }
    }

    blk.out_proj.run(&ws.attn_out, rows, &mut ws.proj_buf);
    add_residual(&mut ws.h, &ws.proj_buf);

    // 2. Local depthwise conv(k=5) + SiLU + pointwise
    rmsnorm_into(&ws.h, &blk.norm_conv, rows, &mut ws.norm_buf);
    depthwise_conv1d_k5(&ws.norm_buf, &blk.dw_w, &blk.dw_b, rows, &mut ws.conv_buf);
    silu_inplace(&mut ws.conv_buf);
    blk.pwconv.run(&ws.conv_buf, rows, &mut ws.proj_buf);
    add_residual(&mut ws.h, &ws.proj_buf);

    // 3. Feed-forward block
    rmsnorm_into(&ws.h, &blk.norm2, rows, &mut ws.norm_buf);
    blk.ff1.run(&ws.norm_buf, rows, &mut ws.ff_buf);
    silu_inplace(&mut ws.ff_buf);
    blk.ff2.run(&ws.ff_buf, rows, &mut ws.proj_buf);
    add_residual(&mut ws.h, &ws.proj_buf);
}
