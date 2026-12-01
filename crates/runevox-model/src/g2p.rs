//! Defines the `RuneVox` arbitrary-length Inkling 2 Mini `PonderNet` G2P v2 schema.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use crate::{Archive, DataType, ModelKind, TensorLayout};

/// Identifies the arbitrary-length Inkling 2 Mini `PonderNet` G2P v2 schema.
pub const SCHEMA_VERSION_V2: u32 = 2;

/// Hidden dimension of the G2P v2 encoder and transducer.
pub const V2_MODEL_CHANNELS: usize = 160;
/// Number of local self-attention heads in G2P v2 blocks.
pub const V2_ATTENTION_HEADS: usize = 8;
/// Width of one G2P v2 attention head.
pub const V2_HEAD_DIM: usize = V2_MODEL_CHANNELS / V2_ATTENTION_HEADS;
/// Number of shared looped core blocks in G2P v2.
pub const V2_CORE_BLOCKS: usize = 2;
/// Maximum number of adaptive `PonderNet` recursion passes in G2P v2.
pub const V2_MAX_LOOPS: usize = 5;
/// Local self-attention half-window radius (`|j - i| <= V2_LOCAL_WINDOW`).
pub const V2_LOCAL_WINDOW: usize = 8;
/// Number of learned relative-position attention bias buckets per head.
pub const V2_REL_BIAS_LEN: usize = 2 * V2_LOCAL_WINDOW + 1;
/// Feed-forward intermediate width in G2P v2 blocks.
pub const V2_FF_CHANNELS: usize = 416;
/// Saturating word-boundary distance cap for left/right edge embeddings.
pub const V2_EDGE_CAP: usize = 8;
/// Low-rank gate bottleneck width in G2P v2 cross-pass controllers.
pub const V2_GATE_RANK: usize = 32;
/// Number of G2P v2 grapheme vocabulary entries (`0=pad, 1=^, 2=$, 3=', 4..=29=a..=z`).
pub const V2_SRC_VOCAB_SIZE: usize = 30;
/// Number of G2P v2 transducer output classes (`0=blank, 1..=74=folded IPA`).
pub const V2_TGT_VOCAB_SIZE: usize = 75;
/// Maximum graphemes per single-pass G2P v2 invocation.
pub const V2_MAX_GRAPHEMES: usize = 64;
/// Maximum source sequence length including `^` and `$` boundary markers.
pub const V2_MAX_SOURCE_TOKENS: usize = V2_MAX_GRAPHEMES + 2;
/// First folded target ID carrying primary stress `ˈ`.
pub const V2_PRIMARY_ID_START: usize = 42;
/// Last folded target ID carrying primary stress `ˈ` (inclusive).
pub const V2_PRIMARY_ID_END: usize = 56;
/// Exact number of logical tensors required by G2P schema v2 (excluding `.scale` siblings).
pub const V2_LOGICAL_TENSOR_COUNT: usize = 94;

/// Exact 75-entry folded-stress IPA vocabulary for G2P v2 (`0` is RNN-T blank).
pub const V2_TARGET_TOKENS: [&str; V2_TGT_VOCAB_SIZE] = [
    "<blk>", "A", "I", "O", "W", "Y", "b", "d", "f", "h", "i", "j", "k", "l", "m", "n", "p", "s",
    "t", "u", "v", "w", "z", "æ", "ð", "ŋ", "ɑ", "ɔ", "ə", "ɛ", "ɜ", "ɡ", "ɪ", "ɹ", "ɾ", "ʃ", "ʊ",
    "ʌ", "ʒ", "ʔ", "ʤ", "ʧ", "ˈA", "ˈI", "ˈO", "ˈW", "ˈY", "ˈi", "ˈu", "ˈæ", "ˈɑ", "ˈɔ", "ˈɛ",
    "ˈɜ", "ˈɪ", "ˈʊ", "ˈʌ", "ˌA", "ˌI", "ˌO", "ˌW", "ˌY", "ˌi", "ˌu", "ˌæ", "ˌɑ", "ˌɔ", "ˌɛ", "ˌɜ",
    "ˌɪ", "ˌʊ", "ˌʌ", "θ", "ᵊ", "ᵻ",
];

/// Describes one tensor required by the semantic G2P schema.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorSpec {
    name: String,
    dimensions: Vec<u64>,
}

impl TensorSpec {
    /// Returns the canonical tensor name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the required logical dimensions.
    #[must_use]
    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }
}

/// Returns the complete G2P v2 logical tensor specification (excluding `.scale` siblings).
///
/// # Panics
///
/// Panics when the statically defined logical tensor count is inconsistent.
#[must_use]
pub fn v2_tensor_specs() -> Vec<TensorSpec> {
    let d = V2_MODEL_CHANNELS;
    let gru_h = d / 2;
    let gru_gates = 3 * gru_h;
    let qkv = 3 * d;
    let mut specs = vec![
        float_vector("halt_threshold", 1),
        float_vector("halt_step_bias", V2_MAX_LOOPS),
        float_shape("src_emb.weight", &[V2_SRC_VOCAB_SIZE, d]),
        float_shape("left_emb.weight", &[V2_EDGE_CAP + 1, d]),
        float_shape("right_emb.weight", &[V2_EDGE_CAP + 1, d]),
        float_vector("emb_norm.weight", d),
        float_shape("entry_dw.weight", &[d, 5]),
        float_vector("entry_dw.bias", d),
        float_shape("entry_pw.weight", &[d, d]),
        float_vector("entry_pw.bias", d),
        float_vector("entry_norm.weight", d),
        float_shape("entry_bigru.weight_ih_l0", &[gru_gates, d]),
        float_shape("entry_bigru.weight_hh_l0", &[gru_gates, gru_h]),
        float_vector("entry_bigru.bias_ih_l0", gru_gates),
        float_vector("entry_bigru.bias_hh_l0", gru_gates),
        float_shape("entry_bigru.weight_ih_l0_reverse", &[gru_gates, d]),
        float_shape("entry_bigru.weight_hh_l0_reverse", &[gru_gates, gru_h]),
        float_vector("entry_bigru.bias_ih_l0_reverse", gru_gates),
        float_vector("entry_bigru.bias_hh_l0_reverse", gru_gates),
    ];
    for prefix in ["core.0", "core.1", "exit_block"] {
        specs.extend([
            float_shape(
                &format!("{prefix}.rel_bias"),
                &[V2_ATTENTION_HEADS, V2_REL_BIAS_LEN],
            ),
            float_vector(&format!("{prefix}.norm1.weight"), d),
            float_shape(&format!("{prefix}.qkv.weight"), &[qkv, d]),
            float_shape(&format!("{prefix}.out_proj.weight"), &[d, d]),
            float_vector(&format!("{prefix}.norm_conv.weight"), d),
            float_shape(&format!("{prefix}.dwconv.weight"), &[d, 5]),
            float_vector(&format!("{prefix}.dwconv.bias"), d),
            float_shape(&format!("{prefix}.pwconv.weight"), &[d, d]),
            float_vector(&format!("{prefix}.pwconv.bias"), d),
            float_vector(&format!("{prefix}.norm2.weight"), d),
            float_shape(&format!("{prefix}.ff1.weight"), &[V2_FF_CHANNELS, d]),
            float_vector(&format!("{prefix}.ff1.bias"), V2_FF_CHANNELS),
            float_shape(&format!("{prefix}.ff2.weight"), &[d, V2_FF_CHANNELS]),
            float_vector(&format!("{prefix}.ff2.bias"), d),
        ]);
    }
    for prefix in ["controllers.0", "controllers.1"] {
        specs.extend([
            float_vector(&format!("{prefix}.h_norm.weight"), d),
            float_vector(&format!("{prefix}.m_norm.weight"), d),
            float_shape(&format!("{prefix}.query_proj.weight"), &[d, d]),
            float_shape(&format!("{prefix}.fg_down.weight"), &[V2_GATE_RANK, 2 * d]),
            float_vector(&format!("{prefix}.fg_down.bias"), V2_GATE_RANK),
            float_shape(&format!("{prefix}.fg_up.weight"), &[d, V2_GATE_RANK]),
            float_vector(&format!("{prefix}.fg_up.bias"), d),
            float_shape(&format!("{prefix}.in_down.weight"), &[V2_GATE_RANK, 2 * d]),
            float_vector(&format!("{prefix}.in_down.bias"), V2_GATE_RANK),
            float_shape(&format!("{prefix}.in_up.weight"), &[d, V2_GATE_RANK]),
            float_vector(&format!("{prefix}.in_up.bias"), d),
        ]);
    }
    specs.extend([
        float_vector("halt_norm.weight", d),
        float_shape("halt_proj.weight", &[1, 2 * d]),
        float_vector("halt_proj.bias", 1),
        float_vector("enc_norm.weight", d),
        float_shape("enc_proj.weight", &[d, d]),
        float_vector("enc_proj.bias", d),
        float_shape("p1_emb.weight", &[V2_TGT_VOCAB_SIZE + 1, d]),
        float_shape("p2_emb.weight", &[V2_TGT_VOCAB_SIZE + 1, d]),
        float_shape("pf_emb.weight", &[2, d]),
        float_shape("joint_out.weight", &[V2_TGT_VOCAB_SIZE, d]),
        float_vector("joint_out.bias", V2_TGT_VOCAB_SIZE),
    ]);
    assert_eq!(specs.len(), V2_LOGICAL_TENSOR_COUNT);
    specs
}

/// Validates an archive against the G2P v2 schema.
///
/// # Errors
///
/// Returns an error for the wrong component, schema version, tensor set,
/// metadata, or a non-finite parameter.
#[allow(clippy::too_many_lines)]
pub fn validate_archive(archive: &Archive<'_>) -> Result<(), SchemaError> {
    if archive.model_kind() != ModelKind::GraphemeToPhoneme {
        return Err(SchemaError::new("archive does not contain a G2P model"));
    }
    if archive.schema_version() != SCHEMA_VERSION_V2 {
        return Err(SchemaError::new(format!(
            "G2P schema version is {}, expected {SCHEMA_VERSION_V2}",
            archive.schema_version()
        )));
    }
    let specs = v2_tensor_specs();
    let mut expected_archived = specs.len();
    for spec in &specs {
        let tensor = archive
            .tensor(spec.name())
            .ok_or_else(|| SchemaError::new(format!("G2P v2 model is missing {}", spec.name())))?;
        if tensor.layout() != TensorLayout::RowMajor || tensor.dimensions() != spec.dimensions() {
            return Err(SchemaError::new(format!(
                "G2P v2 tensor {} layout or shape does not match schema",
                spec.name()
            )));
        }
        let scale_name = format!("{}.scale", spec.name());
        match tensor.data_type() {
            DataType::Float32 => {
                if !finite_f32_values(tensor.data()) {
                    return Err(SchemaError::new(format!(
                        "G2P v2 tensor {} contains a non-finite value",
                        spec.name()
                    )));
                }
                if archive.tensor(&scale_name).is_some() {
                    return Err(SchemaError::new(format!(
                        "G2P v2 tensor {} must not have an unused scale tensor",
                        spec.name()
                    )));
                }
            }
            DataType::Float16 => {
                if spec.name() == "halt_threshold" {
                    return Err(SchemaError::new(
                        "G2P v2 halt_threshold must be stored as Float32",
                    ));
                }
                if !finite_f16_values(tensor.data()) {
                    return Err(SchemaError::new(format!(
                        "G2P v2 FP16 tensor {} contains a non-finite value",
                        spec.name()
                    )));
                }
                if archive.tensor(&scale_name).is_some() {
                    return Err(SchemaError::new(format!(
                        "G2P v2 tensor {} must not have an unused scale tensor",
                        spec.name()
                    )));
                }
            }
            DataType::Int8 => {
                if spec.dimensions().len() < 2 {
                    return Err(SchemaError::new(format!(
                        "G2P v2 1D tensor {} cannot use Int8 quantization",
                        spec.name()
                    )));
                }
                let scale = archive.tensor(&scale_name).ok_or_else(|| {
                    SchemaError::new(format!(
                        "G2P v2 Int8 tensor {} is missing {scale_name}",
                        spec.name()
                    ))
                })?;
                let expected_scale_dims = [spec.dimensions()[0]];
                if scale.data_type() != DataType::Float32
                    || scale.layout() != TensorLayout::RowMajor
                    || scale.dimensions() != expected_scale_dims
                {
                    return Err(SchemaError::new(format!(
                        "G2P v2 scale tensor {scale_name} metadata does not match schema"
                    )));
                }
                if !non_negative_finite_f32_values(scale.data()) {
                    return Err(SchemaError::new(format!(
                        "G2P v2 scale tensor {scale_name} contains an invalid scale"
                    )));
                }
                expected_archived += 1;
            }
            other => {
                return Err(SchemaError::new(format!(
                    "G2P v2 tensor {} has unsupported data type {other:?}",
                    spec.name()
                )));
            }
        }
    }
    if archive.tensors().len() != expected_archived {
        return Err(SchemaError::new(format!(
            "G2P v2 model has {} tensors, expected {expected_archived}",
            archive.tensors().len()
        )));
    }
    let threshold = read_v2_tensor(archive, "halt_threshold")?;
    let th = threshold[0];
    if !(th > 0.0 && th <= 1.0) {
        return Err(SchemaError::new(format!(
            "G2P v2 halt_threshold {th} must lie in (0.0, 1.0]"
        )));
    }
    Ok(())
}

/// Converts an IEEE 754 binary16 bit pattern to `f32`.
#[must_use]
pub fn decode_f16_bits(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127_u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

/// Decodes one validated G2P v2 tensor (`Float32`, `Float16`, or symmetric per-channel `Int8` + `.scale`)
/// into row-major host `f32` values.
///
/// # Errors
///
/// Returns an error if the tensor or its `.scale` sibling is missing, malformed, or non-finite.
pub fn read_v2_tensor(archive: &Archive<'_>, name: &str) -> Result<Vec<f32>, SchemaError> {
    let tensor = archive
        .tensor(name)
        .ok_or_else(|| SchemaError::new(format!("G2P v2 tensor {name} is missing")))?;
    let bytes = tensor.data();
    match tensor.data_type() {
        DataType::Float32 => {
            if !bytes.len().is_multiple_of(size_of::<f32>()) {
                return Err(SchemaError::new(format!(
                    "G2P v2 Float32 tensor {name} has misaligned byte length"
                )));
            }
            let values: Vec<f32> = bytes
                .as_chunks::<{ size_of::<f32>() }>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            if !values.iter().all(|v| v.is_finite()) {
                return Err(SchemaError::new(format!(
                    "G2P v2 tensor {name} contains a non-finite value"
                )));
            }
            Ok(values)
        }
        DataType::Float16 => {
            if !bytes.len().is_multiple_of(size_of::<u16>()) {
                return Err(SchemaError::new(format!(
                    "G2P v2 Float16 tensor {name} has misaligned byte length"
                )));
            }
            let values: Vec<f32> = bytes
                .as_chunks::<{ size_of::<u16>() }>()
                .0
                .iter()
                .map(|b| decode_f16_bits(u16::from_le_bytes(*b)))
                .collect();
            if !values.iter().all(|v| v.is_finite()) {
                return Err(SchemaError::new(format!(
                    "G2P v2 FP16 tensor {name} contains a non-finite value"
                )));
            }
            Ok(values)
        }
        DataType::Int8 => {
            let dims = tensor.dimensions();
            if dims.is_empty() {
                return Err(SchemaError::new(format!(
                    "G2P v2 Int8 tensor {name} has empty dimensions"
                )));
            }
            let rows = usize::try_from(dims[0]).map_err(|_| {
                SchemaError::new(format!("G2P v2 tensor {name} row count overflow"))
            })?;
            if rows == 0 || !bytes.len().is_multiple_of(rows) {
                return Err(SchemaError::new(format!(
                    "G2P v2 Int8 tensor {name} payload size does not match row count"
                )));
            }
            let cols = bytes.len() / rows;
            let scale_name = format!("{name}.scale");
            let scale_tensor = archive.tensor(&scale_name).ok_or_else(|| {
                SchemaError::new(format!("G2P v2 Int8 tensor {name} is missing {scale_name}"))
            })?;
            let scales: Vec<f32> = scale_tensor
                .data()
                .as_chunks::<{ size_of::<f32>() }>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            if scales.len() != rows
                || !scales
                    .iter()
                    .all(|s| s.is_finite() && *s >= 0.0 && (*s * 128.0).is_finite())
            {
                return Err(SchemaError::new(format!(
                    "G2P v2 scale tensor {scale_name} is invalid"
                )));
            }
            let mut out = Vec::with_capacity(bytes.len());
            for (r, &scale) in scales.iter().enumerate() {
                let row_bytes = &bytes[r * cols..(r + 1) * cols];
                for &q_u8 in row_bytes {
                    out.push(f32::from(q_u8.cast_signed()) * scale);
                }
            }
            Ok(out)
        }
        other => Err(SchemaError::new(format!(
            "G2P v2 tensor {name} has unsupported data type {other:?}"
        ))),
    }
}

/// Reports a G2P-specific schema mismatch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchemaError(String);

impl SchemaError {
    /// Creates one G2P schema error.
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl Display for SchemaError {
    /// Formats the G2P schema error.
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for SchemaError {}

/// Creates one row-major vector specification.
fn float_vector(name: &str, values: usize) -> TensorSpec {
    float_shape(name, &[values])
}

/// Creates one row-major tensor specification.
fn float_shape(name: &str, dimensions: &[usize]) -> TensorSpec {
    TensorSpec {
        name: name.to_owned(),
        dimensions: dimensions
            .iter()
            .map(|dimension| *dimension as u64)
            .collect(),
    }
}

/// Returns whether every encoded value is finite binary32.
fn finite_f32_values(data: &[u8]) -> bool {
    data.as_chunks::<{ size_of::<f32>() }>()
        .0
        .iter()
        .all(|&bytes| f32::from_le_bytes(bytes).is_finite())
}

/// Returns whether every encoded value is a non-negative finite INT8 scale whose dequantized
/// `i8` range (`[-128 * scale, 127 * scale]`) stays strictly finite.
fn non_negative_finite_f32_values(data: &[u8]) -> bool {
    data.as_chunks::<{ size_of::<f32>() }>()
        .0
        .iter()
        .all(|&bytes| {
            let v = f32::from_le_bytes(bytes);
            v.is_finite() && v >= 0.0 && (v * 128.0).is_finite()
        })
}

/// Returns whether every encoded value is finite IEEE binary16.
fn finite_f16_values(data: &[u8]) -> bool {
    data.as_chunks::<{ size_of::<u16>() }>()
        .0
        .iter()
        .all(|&bytes| decode_f16_bits(u16::from_le_bytes(bytes)).is_finite())
}

#[cfg(test)]
mod tests {
    //! Verifies stable G2P v2 dimensions and naming.

    use std::collections::BTreeSet;

    use super::{V2_LOGICAL_TENSOR_COUNT, v2_tensor_specs};

    /// Produces the fixed number of unique G2P v2 logical tensor names.
    #[test]
    fn v2_schema_names_are_unique() {
        let specs = v2_tensor_specs();
        let names = specs
            .iter()
            .map(super::TensorSpec::name)
            .collect::<BTreeSet<_>>();
        assert_eq!(specs.len(), V2_LOGICAL_TENSOR_COUNT);
        assert_eq!(names.len(), V2_LOGICAL_TENSOR_COUNT);
    }
}
