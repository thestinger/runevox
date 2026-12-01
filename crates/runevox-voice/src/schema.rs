//! Binary archive validation, FP16/Int8 decoding, and shared tensor schema constants for `RuneVox` v8.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use runevox_model::{Archive, DataType, ModelKind, TensorLayout};

use crate::kernels::{LinearLayer, PackedLinear, PackedLinearI8};

/// Number of phone vocabulary rows (`0 = pad`, `1..=178` symbols, `179` unused).
pub const VOCAB_SIZE: usize = 180;
/// Number of deterministic phone-level linguistic/prosodic side features.
pub const SIDE_FEAT_DIM: usize = 22;
/// Maximum predicted duration per phone in acoustic frames.
pub const MAX_DURATION: usize = 64;
/// Harmonic-excitation STFT FFT size (`512` samples at `22.05 kHz`).
pub(crate) const N_FFT: usize = 512;
/// Harmonic-excitation real-FFT frequency bins (`N_FFT / 2 + 1`).
pub(crate) const N_BINS: usize = 257;

/// Describes one required row-major tensor in a `.runevox` or `.rvvoice` archive.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorSpec {
    /// Canonical archive tensor name.
    pub name: String,
    /// Required tensor dimensions.
    pub dims: Vec<u64>,
}

/// Reports a schema mismatch or non-finite archived weight.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchemaError(String);

impl SchemaError {
    /// Creates a new schema validation error.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl Display for SchemaError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for SchemaError {}

/// Validates an archive against the given `RuneVox` v8 or `.rvvoice` schema version and tensor list.
///
/// # Errors
///
/// Rejects wrong model kind, wrong schema version, unexpected tensor count,
/// missing tensors, or invalid tensor metadata.
#[allow(clippy::too_many_lines)]
pub fn validate_archive(
    archive: &Archive<'_>,
    expected_version: u32,
    specs: &[TensorSpec],
) -> Result<(), SchemaError> {
    if archive.model_kind() != ModelKind::InferenceWeights
        || archive.schema_version() != expected_version
    {
        return Err(SchemaError::new(format!(
            "unexpected archive header: kind={:?} schema=0x{:08x} (expected 0x{expected_version:08x})",
            archive.model_kind(),
            archive.schema_version()
        )));
    }
    let mut int8_scales = 0usize;
    for spec in specs {
        let tensor = archive
            .tensor(&spec.name)
            .ok_or_else(|| SchemaError::new(format!("missing tensor {}", spec.name)))?;
        let dtype_ok = match tensor.data_type() {
            DataType::Float32 => spec.name != "base.fingerprint" && spec.name != "voice.base_fingerprint",
            DataType::UInt8 => {
                (expected_version == crate::v8::schema::RUNEVOX_V8_SCHEMA_VERSION
                    && spec.name == "base.fingerprint")
                    || (expected_version == crate::v8::schema::RVVOICE_V1_SCHEMA_VERSION
                        && spec.name == "voice.base_fingerprint")
            }
            DataType::Float16 => {
                spec.dims.len() >= 2
                    || (expected_version == crate::v8::schema::RVVOICE_V1_SCHEMA_VERSION
                        && spec.name != "voice.calib"
                        && spec.name != "voice.base_fingerprint")
            }
            DataType::Int8 => {
                expected_version == crate::v8::schema::RUNEVOX_V8_SCHEMA_VERSION
                    && crate::v8::schema::is_runevox_v8_w8_tensor(&spec.name, &spec.dims)
            }
            _ => false,
        };
        if !dtype_ok
            || tensor.layout() != TensorLayout::RowMajor
            || tensor.dimensions() != spec.dims
        {
            return Err(SchemaError::new(format!(
                "invalid metadata for tensor {}: dtype={:?} layout={:?} dims={:?} (expected {:?})",
                spec.name,
                tensor.data_type(),
                tensor.layout(),
                tensor.dimensions(),
                spec.dims
            )));
        }
        if tensor.data_type() == DataType::Float32 {
            let bytes = tensor.data();
            for chunk in bytes.as_chunks::<4>().0 {
                if !f32::from_le_bytes(*chunk).is_finite() {
                    return Err(SchemaError::new(format!(
                        "tensor {} contains non-finite Float32 value",
                        spec.name
                    )));
                }
            }
        }
        if tensor.data_type() == DataType::Int8 {
            let scale_name = format!("{}.scale", spec.name);
            let scale_tensor = archive
                .tensor(&scale_name)
                .ok_or_else(|| SchemaError::new(format!("missing scale tensor {scale_name}")))?;
            if scale_tensor.data_type() != DataType::Float32
                || scale_tensor.layout() != TensorLayout::RowMajor
                || scale_tensor.dimensions() != [spec.dims[0]]
            {
                return Err(SchemaError::new(format!(
                    "invalid metadata for scale tensor {scale_name}: dtype={:?} layout={:?} dims={:?} (expected [{}])",
                    scale_tensor.data_type(),
                    scale_tensor.layout(),
                    scale_tensor.dimensions(),
                    spec.dims[0]
                )));
            }
            for (row_idx, chunk) in scale_tensor.data().as_chunks::<4>().0.iter().enumerate() {
                let s = f32::from_le_bytes(*chunk);
                if !s.is_finite() || s <= 0.0 || !(s * 128.0_f32).is_finite() {
                    return Err(SchemaError::new(format!(
                        "invalid Int8 scale {scale_name}[{row_idx}]={s}"
                    )));
                }
            }
            int8_scales += 1;
        }
    }
    let expected_total = specs.len() + int8_scales;
    if archive.tensors().len() != expected_total {
        return Err(SchemaError::new(format!(
            "expected {expected_total} tensors ({} logical + {int8_scales} Int8 scales), found {}",
            specs.len(),
            archive.tensors().len()
        )));
    }
    Ok(())
}

/// Converts an IEEE 754 binary16 bit pattern to `f32`.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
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

/// Converts a finite `f32` value to IEEE 754 binary16 using round-to-nearest-even.
///
/// # Errors
///
/// Returns an error if `val` is non-finite or overflows the finite binary16 range (`±65504`).
#[allow(clippy::cast_possible_truncation)]
pub fn f32_to_f16(val: f32) -> Result<u16, SchemaError> {
    if !val.is_finite() {
        return Err(SchemaError::new(format!(
            "cannot encode non-finite f32 {val} as f16"
        )));
    }
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed();
    let frac = bits & 0x007F_FFFF;

    if exp == 0 {
        return Ok(sign);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return Err(SchemaError::new(format!(
            "f32 value {val} overflows finite f16 range"
        )));
    }

    if unbiased < -25 {
        return Ok(sign);
    }
    if unbiased == -25 {
        return Ok(if frac == 0 { sign } else { sign | 1 });
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased).cast_unsigned();
        let sig = 0x0080_0000 | frac;
        let total_shift = shift + 13;
        let half = 1_u32 << (total_shift - 1);
        let mask = (1_u32 << total_shift) - 1;
        let rem = sig & mask;
        let mut mant = sig >> total_shift;
        if rem > half || (rem == half && (mant & 1) != 0) {
            mant += 1;
        }
        return Ok(sign | (mant as u16));
    }

    let mut h_exp = (unbiased + 15).cast_unsigned();
    let mut h_frac = frac >> 13;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
        h_frac += 1;
        if h_frac == 0x0400 {
            h_frac = 0;
            h_exp += 1;
            if h_exp >= 0x1F {
                return Err(SchemaError::new(format!(
                    "f32 value {val} rounds to f16 infinity"
                )));
            }
        }
    }
    Ok(sign | ((h_exp as u16) << 10) | (h_frac as u16))
}

/// Decodes one validated FP32, FP16, or Int8 tensor from an archive into FP32 and verifies all values are finite.
///
/// # Errors
///
/// Returns an error if the tensor is missing, malformed, or contains any non-finite value.
pub fn read_f32_tensor(archive: &Archive<'_>, name: &str) -> Result<Vec<f32>, SchemaError> {
    let tensor = archive
        .tensor(name)
        .ok_or_else(|| SchemaError::new(format!("missing tensor {name}")))?;
    let bytes = tensor.data();
    let values: Vec<f32> = match tensor.data_type() {
        DataType::Float32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(SchemaError::new(format!(
                    "tensor {name} byte length {} not divisible by 4",
                    bytes.len()
                )));
            }
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect()
        }
        DataType::Float16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(SchemaError::new(format!(
                    "tensor {name} byte length {} not divisible by 2",
                    bytes.len()
                )));
            }
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16_to_f32(u16::from_le_bytes(b)))
                .collect()
        }
        DataType::Int8 => {
            let dims = tensor.dimensions();
            if dims.len() < 2 {
                return Err(SchemaError::new(format!(
                    "Int8 tensor {name} must have at least 2 dimensions"
                )));
            }
            let rows = usize::try_from(dims[0]).map_err(|_| {
                SchemaError::new(format!("Int8 tensor {name} row count overflows usize"))
            })?;
            let cols = dims[1..]
                .iter()
                .try_fold(1usize, |acc, &d| {
                    usize::try_from(d).ok().and_then(|v| acc.checked_mul(v))
                })
                .ok_or_else(|| {
                    SchemaError::new(format!("Int8 tensor {name} column count overflows usize"))
                })?;
            let (q, scales) = read_i8_matrix_with_scales(archive, name, rows, cols)?;
            let mut out = Vec::with_capacity(q.len());
            for (r, &s) in scales.iter().enumerate() {
                for &v in &q[r * cols..(r + 1) * cols] {
                    out.push(f32::from(v) * s);
                }
            }
            out
        }
        other => {
            return Err(SchemaError::new(format!(
                "unsupported data type {other:?} for tensor {name}"
            )));
        }
    };
    if values.iter().any(|v| !v.is_finite()) {
        return Err(SchemaError::new(format!(
            "non-finite value in tensor {name}"
        )));
    }
    Ok(values)
}

/// Reads an archived per-output-row `Int8` matrix + `Float32` `.scale` vector directly without FP32 roundtrip.
///
/// # Errors
///
/// Returns an error if the tensor or scale is missing, malformed, or has invalid scale values.
pub fn read_i8_matrix_with_scales(
    archive: &Archive<'_>,
    name: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<(Vec<i8>, Vec<f32>), SchemaError> {
    let tensor = archive
        .tensor(name)
        .ok_or_else(|| SchemaError::new(format!("missing tensor {name}")))?;
    if tensor.data_type() != DataType::Int8 {
        return Err(SchemaError::new(format!(
            "expected Int8 tensor {name}, found {:?}",
            tensor.data_type()
        )));
    }
    let bytes = tensor.data();
    if out_dim.checked_mul(in_dim) != Some(bytes.len()) {
        return Err(SchemaError::new(format!(
            "Int8 tensor {name} byte length {} != {out_dim} * {in_dim}",
            bytes.len()
        )));
    }
    let scale_name = format!("{name}.scale");
    let scales = read_f32_tensor(archive, &scale_name)?;
    if scales.len() != out_dim {
        return Err(SchemaError::new(format!(
            "scale tensor {scale_name} length {} != rows {out_dim}",
            scales.len()
        )));
    }
    for (r, &s) in scales.iter().enumerate() {
        if !s.is_finite() || s < 0.0 || !(s * 128.0).is_finite() {
            return Err(SchemaError::new(format!(
                "invalid Int8 scale {s} at row {r} of {scale_name}"
            )));
        }
    }
    let q: Vec<i8> = bytes.iter().map(|&b| b.cast_signed()).collect();
    Ok((q, scales))
}

/// Loads a linear weight matrix as `LinearLayer::I8` when archived as `DataType::Int8`, or
/// `LinearLayer::Fp32` when archived as `Float32` / `Float16`.
///
/// # Errors
///
/// Returns a schema error if the tensor or scale is invalid.
pub fn load_linear_layer(
    archive: &Archive<'_>,
    name: &str,
    bias: Option<&[f32]>,
    out_dim: usize,
    in_dim: usize,
) -> Result<LinearLayer, SchemaError> {
    let tensor = archive
        .tensor(name)
        .ok_or_else(|| SchemaError::new(format!("missing tensor {name}")))?;
    if tensor.data_type() == DataType::Int8 {
        let (q, scales) = read_i8_matrix_with_scales(archive, name, out_dim, in_dim)?;
        Ok(LinearLayer::I8(PackedLinearI8::pack_i8(
            &q, &scales, bias, out_dim, in_dim,
        )))
    } else {
        let w = read_f32_tensor(archive, name)?;
        Ok(LinearLayer::Fp32(PackedLinear::pack(&w, bias, out_dim, in_dim)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_matches_ieee754_edge_cases() {
        let cases: &[(u16, f32)] = &[
            (0x0000, 0.0),
            (0x8000, -0.0),
            (0x3C00, 1.0),
            (0xBC00, -1.0),
            (0x3800, 0.5),
            (0x7BFF, 65504.0),
            (0xFBFF, -65504.0),
            (0x0400, 6.103_515_6e-5),
            (0x0001, 5.960_464_5e-8),
            (0x03FF, 6.097_555e-5),
        ];
        for &(bits, expected) in cases {
            let decoded = f16_to_f32(bits);
            assert_eq!(decoded.to_bits(), expected.to_bits(), "decode 0x{bits:04x}");
            let encoded = f32_to_f16(expected).expect("finite f16");
            assert_eq!(encoded, bits, "encode {expected}");
        }
        assert!(f32_to_f16(f32::INFINITY).is_err());
        assert!(f32_to_f16(f32::NAN).is_err());
        assert!(f32_to_f16(65520.0).is_err());
    }

    #[test]
    fn v8_int8_validation_enforces_w8_policy_and_positive_scales() {
        use runevox_model::{TensorInput, encode};

        use crate::v8::schema::RUNEVOX_V8_SCHEMA_VERSION;

        let w_bytes: Vec<u8> = (0..64).map(|i| ((i % 15) as i8 - 7).cast_unsigned()).collect();
        let scales = [0.25_f32; 8];
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let inputs = [
            TensorInput::new(
                "planner.conv.0.pw1",
                DataType::Int8,
                TensorLayout::RowMajor,
                &[8, 8],
                &w_bytes,
            ),
            TensorInput::new(
                "planner.conv.0.pw1.scale",
                DataType::Float32,
                TensorLayout::RowMajor,
                &[8],
                &scale_bytes,
            ),
        ];
        let encoded =
            encode(ModelKind::InferenceWeights, RUNEVOX_V8_SCHEMA_VERSION, &inputs).unwrap();
        let arch = Archive::parse(&encoded).unwrap();
        let test_specs = [TensorSpec {
            name: "planner.conv.0.pw1".to_owned(),
            dims: vec![8, 8],
        }];
        validate_archive(&arch, RUNEVOX_V8_SCHEMA_VERSION, &test_specs).unwrap();
        let (q, sc) = read_i8_matrix_with_scales(&arch, "planner.conv.0.pw1", 8, 8).unwrap();
        assert_eq!(q.len(), 64);
        assert_eq!(sc, scales);

        // Reject Int8 on non-W8 tensor (e.g. planner.emb).
        let bad_inputs = [
            TensorInput::new(
                "planner.emb",
                DataType::Int8,
                TensorLayout::RowMajor,
                &[8, 8],
                &w_bytes,
            ),
            TensorInput::new(
                "planner.emb.scale",
                DataType::Float32,
                TensorLayout::RowMajor,
                &[8],
                &scale_bytes,
            ),
        ];
        let bad_enc =
            encode(ModelKind::InferenceWeights, RUNEVOX_V8_SCHEMA_VERSION, &bad_inputs).unwrap();
        let bad_arch = Archive::parse(&bad_enc).unwrap();
        assert!(
            validate_archive(
                &bad_arch,
                RUNEVOX_V8_SCHEMA_VERSION,
                &[TensorSpec {
                    name: "planner.emb".to_owned(),
                    dims: vec![8, 8],
                }]
            )
            .is_err()
        );

        // Reject invalid Int8 scale values (zero / negative / overflow).
        let bad_scales: Vec<u8> = [0.0_f32; 8].iter().flat_map(|s| s.to_le_bytes()).collect();
        let bad_scale_inputs = [
            TensorInput::new(
                "planner.conv.0.pw1",
                DataType::Int8,
                TensorLayout::RowMajor,
                &[8, 8],
                &w_bytes,
            ),
            TensorInput::new(
                "planner.conv.0.pw1.scale",
                DataType::Float32,
                TensorLayout::RowMajor,
                &[8],
                &bad_scales,
            ),
        ];
        let bad_sc_enc = encode(
            ModelKind::InferenceWeights,
            RUNEVOX_V8_SCHEMA_VERSION,
            &bad_scale_inputs,
        )
        .unwrap();
        let bad_sc_arch = Archive::parse(&bad_sc_enc).unwrap();
        assert!(validate_archive(&bad_sc_arch, RUNEVOX_V8_SCHEMA_VERSION, &test_specs).is_err());
    }
}
