//! Packs staged `RuneVox` v8 FP32 blobs into canonical `.runevox` (`0x5256_0801`) base archives
//! and `.rvvoice` (`0x5256_5601`) zero-MAC Tier 1b plug-in voice packs.
//!
//! Usage:
//! - `runevox-pack-v8 --base <--w8|--fp16|--fp32> STAGING_DIR OUT.runevox`
//! - `runevox-pack-v8 --voice [--fp16|--fp32] STAGING_DIR OUT.rvvoice`

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::path::Path;

use runevox_model::{Archive, DataType, ModelKind, TensorInput, TensorLayout, encode};
use runevox_voice::schema::{TensorSpec, f32_to_f16, validate_archive};
use runevox_voice::v8::schema::{
    RUNEVOX_V8_SCHEMA_VERSION, RVVOICE_V1_SCHEMA_VERSION, is_runevox_v8_w8_tensor,
    runevox_v8_base_specs, rvvoice_v1_specs,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Base,
    Voice,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Precision {
    Fp32,
    Fp16,
    W8,
}

#[allow(clippy::cast_possible_truncation)]
fn quantize_row_int8(
    src: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>), Box<dyn Error>> {
    if rows.checked_mul(cols).and_then(|n| n.checked_mul(4)) != Some(src.len()) {
        return Err("W8 quantization byte length mismatch".into());
    }
    let floats: Vec<f32> = src
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    let mut q_bytes = Vec::with_capacity(rows * cols);
    let mut scale_bytes = Vec::with_capacity(rows * 4);
    for r in 0..rows {
        let row = &floats[r * cols..(r + 1) * cols];
        let mut max_abs = 0.0_f32;
        for &v in row {
            if !v.is_finite() {
                return Err(format!("non-finite weight at row {r}").into());
            }
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = (max_abs / 127.0_f32).max(1e-8_f32);
        if !(scale * 128.0_f32).is_finite() {
            return Err(format!("W8 scale overflow at row {r}: {scale}").into());
        }
        scale_bytes.extend_from_slice(&scale.to_le_bytes());
        let inv = 1.0_f32 / scale;
        for &v in row {
            let q = (v * inv).round().clamp(-127.0_f32, 127.0_f32) as i8;
            q_bytes.push(q.cast_unsigned());
        }
    }
    Ok((q_bytes, scale_bytes))
}

fn parse_sha256_hex(meta_json: &str, key: &str) -> Result<[u8; 32], Box<dyn Error>> {
    let pat = format!("\"{key}\"");
    let pos = meta_json
        .find(&pat)
        .ok_or_else(|| format!("metadata.json missing required key {key}"))?;
    let rest = meta_json[pos + pat.len()..].trim_start();
    let rest = rest
        .strip_prefix(':')
        .ok_or_else(|| format!("malformed metadata.json after {key}"))?
        .trim_start();
    let rest = rest
        .strip_prefix('"')
        .ok_or_else(|| format!("expected hex string for {key}"))?;
    let end = rest
        .find('"')
        .ok_or_else(|| format!("unterminated hex string for {key}"))?;
    let hex = &rest[..end];
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("{key} must be 64 ASCII hex chars, got {hex:?}").into());
    }
    let mut out = [0_u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)?;
    }
    if out.iter().all(|&b| b == 0) {
        return Err(format!("{key} must not be all-zero").into());
    }
    Ok(out)
}

#[allow(clippy::too_many_lines)]
fn pack_archive(
    mode: Mode,
    precision: Precision,
    staging_dir: &Path,
    out_path: &Path,
) -> Result<(), Box<dyn Error>> {
    let (schema_version, specs, fp_name, meta_key): (u32, Vec<TensorSpec>, &str, &str) = match mode {
        Mode::Base => (
            RUNEVOX_V8_SCHEMA_VERSION,
            runevox_v8_base_specs(),
            "base.fingerprint",
            "checkpoint_sha256",
        ),
        Mode::Voice => (
            RVVOICE_V1_SCHEMA_VERSION,
            rvvoice_v1_specs(),
            "voice.base_fingerprint",
            "base_sha256",
        ),
    };
    let spec_map: BTreeMap<&str, &TensorSpec> =
        specs.iter().map(|s| (s.name.as_str(), s)).collect();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    let meta_raw = fs::read_to_string(staging_dir.join("manifest.json"))?;
    let fp_bytes = parse_sha256_hex(&meta_raw, meta_key)?;

    let tsv = fs::read_to_string(staging_dir.join("manifest.tsv"))?;
    let blob = fs::read(staging_dir.join("tensors.bin"))?;
    let mut parsed: Vec<(String, Vec<u64>, DataType, Vec<u8>)> = Vec::new();
    seen.insert(fp_name.to_owned());
    parsed.push((fp_name.to_owned(), vec![32], DataType::UInt8, fp_bytes.to_vec()));

    for line in tsv.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 4 {
            return Err(format!("malformed manifest.tsv row: {line}").into());
        }
        let name = cols[0].to_owned();
        if !seen.insert(name.clone()) {
            return Err(format!("duplicate manifest tensor {name}").into());
        }
        let spec = spec_map
            .get(name.as_str())
            .ok_or_else(|| format!("unexpected manifest tensor {name}"))?;
        let dims: Vec<u64> = cols[1]
            .split(',')
            .map(str::parse::<u64>)
            .collect::<Result<_, _>>()?;
        if dims != spec.dims {
            return Err(format!(
                "tensor {name} dims {dims:?} != expected {:?}",
                spec.dims
            )
            .into());
        }
        let expected_elems = dims
            .iter()
            .try_fold(1usize, |acc, &d| {
                usize::try_from(d).ok().and_then(|v| acc.checked_mul(v))
            })
            .ok_or_else(|| format!("tensor {name} element count overflow"))?;
        let expected_nbytes = expected_elems
            .checked_mul(4)
            .ok_or_else(|| format!("tensor {name} byte size overflow"))?;

        let offset: usize = cols[2].parse()?;
        let nbytes: usize = cols[3].parse()?;
        if nbytes != expected_nbytes
            || offset.checked_add(nbytes).is_none_or(|end| end > blob.len())
        {
            return Err(format!("invalid bounds for tensor {name}").into());
        }
        let src = &blob[offset..offset + nbytes];

        let use_i8 =
            mode == Mode::Base && precision == Precision::W8 && is_runevox_v8_w8_tensor(&name, &dims);
        let use_f16 = match mode {
            Mode::Base => matches!(precision, Precision::Fp16 | Precision::W8) && dims.len() >= 2,
            Mode::Voice => precision == Precision::Fp16 && name != "voice.calib",
        };

        if use_i8 {
            let rows = usize::try_from(dims[0])?;
            let cols_n = expected_elems / rows;
            let (q_bytes, scale_bytes) = quantize_row_int8(src, rows, cols_n)?;
            parsed.push((name.clone(), dims.clone(), DataType::Int8, q_bytes));
            parsed.push((format!("{name}.scale"), vec![dims[0]], DataType::Float32, scale_bytes));
        } else if use_f16 {
            let mut f16_bytes = Vec::with_capacity(nbytes / 2);
            for chunk in src.as_chunks::<4>().0 {
                let val = f32::from_le_bytes(*chunk);
                let h = f32_to_f16(val)?;
                f16_bytes.extend_from_slice(&h.to_le_bytes());
            }
            parsed.push((name, dims, DataType::Float16, f16_bytes));
        } else {
            for chunk in src.as_chunks::<4>().0 {
                if !f32::from_le_bytes(*chunk).is_finite() {
                    return Err(format!("non-finite Float32 weight in tensor {name}").into());
                }
            }
            parsed.push((name, dims, DataType::Float32, src.to_vec()));
        }
    }

    if seen.len() != specs.len() {
        return Err(format!(
            "manifest contained {} tensors, expected {}",
            seen.len(),
            specs.len()
        )
        .into());
    }

    let inputs: Vec<TensorInput<'_>> = parsed
        .iter()
        .map(|(name, dims, dtype, data)| {
            TensorInput::new(
                name.as_str(),
                *dtype,
                TensorLayout::RowMajor,
                dims.as_slice(),
                data.as_slice(),
            )
        })
        .collect();

    let encoded = encode(ModelKind::InferenceWeights, schema_version, &inputs)?;
    let arch = Archive::parse(&encoded)?;
    validate_archive(&arch, schema_version, &specs)?;
    if mode == Mode::Voice {
        // Also validate voice.calib semantics via VoicePackV8::from_bytes.
        let _ = runevox_voice::v8::schema::VoicePackV8::from_bytes(&encoded)?;
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, &encoded)?;

    #[allow(clippy::cast_precision_loss)]
    let kb = (encoded.len() as f64) / 1024.0;
    let i8_cnt = parsed.iter().filter(|(_, _, dt, _)| *dt == DataType::Int8).count();
    let f16_cnt = parsed.iter().filter(|(_, _, dt, _)| *dt == DataType::Float16).count();
    if mode == Mode::Base {
        println!(
            "Packed base {} tensors ({i8_cnt} INT8, {f16_cnt} FP16, {:.3} MB) -> {}",
            inputs.len(),
            kb / 1024.0,
            out_path.display()
        );
    } else {
        println!(
            "Packed voice {} tensors ({f16_cnt} FP16, {kb:.2} KB) -> {}",
            inputs.len(),
            out_path.display()
        );
    }
    Ok(())
}

const USAGE: &str = "usage:\n  runevox-pack-v8 --base <--w8|--fp16|--fp32> STAGING_DIR OUT.runevox\n  runevox-pack-v8 --voice [--fp16|--fp32] STAGING_DIR OUT.rvvoice";

fn main() -> Result<(), Box<dyn Error>> {
    let mut mode: Option<Mode> = None;
    let mut prec: Option<Precision> = None;
    let mut positional: Vec<String> = Vec::new();

    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--base" => {
                if mode.replace(Mode::Base).is_some() {
                    return Err(format!("conflicting mode flags\n{USAGE}").into());
                }
            }
            "--voice" => {
                if mode.replace(Mode::Voice).is_some() {
                    return Err(format!("conflicting mode flags\n{USAGE}").into());
                }
            }
            "--w8" => {
                if prec.replace(Precision::W8).is_some() {
                    return Err(format!("conflicting precision flags\n{USAGE}").into());
                }
            }
            "--fp16" => {
                if prec.replace(Precision::Fp16).is_some() {
                    return Err(format!("conflicting precision flags\n{USAGE}").into());
                }
            }
            "--fp32" => {
                if prec.replace(Precision::Fp32).is_some() {
                    return Err(format!("conflicting precision flags\n{USAGE}").into());
                }
            }
            _ if arg.starts_with('-') => {
                return Err(format!("unknown flag {arg}\n{USAGE}").into());
            }
            _ => positional.push(arg),
        }
    }

    let Some(mode) = mode else {
        return Err(USAGE.into());
    };
    let prec = match (mode, prec) {
        (Mode::Base, None) => return Err(format!("--base requires <--w8|--fp16|--fp32>\n{USAGE}").into()),
        (Mode::Voice, Some(Precision::W8)) => {
            return Err(format!("--voice does not support --w8 (use --fp16 or --fp32)\n{USAGE}").into())
        }
        (Mode::Base | Mode::Voice, Some(p)) => p,
        (Mode::Voice, None) => Precision::Fp16,
    };
    if positional.len() != 2 {
        return Err(USAGE.into());
    }
    pack_archive(mode, prec, Path::new(&positional[0]), Path::new(&positional[1]))
}
