//! Packs staged G2P v2 tensors (`manifest.tsv` + `tensors.bin`) into a canonical `.runevox`
//! schema v2 archive (`ModelKind::GraphemeToPhoneme`, `SCHEMA_VERSION_V2`).

use std::error::Error;
use std::fs;
use std::path::PathBuf;

use runevox_model::g2p::{SCHEMA_VERSION_V2, validate_archive};
use runevox_model::{Archive, DataType, ModelKind, TensorInput, TensorLayout, encode};
use runevox_runtime::GraphemeToPhoneme;

const USAGE: &str = "usage: runevox-pack-g2p-v2 STAGING_DIR OUT.tensors";

fn parse_dtype(tag: &str) -> Result<DataType, Box<dyn Error>> {
    match tag {
        "f32" => Ok(DataType::Float32),
        "f16" => Ok(DataType::Float16),
        "i8" => Ok(DataType::Int8),
        other => Err(format!("unsupported dtype tag {other:?}").into()),
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os();
    let _prog = args.next();
    let staging_dir = PathBuf::from(args.next().ok_or(USAGE)?);
    let out_path = PathBuf::from(args.next().ok_or(USAGE)?);
    if args.next().is_some() {
        return Err(USAGE.into());
    }

    let tsv = fs::read_to_string(staging_dir.join("manifest.tsv"))?;
    let blob = fs::read(staging_dir.join("tensors.bin"))?;
    let mut records: Vec<(String, DataType, Vec<u64>, Vec<u8>)> = Vec::new();

    for line in tsv.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 5 {
            return Err(format!("malformed manifest.tsv row (expected 5 cols): {line}").into());
        }
        let name = cols[0].to_owned();
        let dtype = parse_dtype(cols[1])?;
        let dims: Vec<u64> = cols[2]
            .split(',')
            .map(str::parse::<u64>)
            .collect::<Result<_, _>>()?;
        let offset: usize = cols[3].parse()?;
        let nbytes: usize = cols[4].parse()?;
        if offset
            .checked_add(nbytes)
            .is_none_or(|end| end > blob.len())
        {
            return Err(format!("out-of-bounds tensor {name}").into());
        }
        records.push((name, dtype, dims, blob[offset..offset + nbytes].to_vec()));
    }

    let inputs: Vec<TensorInput<'_>> = records
        .iter()
        .map(|(name, dtype, dims, data)| {
            TensorInput::new(
                name.as_str(),
                *dtype,
                TensorLayout::RowMajor,
                dims.as_slice(),
                data.as_slice(),
            )
        })
        .collect();

    let encoded = encode(ModelKind::GraphemeToPhoneme, SCHEMA_VERSION_V2, &inputs)?;
    let archive = Archive::parse(&encoded)?;
    validate_archive(&archive)?;
    let mut model = GraphemeToPhoneme::from_bytes(&encoded)?;
    let probe = model.phonemize("grapheneos")?;
    if probe.is_empty() {
        return Err("G2P v2 sanity probe returned empty pronunciation".into());
    }
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, &encoded)?;
    #[allow(clippy::cast_precision_loss)]
    let kib = encoded.len() as f64 / 1024.0;
    println!(
        "Packed {} tensors ({} bytes, {kib:.1} KB) -> {} (probe grapheneos -> {probe})",
        records.len(),
        encoded.len(),
        out_path.display(),
    );
    Ok(())
}
