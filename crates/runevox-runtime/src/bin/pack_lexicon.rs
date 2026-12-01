//! Packs a legacy `GOSLEX1\0` pronunciation lexicon into lossless front-coded `GOSLEX2\0`,
//! exhaustively verifies 100% bit-exact round-trip parity across every entry, and benchmarks lookup.
//!
//! Usage:
//! `runevox-pack-lexicon INPUT_GOSLEX1 OUTPUT_GOSLEX2 [BLOCK_SIZE=32]`

use std::env;
use std::error::Error;
use std::fs;
use std::str;
use std::time::Instant;

use runevox_model::text_frontend::{
    DEFAULT_LEXICON_BLOCK_SIZE, LexiconEntryInput, LexiconValue, LexiconValueInput, PackedLexicon,
    encode_lexicon_v2,
};

enum LegacyValue {
    String(String),
    Map(Vec<(String, Option<String>)>),
}

fn read_u16(data: &[u8], pos: usize) -> Result<u16, Box<dyn Error>> {
    let slice = data.get(pos..pos + 2).ok_or("truncated u16 in GOSLEX1")?;
    Ok(u16::from_le_bytes(slice.try_into()?))
}

fn read_u32(data: &[u8], pos: usize) -> Result<u32, Box<dyn Error>> {
    let slice = data.get(pos..pos + 4).ok_or("truncated u32 in GOSLEX1")?;
    Ok(u32::from_le_bytes(slice.try_into()?))
}

fn read_text(data: &[u8], pos: usize) -> Result<(String, usize), Box<dyn Error>> {
    let len = usize::from(read_u16(data, pos)?);
    let start = pos
        .checked_add(2)
        .ok_or("text header offset overflow in GOSLEX1")?;
    let end = start
        .checked_add(len)
        .ok_or("text payload offset overflow in GOSLEX1")?;
    let slice = data.get(start..end).ok_or("truncated text in GOSLEX1")?;
    Ok((str::from_utf8(slice)?.to_owned(), end))
}

fn parse_goslex1(data: &[u8]) -> Result<Vec<(String, LegacyValue)>, Box<dyn Error>> {
    const MAXIMUM_LEGACY_ENTRIES: usize = 1_000_000;
    const MIN_LEGACY_ENTRY_BYTES: usize = 6;
    if data.len() < 16 || &data[..8] != b"GOSLEX1\0" {
        return Err("input is not a valid GOSLEX1\\0 file".into());
    }
    let count = usize::try_from(read_u32(data, 8)?)?;
    if count == 0 || count > MAXIMUM_LEGACY_ENTRIES {
        return Err("GOSLEX1 entry count out of range".into());
    }
    let index_bytes = count
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .ok_or("GOSLEX1 index size overflow")?;
    let entries_start = 12_usize
        .checked_add(index_bytes)
        .ok_or("GOSLEX1 header size overflow")?;
    if entries_start > data.len() {
        return Err("GOSLEX1 offset table exceeds file length".into());
    }
    let payload_len = data.len() - entries_start;
    let first_off = usize::try_from(read_u32(data, 12)?)?;
    if first_off != 0 {
        return Err("GOSLEX1 first entry offset must be zero".into());
    }
    let last_off = usize::try_from(read_u32(data, 12 + count * 4)?)?;
    if last_off != payload_len {
        return Err("GOSLEX1 final offset does not match payload length".into());
    }
    let mut prev_off = 0_usize;
    for i in 1..=count {
        let off = usize::try_from(read_u32(data, 12 + i * 4)?)?;
        // Every valid GOSLEX1 entry encodes at least 2B key len + 1B key + 1B kind + 2B val/opt len.
        if off < prev_off + MIN_LEGACY_ENTRY_BYTES || off > payload_len {
            return Err("GOSLEX1 entry offsets are out of order, too short, or out of bounds".into());
        }
        prev_off = off;
    }

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let rel_start = usize::try_from(read_u32(data, 12 + i * 4)?)?;
        let rel_end = usize::try_from(read_u32(data, 12 + (i + 1) * 4)?)?;
        let entry = &data[entries_start + rel_start..entries_start + rel_end];
        let (key, mut pos) = read_text(entry, 0)?;
        let kind = *entry.get(pos).ok_or("missing value kind")?;
        pos += 1;
        let value = match kind {
            0 => {
                let (s, end_pos) = read_text(entry, pos)?;
                pos = end_pos;
                LegacyValue::String(s)
            }
            1 => {
                let opt_count = usize::from(read_u16(entry, pos)?);
                pos += 2;
                let max_opts = (entry.len() - pos) / 3;
                if opt_count > max_opts {
                    return Err("GOSLEX1 option count exceeds entry size".into());
                }
                let mut opts = Vec::with_capacity(opt_count);
                for _ in 0..opt_count {
                    let (ok, p2) = read_text(entry, pos)?;
                    pos = p2;
                    let ot = *entry.get(pos).ok_or("missing option kind")?;
                    pos += 1;
                    match ot {
                        0 => opts.push((ok, None)),
                        1 => {
                            let (ov, p3) = read_text(entry, pos)?;
                            pos = p3;
                            opts.push((ok, Some(ov)));
                        }
                        _ => return Err("invalid option kind in GOSLEX1".into()),
                    }
                }
                LegacyValue::Map(opts)
            }
            _ => return Err("invalid value kind in GOSLEX1".into()),
        };
        if pos != entry.len() {
            return Err("GOSLEX1 entry has trailing bytes".into());
        }
        out.push((key, value));
    }
    Ok(out)
}

#[allow(clippy::cast_precision_loss)]
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 || args.len() > 3 {
        return Err("usage: runevox-pack-lexicon INPUT_GOSLEX1 OUTPUT_GOSLEX2 [BLOCK_SIZE=32]".into());
    }
    let block_size: u16 = args
        .get(2)
        .map_or(Ok(DEFAULT_LEXICON_BLOCK_SIZE), |s| s.parse())?;

    let raw = fs::read(&args[0])?;
    let legacy = parse_goslex1(&raw)?;
    let inputs: Vec<LexiconEntryInput<'_>> = legacy
        .iter()
        .map(|(k, v)| LexiconEntryInput {
            key: k.as_str(),
            value: match v {
                LegacyValue::String(s) => LexiconValueInput::String(s.as_str()),
                LegacyValue::Map(opts) => LexiconValueInput::Map(
                    opts.iter()
                        .map(|(ok, ov)| (ok.as_str(), ov.as_deref()))
                        .collect(),
                ),
            },
        })
        .collect();

    let encoded = encode_lexicon_v2(&inputs, block_size)?;
    let t_load = Instant::now();
    let lex = PackedLexicon::new(encoded.clone())?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    // Exhaustive 100% lossless verification across every single entry!
    let t_verify = Instant::now();
    for (k, v) in &legacy {
        let got = lex
            .get(k)
            .ok_or_else(|| format!("missing key after GOSLEX2 pack: {k:?}"))?;
        match (v, got) {
            (LegacyValue::String(exp), LexiconValue::String(act)) => {
                if act.as_str() != exp.as_str() {
                    return Err(format!("string mismatch for {k:?}: {act:?} != {exp:?}").into());
                }
            }
            (LegacyValue::Map(exp_opts), LexiconValue::Map(act_opts)) => {
                if act_opts.len() != exp_opts.len() {
                    return Err(format!("map len mismatch for {k:?}").into());
                }
                for ((ek, ev), ao) in exp_opts.iter().zip(act_opts.iter()) {
                    if ao.key != ek.as_str() || ao.pronunciation.as_deref() != ev.as_deref() {
                        return Err(format!("map option mismatch for {k:?}/{ek:?}").into());
                    }
                }
            }
            _ => return Err(format!("value kind mismatch for {k:?}").into()),
        }
    }
    let verify_ns_per_lookup = t_verify.elapsed().as_nanos() as f64 / (legacy.len() as f64);

    if let Some(parent) = std::path::Path::new(&args[1]).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args[1], &encoded)?;
    let savings_pct = 100.0 * (1.0 - (encoded.len() as f64) / (raw.len() as f64));
    println!(
        "Packed {} entries (block_size={}): {} B -> {} B (-{savings_pct:.1}%), load+validate={load_ms:.2} ms, exact_lookup={verify_ns_per_lookup:.0} ns/key -> {}",
        legacy.len(),
        block_size,
        raw.len(),
        encoded.len(),
        args[1]
    );
    Ok(())
}
