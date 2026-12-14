//! Packs a Misaki-style JSON pronunciation dictionary (e.g. `us_gold.json`) or legacy `GOSLEX1\0`
//! binary into lossless front-coded `GOSLEX2\0`, exhaustively verifies 100% bit-exact round-trip
//! parity across every entry, and benchmarks lookup.
//!
//! Usage:
//! `runevox-pack-lexicon INPUT_{JSON|GOSLEX1} OUTPUT_GOSLEX2 [BLOCK_SIZE=32]`

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::env;
use std::error::Error;
use std::fs;
use std::str;
use std::time::Instant;

use runevox_model::text_frontend::{
    DEFAULT_LEXICON_BLOCK_SIZE, LexiconEntryInput, LexiconValue, LexiconValueInput, PackedLexicon,
    encode_lexicon_v2,
};

const MAXIMUM_ENTRIES: usize = 1_000_000;
const MAXIMUM_MAP_OPTIONS: usize = 127;

type PosOptions = Vec<(String, Option<String>)>;
type SourceEntries = Vec<(String, SourceValue)>;

#[derive(Debug, Eq, PartialEq)]
enum SourceValue {
    String(String),
    Map(PosOptions),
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

fn parse_goslex1(data: &[u8]) -> Result<SourceEntries, Box<dyn Error>> {
    const MIN_LEGACY_ENTRY_BYTES: usize = 6;
    if data.len() < 16 || &data[..8] != b"GOSLEX1\0" {
        return Err("input is not a valid GOSLEX1\\0 file".into());
    }
    let count = usize::try_from(read_u32(data, 8)?)?;
    if count == 0 || count > MAXIMUM_ENTRIES {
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
            return Err(
                "GOSLEX1 entry offsets are out of order, too short, or out of bounds".into(),
            );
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
                SourceValue::String(s)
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
                SourceValue::Map(opts)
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

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    const fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.src.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), Box<dyn Error>> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(other) => Err(format!(
                "JSON syntax error at byte {}: expected {:?}, found {:?}",
                self.pos, expected as char, other as char
            )
            .into()),
            None => Err(format!(
                "unexpected EOF in JSON at byte {}: expected {:?}",
                self.pos, expected as char
            )
            .into()),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, Box<dyn Error>> {
        let slice = self
            .src
            .get(self.pos..self.pos + 4)
            .ok_or("truncated \\uXXXX escape in JSON")?;
        let mut val = 0_u16;
        for &b in slice {
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a') + 10,
                b'A'..=b'F' => u16::from(b - b'A') + 10,
                _ => {
                    return Err(format!(
                        "invalid hex digit in JSON \\uXXXX escape at byte {}",
                        self.pos
                    )
                    .into());
                }
            };
            val = (val << 4) | digit;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, Box<dyn Error>> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while let Some(&b) = self.src.get(self.pos) {
            match b {
                b'"' => {
                    out.push_str(str::from_utf8(&self.src[chunk_start..self.pos])?);
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    out.push_str(str::from_utf8(&self.src[chunk_start..self.pos])?);
                    self.pos += 1;
                    let esc = *self
                        .src
                        .get(self.pos)
                        .ok_or("truncated escape sequence in JSON string")?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let unit = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&unit) {
                                if self.src.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(format!(
                                        "unpaired high surrogate \\u{unit:04X} at byte {}",
                                        self.pos
                                    )
                                    .into());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(format!(
                                        "invalid low surrogate \\u{low:04X} at byte {}",
                                        self.pos
                                    )
                                    .into());
                                }
                                let code = 0x10000_u32
                                    + ((u32::from(unit) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                let ch = char::from_u32(code).ok_or("invalid Unicode scalar")?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&unit) {
                                return Err(format!(
                                    "unpaired low surrogate \\u{unit:04X} at byte {}",
                                    self.pos
                                )
                                .into());
                            } else {
                                let ch = char::from_u32(u32::from(unit))
                                    .ok_or("invalid Unicode scalar")?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(format!(
                                "invalid JSON escape \\{} at byte {}",
                                other as char, self.pos
                            )
                            .into());
                        }
                    }
                    chunk_start = self.pos;
                }
                0x00..=0x1F => {
                    return Err(format!(
                        "unescaped control character 0x{b:02X} in JSON string at byte {}",
                        self.pos
                    )
                    .into());
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_null(&mut self) -> Result<(), Box<dyn Error>> {
        if self.src.get(self.pos..self.pos + 4) == Some(b"null") {
            self.pos += 4;
            Ok(())
        } else {
            Err(format!("expected JSON null at byte {}", self.pos).into())
        }
    }

    fn parse_pos_map(&mut self) -> Result<PosOptions, Box<dyn Error>> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut opts = Vec::new();
        let mut seen = HashSet::new();
        if self.peek() == Some(b'}') {
            return Err(format!("empty POS map at byte {}", self.pos).into());
        }
        loop {
            if opts.len() >= MAXIMUM_MAP_OPTIONS {
                return Err("JSON POS map exceeds maximum option count".into());
            }
            let opt_key = self.parse_string()?;
            if !seen.insert(opt_key.clone()) {
                return Err(format!("duplicate POS option key {opt_key:?} in JSON").into());
            }
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            let opt_val = match self.peek() {
                Some(b'"') => Some(self.parse_string()?),
                Some(b'n') => {
                    self.parse_null()?;
                    None
                }
                _ => {
                    return Err(format!(
                        "expected string or null for POS option {opt_key:?} at byte {}",
                        self.pos
                    )
                    .into());
                }
            };
            opts.push((opt_key, opt_val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(opts);
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in JSON POS map at byte {}",
                        self.pos
                    )
                    .into());
                }
            }
        }
    }

    fn parse_lexicon(&mut self) -> Result<SourceEntries, Box<dyn Error>> {
        self.skip_ws();
        self.expect_byte(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            return Err("JSON lexicon object is empty".into());
        }
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        loop {
            if out.len() >= MAXIMUM_ENTRIES {
                return Err("JSON lexicon entry count exceeds maximum".into());
            }
            let key = self.parse_string()?;
            if !seen.insert(key.clone()) {
                return Err(format!("duplicate lexicon key {key:?} in JSON").into());
            }
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            let value = match self.peek() {
                Some(b'"') => SourceValue::String(self.parse_string()?),
                Some(b'{') => SourceValue::Map(self.parse_pos_map()?),
                _ => {
                    return Err(format!(
                        "expected string or object for lexicon key {key:?} at byte {}",
                        self.pos
                    )
                    .into());
                }
            };
            out.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in JSON lexicon at byte {}",
                        self.pos
                    )
                    .into());
                }
            }
        }
        self.skip_ws();
        if self.pos != self.src.len() {
            return Err(format!("trailing tokens in JSON lexicon at byte {}", self.pos).into());
        }
        out.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        Ok(out)
    }
}

fn parse_json_lexicon(data: &[u8]) -> Result<SourceEntries, Box<dyn Error>> {
    let text = str::from_utf8(data)?;
    JsonParser::new(text).parse_lexicon()
}

fn parse_source_lexicon(data: &[u8]) -> Result<(SourceEntries, &'static str), Box<dyn Error>> {
    if data.starts_with(b"GOSLEX1\0") {
        Ok((parse_goslex1(data)?, "GOSLEX1"))
    } else {
        Ok((parse_json_lexicon(data)?, "JSON"))
    }
}

fn encode_and_verify(
    entries: &[(String, SourceValue)],
    block_size: u16,
) -> Result<(Vec<u8>, f64, f64), Box<dyn Error>> {
    let inputs: Vec<LexiconEntryInput<'_>> = entries
        .iter()
        .map(|(k, v)| LexiconEntryInput {
            key: k.as_str(),
            value: match v {
                SourceValue::String(s) => LexiconValueInput::String(s.as_str()),
                SourceValue::Map(opts) => LexiconValueInput::Map(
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
    for (k, v) in entries {
        let got = lex
            .get(k)
            .ok_or_else(|| format!("missing key after GOSLEX2 pack: {k:?}"))?;
        match (v, got) {
            (SourceValue::String(exp), LexiconValue::String(act)) => {
                if act.as_str() != exp.as_str() {
                    return Err(format!("string mismatch for {k:?}: {act:?} != {exp:?}").into());
                }
            }
            (SourceValue::Map(exp_opts), LexiconValue::Map(act_opts)) => {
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
    #[allow(clippy::cast_precision_loss)]
    let verify_ns_per_lookup = t_verify.elapsed().as_nanos() as f64 / (entries.len() as f64);
    Ok((encoded, load_ms, verify_ns_per_lookup))
}

#[allow(clippy::cast_precision_loss)]
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 || args.len() > 3 {
        return Err(
            "usage: runevox-pack-lexicon INPUT_{JSON|GOSLEX1} OUTPUT_GOSLEX2 [BLOCK_SIZE=32]"
                .into(),
        );
    }
    let block_size: u16 = args
        .get(2)
        .map_or(Ok(DEFAULT_LEXICON_BLOCK_SIZE), |s| s.parse())?;

    let raw = fs::read(&args[0])?;
    let (entries, src_kind) = parse_source_lexicon(&raw)?;
    let (encoded, load_ms, verify_ns_per_lookup) = encode_and_verify(&entries, block_size)?;

    if let Some(parent) = std::path::Path::new(&args[1]).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&args[1], &encoded)?;
    let delta_pct = 100.0 * ((encoded.len() as f64) / (raw.len().max(1) as f64) - 1.0);
    println!(
        "Packed {} {src_kind} entries (block_size={block_size}): {} B -> {} B ({delta_pct:+.1}%), load+validate={load_ms:.2} ms, exact_lookup={verify_ns_per_lookup:.0} ns/key -> {}",
        entries.len(),
        raw.len(),
        encoded.len(),
        args[1]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_strings_maps_unicode_and_sorts_keys() {
        let json = r#"{
            "read": {"DEFAULT": "ɹ\u02c8id", "VBD": "ɹ\u02c8\u025bd", "NOUN": null},
            "OS": "\u02c8O\u02c8\u025bs",
            "hello": "h\u0259l\u02c8O"
        }"#;
        let entries = parse_json_lexicon(json.as_bytes()).expect("valid JSON lexicon");
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].0, "OS");
        assert_eq!(entries[0].1, SourceValue::String("ˈOˈɛs".to_owned()));
        assert_eq!(entries[1].0, "hello");
        assert_eq!(entries[1].1, SourceValue::String("həlˈO".to_owned()));
        assert_eq!(entries[2].0, "read");
        assert_eq!(
            entries[2].1,
            SourceValue::Map(vec![
                ("DEFAULT".to_owned(), Some("ɹˈid".to_owned())),
                ("VBD".to_owned(), Some("ɹˈɛd".to_owned())),
                ("NOUN".to_owned(), None),
            ])
        );

        let (encoded, _, _) =
            encode_and_verify(&entries, DEFAULT_LEXICON_BLOCK_SIZE).expect("GOSLEX2 round-trip");
        assert!(encoded.starts_with(b"GOSLEX2\0"));
    }

    #[test]
    fn parses_surrogate_pairs_and_standard_escapes() {
        let json = r#"{"a\"b\\c\/d": "\uD83D\uDE00\t\n"}"#;
        let entries = parse_json_lexicon(json.as_bytes()).expect("valid escapes");
        assert_eq!(entries[0].0, "a\"b\\c/d");
        assert_eq!(entries[0].1, SourceValue::String("😀\t\n".to_owned()));
    }

    #[test]
    fn rejects_malformed_or_duplicate_json_lexicons() {
        for bad in [
            "{}",
            r#"{"a": "b", "a": "c"}"#,
            r#"{"a": {"DEFAULT": "x", "DEFAULT": "y"}}"#,
            r#"{"a": {}}"#,
            r#"{"a": 123}"#,
            r#"{"a": {"DEFAULT": true}}"#,
            r#"{"a": "\uD800"}"#,
            r#"{"a": "\uDC00"}"#,
            r#"{"a": "\uD800\u0041"}"#,
            "{\"a\": \"bad\nline\"}",
            r#"{"a": "b"} trailing"#,
        ] {
            assert!(
                parse_json_lexicon(bad.as_bytes()).is_err(),
                "expected error for {bad:?}"
            );
        }
    }
}
