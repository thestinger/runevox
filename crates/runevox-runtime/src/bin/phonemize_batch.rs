//! Batch stdin/stdout phonemizer using the exact production `EnglishFrontend` and `PhoneTokenizer`.
//!
//! Reads UTF-8 lines `ID\tTEXT` from stdin and writes `ID\t<space-separated phone IDs>` to stdout.

use std::error::Error;
use std::fs;
use std::io::{self, BufRead, BufWriter, Write};

use runevox_runtime::{EnglishFrontend, PhoneTokenizer};

const USAGE: &str = "usage: runevox-phonemize-batch LEXICON.bin G2P.tensors";

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os();
    let _prog = args.next();
    let lexicon_path = args.next().ok_or(USAGE)?;
    let g2p_path = args.next().ok_or(USAGE)?;

    let lexicon = fs::read(lexicon_path)?;
    let g2p = fs::read(g2p_path)?;
    let mut frontend = EnglishFrontend::from_lexicon_bytes(&lexicon, &g2p)?;
    let phone_tokenizer = PhoneTokenizer::new();
    let mut ids = Vec::with_capacity(256);

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());

    for line in stdin.lock().lines() {
        let line = line?;
        if line.is_empty() {
            continue;
        }
        let Some((id, text)) = line.split_once('\t') else {
            continue;
        };
        let phonemes = frontend.phonemize(text)?;
        phone_tokenizer.encode_into(&phonemes, &mut ids);
        out.write_all(id.as_bytes())?;
        out.write_all(b"\t")?;
        for (i, pid) in ids.iter().enumerate() {
            if i > 0 {
                out.write_all(b" ")?;
            }
            write!(out, "{pid}")?;
        }
        out.write_all(b"\n")?;
    }
    out.flush()?;
    Ok(())
}
