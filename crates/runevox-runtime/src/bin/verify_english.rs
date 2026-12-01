//! Runs deterministic native English text-to-phoneme probes.

use std::error::Error;
use std::fs;

use runevox_runtime::{EnglishFrontend, PhoneTokenizer};

const USAGE: &str = "usage: runevox-verify-english LEXICON.bin G2P.tensors TEXT [TEXT ...]";

/// Prints phoneme characters and unpadded acoustic-model IDs for supplied text.
fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args_os();
    let _program = arguments.next();
    let lexicon_path = arguments.next().ok_or(USAGE)?;
    let g2p_path = arguments.next().ok_or(USAGE)?;
    let inputs = arguments
        .map(|input| input.into_string().map_err(|_| "text is not valid UTF-8"))
        .collect::<Result<Vec<_>, _>>()?;
    if inputs.is_empty() {
        return Err(USAGE.into());
    }

    let lexicon = fs::read(lexicon_path)?;
    let g2p = fs::read(g2p_path)?;
    let mut frontend = EnglishFrontend::from_lexicon_bytes(&lexicon, &g2p)?;
    let phone_tokenizer = PhoneTokenizer::new();
    for input in inputs {
        let phonemes = frontend.phonemize(&input)?;
        let ids = phone_tokenizer.encode(&phonemes);
        println!("{input:?}\t{phonemes:?}\t{ids:?}");
    }
    Ok(())
}
