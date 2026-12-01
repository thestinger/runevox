//! Runs deterministic native G2P probes from one `RuneVox` archive.

use std::error::Error;
use std::fs;

use runevox_model::g2p::V2_MAX_GRAPHEMES;
use runevox_runtime::GraphemeToPhoneme;

const USAGE: &str = "usage: runevox-verify-g2p MODEL.runevox WORD [WORD ...]";

/// Prints raw model output IDs and decoded phonemes for supplied words.
fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args_os();
    let _program = arguments.next();
    let model = arguments.next().ok_or(USAGE)?;
    let words = arguments
        .map(|word| word.into_string().map_err(|_| "word is not valid UTF-8"))
        .collect::<Result<Vec<_>, _>>()?;
    if words.is_empty() {
        return Err(USAGE.into());
    }

    let mut g2p = GraphemeToPhoneme::from_bytes(&fs::read(model)?)?;
    for word in words {
        let can_direct = !word.is_empty()
            && word.len() <= V2_MAX_GRAPHEMES
            && word.bytes().all(|b| b.is_ascii_alphabetic() || b == b'\'');
        let ids = if can_direct {
            g2p.predict_ids(&word)?
        } else {
            Vec::new()
        };
        let phonemes = g2p.phonemize(&word)?;
        println!("{word}\t{ids:?}\t{phonemes}");
    }
    Ok(())
}
