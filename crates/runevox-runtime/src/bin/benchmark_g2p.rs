//! Benchmarks warm native grapheme-to-phoneme inference on one thread.

use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

use runevox_runtime::GraphemeToPhoneme;

const DEFAULT_WORD: &str = "xylophone";
const DEFAULT_MEASURED_RUNS: usize = 100;
const WARMUP_RUNS: usize = 20;
const USAGE: &str = "usage: runevox-benchmark-g2p MODEL.runevox [WORD] [RUNS]";

/// Reports warm single-word G2P latency.
fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args_os();
    let _program = arguments.next();
    let model = arguments.next().ok_or(USAGE)?;
    let word = arguments
        .next()
        .map(|word| word.into_string().map_err(|_| "word is not valid UTF-8"))
        .transpose()?
        .unwrap_or_else(|| DEFAULT_WORD.to_owned());
    let measured_runs = arguments
        .next()
        .map(|value| value.to_string_lossy().parse::<usize>())
        .transpose()?
        .unwrap_or(DEFAULT_MEASURED_RUNS);
    if arguments.next().is_some() || word.is_empty() || measured_runs == 0 {
        return Err(USAGE.into());
    }

    let encoded = fs::read(model)?;
    let load_start = Instant::now();
    let mut g2p = GraphemeToPhoneme::from_bytes(&encoded)?;
    let load_milliseconds = load_start.elapsed().as_secs_f64() * 1_000.0;
    for _warmup in 0..WARMUP_RUNS {
        black_box(g2p.phonemize(black_box(&word))?);
    }
    let mut timings = Vec::with_capacity(measured_runs);
    let mut checksum = 0;
    for _measured in 0..measured_runs {
        let start = Instant::now();
        let output = g2p.phonemize(black_box(&word))?;
        timings.push(start.elapsed().as_secs_f64() * 1_000.0);
        checksum += output.len();
        black_box(output);
    }
    timings.sort_unstable_by(f64::total_cmp);
    let median = timings[timings.len() / 2];
    let p95 = timings[(timings.len() - 1) * 95 / 100];
    println!(
        "word={word:?} utf16_units={} warmups={WARMUP_RUNS} runs={measured_runs} \
         load_ms={load_milliseconds:.3} median_ms={median:.6} p95_ms={p95:.6} \
         checksum={checksum}",
        word.encode_utf16().count(),
    );
    Ok(())
}
