//! Benchmarks `RuneVox` v8 (`44.1 kHz` multi-speaker `base.runevox` + plug-in `.rvvoice`)
//! single-core latency, `×RT`, voice-prepare µs, and instant voice-switch µs on desktop or Pixel 8a.
//!
//! Usage:
//! `runevox-bench-v8 BASE_RUNEVOX VOICE1_RV VOICE2_RV LEXICON G2P PROMPTS_TXT REPEATS [RAMP=3,8] [STEADY=16]`

use std::error::Error;
use std::fs;
use std::sync::Arc;
use std::time::Instant;

use runevox_runtime::{EnglishFrontend, PhoneTokenizer};
use runevox_voice::v8::{BaseModelV8, HOP_SAMPLES_44K, SAMPLE_RATE_44K};
use runevox_voice::{ChunkSchedule, PlanNoise, PlanOptions};

const MAX_BENCH_CHUNK_FRAMES: usize = 64;

fn validate_chunk_size(label: &str, value: usize) -> Result<usize, Box<dyn Error>> {
    if value == 0 || value > MAX_BENCH_CHUNK_FRAMES {
        return Err(format!(
            "invalid {label} chunk size {value} (expected 1..={MAX_BENCH_CHUNK_FRAMES})"
        )
        .into());
    }
    Ok(value)
}

#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 7 || args.len() > 9 {
        return Err(
            "usage: runevox-bench-v8 BASE_RUNEVOX VOICE1_RV VOICE2_RV LEXICON G2P PROMPTS_TXT REPEATS [RAMP=3,8] [STEADY=16]"
                .into(),
        );
    }
    let repeats: usize = args[6].parse()?;
    if repeats == 0 {
        return Err("repeats must be >= 1".into());
    }
    let ramp: Vec<usize> = match args.get(7) {
        Some(s) if s.trim().is_empty() => Vec::new(),
        Some(s) => s
            .split(',')
            .map(|tok| {
                let v: usize = tok.trim().parse()?;
                validate_chunk_size("ramp", v)
            })
            .collect::<Result<_, _>>()?,
        None => vec![3, 8],
    };
    let steady = validate_chunk_size(
        "steady",
        args.get(8).map_or(Ok(16usize), |s| s.trim().parse())?,
    )?;
    let schedule = ChunkSchedule { ramp, steady };

    let prompts_raw = fs::read_to_string(&args[5])?;
    let prompts: Vec<&str> = prompts_raw.lines().filter(|l| !l.trim().is_empty()).collect();
    if prompts.is_empty() {
        return Err(format!("prompts file {} contains no non-empty lines", args[5]).into());
    }

    let t_load = Instant::now();
    let base = BaseModelV8::from_bytes(&fs::read(&args[0])?)?;
    let base_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let v1_bytes = fs::read(&args[1])?;
    let v2_bytes = fs::read(&args[2])?;
    let t_prep = Instant::now();
    let v1 = base.prepare_voice_bytes(&v1_bytes)?;
    let v2 = base.prepare_voice_bytes(&v2_bytes)?;
    let prep_us = t_prep.elapsed().as_secs_f64() * 1e6 / 2.0;

    let mut frontend =
        EnglishFrontend::from_lexicon_bytes(&fs::read(&args[3])?, &fs::read(&args[4])?)?;
    let tokenizer = PhoneTokenizer::new();
    let mut session = base.session(Arc::clone(&v1), schedule.max_chunk())?;

    let t_sw = Instant::now();
    for _ in 0..1000 {
        session.set_voice(Arc::clone(&v2))?;
        session.set_voice(Arc::clone(&v1))?;
    }
    let switch_ns = t_sw.elapsed().as_secs_f64() * 1e9 / 2000.0;

    let opts = PlanOptions {
        base_temp: 0.0,
        prosody_temp: 0.70,
        flow_steps: 4,
        speed: 1.0,
        pitch: 1.0,
    };
    let mut pcm = Vec::with_capacity(schedule.max_chunk() * HOP_SAMPLES_44K + 1024);

    // Warmup
    if let Some(&first_text) = prompts.first() {
        let ph = frontend.phonemize(first_text)?;
        let ids: Vec<u16> = tokenizer
            .encode(&ph)
            .into_iter()
            .filter(|&id| id > 0 && id < 180)
            .map(|id| id as u16)
            .collect();
        if !ids.is_empty() {
            for _ in 0..2 {
                session.begin(&ids, opts, PlanNoise::from_seed(42))?;
                while session.next_chunk(&schedule, &mut pcm)? {}
            }
        }
    }

    println!(
        "base_load_ms={base_load_ms:.2} | voice_prepare_us={prep_us:.1} | voice_switch_ns={switch_ns:.1} | sample_rate={SAMPLE_RATE_44K} | ramp={:?} steady={steady}",
        schedule.ramp
    );
    println!("case\trep\tvoice\tphones\tframes\tplan_ms\tfirst_ms\ttotal_ms\tsamples\te2e_rtf\tsynth_rtf");

    let mut all_first = Vec::new();
    let mut all_plan = Vec::new();
    let mut all_e2e_rtf = Vec::new();
    let mut all_synth_rtf = Vec::new();

    for (ci, &text) in prompts.iter().enumerate() {
        for rep in 0..repeats {
            // Alternate voices every repetition to prove zero-overhead live voice switching!
            let use_v2 = (ci + rep) % 2 == 1;
            session.set_voice(if use_v2 { Arc::clone(&v2) } else { Arc::clone(&v1) })?;

            let t0 = Instant::now();
            let ph = frontend.phonemize(text)?;
            let ids: Vec<u16> = tokenizer
                .encode(&ph)
                .into_iter()
                .filter(|&id| id > 0 && id < 180)
                .map(|id| id as u16)
                .collect();
            if ids.is_empty() {
                return Err(format!("prompt {ci} produced zero phones").into());
            }

            let t_plan = Instant::now();
            let frames = session.begin(&ids, opts, PlanNoise::from_seed(42 + ci as u64))?.num_frames;
            let plan_ms = t_plan.elapsed().as_secs_f64() * 1000.0;

            let t_synth = Instant::now();
            let mut first_ms = 0.0_f64;
            let mut first_done = false;
            let mut n_samples = 0usize;
            while session.next_chunk(&schedule, &mut pcm)? {
                if !pcm.is_empty() && !first_done {
                    first_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    first_done = true;
                }
                n_samples += pcm.len();
            }
            let synth_ms = t_synth.elapsed().as_secs_f64() * 1000.0;
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let audio_ms = (n_samples as f64) * 1000.0 / (SAMPLE_RATE_44K as f64);
            let e2e_rtf = total_ms / audio_ms;
            let synth_rtf = synth_ms / audio_ms;
            all_first.push(first_ms);
            all_plan.push(plan_ms);
            all_e2e_rtf.push(e2e_rtf);
            all_synth_rtf.push(synth_rtf);

            println!(
                "{ci:02}\t{rep}\t{}\t{}\t{frames}\t{plan_ms:.2}\t{first_ms:.2}\t{total_ms:.2}\t{n_samples}\t{e2e_rtf:.4}\t{synth_rtf:.4}",
                if use_v2 { "v2" } else { "v1" },
                ids.len()
            );
        }
    }

    all_first.sort_by(f64::total_cmp);
    all_plan.sort_by(f64::total_cmp);
    all_e2e_rtf.sort_by(f64::total_cmp);
    all_synth_rtf.sort_by(f64::total_cmp);
    let n = all_first.len();
    let p50_first = all_first[n / 2];
    let p95_first = all_first[(n * 95 / 100).min(n - 1)];
    let p50_plan = all_plan[n / 2];
    let p50_e2e = all_e2e_rtf[n / 2];
    let p50_synth = all_synth_rtf[n / 2];
    println!(
        "\nSUMMARY (44.1 kHz) planner_ms_p50={p50_plan:.2} | first_chunk_ms: p50={p50_first:.2} p95={p95_first:.2} | e2e_rtf_p50={p50_e2e:.4} ({:.1}x RT) | synth_rtf_p50={p50_synth:.4} ({:.1}x RT)",
        1.0 / p50_e2e,
        1.0 / p50_synth
    );
    Ok(())
}
