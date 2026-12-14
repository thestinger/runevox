//! Renders one or more `RuneVox` v8 `.rvvoice` speaker packs to `44.1 kHz` mono PCM16 WAV files
//! using the exact production Rust frontend + `VoiceSynthesizerV8` pipeline.
//!
//! Usage:
//! `runevox-render-v8 --base BASE.runevox --lexicon LEXICON.bin --g2p G2P.tensors --out-dir OUT_DIR [--prompt TEXT] VOICE.rvvoice...`

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use runevox_voice::v8::SAMPLE_RATE_44K;
use runevox_voice::{ChunkSchedule, PlanOptions, VoiceSynthesizerV8};

const DEFAULT_PROMPT: &str = "Clear speech synthesis matters every day, from quiet notifications at 9:45 AM to navigation prompts like turning right in 500 feet onto Northeast 42nd Avenue.";
const USAGE: &str = "usage: runevox-render-v8 --base BASE.runevox --lexicon LEXICON.bin --g2p G2P.tensors --out-dir OUT_DIR [--prompt TEXT] VOICE.rvvoice...";

fn seed_for_text(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in text.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn write_wav_pcm16(path: &Path, sample_rate: u32, samples: &[f32]) -> Result<(), Box<dyn Error>> {
    let data_bytes = u32::try_from(samples.len().checked_mul(2).ok_or("WAV length overflow")?)?;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(
        &(36_u32.checked_add(data_bytes).ok_or("RIFF size overflow")?).to_le_bytes(),
    );
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        #[allow(clippy::cast_possible_truncation)]
        let q = if s.is_finite() {
            (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16
        } else {
            0
        };
        out.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, out)?;
    Ok(())
}

struct VoiceJob {
    label: String,
    pack_path: PathBuf,
    out_path: PathBuf,
}

fn collect_voice_jobs(voices: &[PathBuf], out_dir: &Path) -> Result<Vec<VoiceJob>, Box<dyn Error>> {
    let mut seen = HashSet::with_capacity(voices.len());
    let mut jobs = Vec::with_capacity(voices.len());
    for pack_path in voices {
        let label = pack_path
            .file_stem()
            .filter(|stem| !stem.is_empty())
            .ok_or_else(|| format!("invalid voice pack path: {}", pack_path.display()))?
            .to_string_lossy()
            .into_owned();
        let out_path = out_dir.join(format!("{label}.wav"));
        if !seen.insert(out_path.clone()) {
            return Err(format!(
                "duplicate output WAV path {} for voice pack {}",
                out_path.display(),
                pack_path.display()
            )
            .into());
        }
        jobs.push(VoiceJob {
            label,
            pack_path: pack_path.clone(),
            out_path,
        });
    }
    Ok(jobs)
}

#[allow(clippy::cast_precision_loss)]
fn main() -> Result<(), Box<dyn Error>> {
    let mut base_path: Option<PathBuf> = None;
    let mut lex_path: Option<PathBuf> = None;
    let mut g2p_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut voices: Vec<PathBuf> = Vec::new();

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--base" => base_path = Some(PathBuf::from(args.next().ok_or(USAGE)?)),
            "--lexicon" => lex_path = Some(PathBuf::from(args.next().ok_or(USAGE)?)),
            "--g2p" => g2p_path = Some(PathBuf::from(args.next().ok_or(USAGE)?)),
            "--out-dir" => out_dir = Some(PathBuf::from(args.next().ok_or(USAGE)?)),
            "--prompt" => prompt = Some(args.next().ok_or(USAGE)?),
            other if other.starts_with("--") => {
                return Err(format!("unknown option {other:?}\n{USAGE}").into());
            }
            other => voices.push(PathBuf::from(other)),
        }
    }

    let base_path = base_path.ok_or(USAGE)?;
    let lex_path = lex_path.ok_or(USAGE)?;
    let g2p_path = g2p_path.ok_or(USAGE)?;
    let out_dir = out_dir.ok_or(USAGE)?;
    if voices.is_empty() {
        return Err(USAGE.into());
    }
    let prompt = prompt
        .or_else(|| env::var("PROMPT").ok())
        .unwrap_or_else(|| DEFAULT_PROMPT.to_owned());

    let jobs = collect_voice_jobs(&voices, &out_dir)?;

    let lex = fs::read(&lex_path)?;
    let g2p = fs::read(&g2p_path)?;
    let base = fs::read(&base_path)?;
    fs::create_dir_all(&out_dir)?;

    let sample_rate = u32::try_from(SAMPLE_RATE_44K)?;
    let cancel = AtomicBool::new(false);
    let seed = seed_for_text(&prompt);
    let mut pcm = Vec::new();

    for job in &jobs {
        let pack = fs::read(&job.pack_path)?;
        let mut synth = VoiceSynthesizerV8::from_bytes(
            &lex,
            &g2p,
            &base,
            &pack,
            ChunkSchedule::default_balanced(),
        )?;
        pcm.clear();
        synth.synthesize(
            &prompt,
            1.0,
            1.0,
            seed,
            PlanOptions::v8_default(),
            &cancel,
            |chunk| {
                pcm.extend_from_slice(chunk);
                Ok(true)
            },
        )?;
        let dur = pcm.len() as f64 / f64::from(sample_rate);
        let rms = (pcm
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / pcm.len().max(1) as f64)
            .sqrt();
        let rms_db = 20.0 * rms.max(1e-9).log10();
        let peak = pcm.iter().map(|&s| s.abs()).fold(0.0_f32, f32::max);
        let clipped = pcm.iter().filter(|&&s| s.abs() >= 0.999).count();
        write_wav_pcm16(&job.out_path, sample_rate, &pcm)?;
        println!(
            "{:22} | dur={dur:5.2}s | rms={rms_db:6.2}dB | peak={peak:.3} | clip={clipped}",
            job.label
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_duplicate_voice_output_stems() {
        let voices = vec![
            PathBuf::from("before/hifi_9017.rvvoice"),
            PathBuf::from("after/hifi_9017.rvvoice"),
        ];
        assert!(collect_voice_jobs(&voices, Path::new("out")).is_err());
    }
}
