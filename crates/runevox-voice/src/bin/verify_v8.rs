//! Verifies `RuneVox` v8 (`44.1 kHz` multi-speaker `base.runevox` + plug-in `.rvvoice`)
//! Rust parity against CPU-FP32 and W8A8 `PyTorch` golden fixtures, multi-partition streaming
//! equivalence, and instant mid-session voice-switching invariance.
//!
//! Usage:
//! `runevox-verify-v8 [--w8-weights] BASE_RUNEVOX VOICES_DIR FIXTURES_DIR`

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use runevox_model::{Archive, DataType};
use runevox_voice::v8::{
    BaseModelV8, HOP_SAMPLES_44K, PreparedVoiceV8, is_runevox_v8_w8_tensor,
};
use runevox_voice::{ChunkSchedule, PlanNoise, PlanOptions};

fn read_f32s(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("non-aligned f32 file: {}", path.display()).into());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

fn read_i32s(path: &Path) -> Result<Vec<i32>, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("non-aligned i32 file: {}", path.display()).into());
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| i32::from_le_bytes(b))
        .collect())
}

fn check_all_finite(xs: &[f32], label: &str) -> Result<(), Box<dyn Error>> {
    if let Some((i, &v)) = xs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(format!("{label}: non-finite value {v} at index {i}").into());
    }
    Ok(())
}

fn validate_safe_component(value: &str, label: &str) -> Result<(), Box<dyn Error>> {
    if value.is_empty()
        || value == "."
        || value == ".."
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(format!("unsafe path component for {label}: '{value}'").into());
    }
    Ok(())
}

fn confined_child(root_canon: &Path, child_name: &str, label: &str) -> Result<PathBuf, Box<dyn Error>> {
    validate_safe_component(child_name, label)?;
    let joined = root_canon.join(child_name);
    let canon = fs::canonicalize(&joined)?;
    if !canon.starts_with(root_canon) {
        return Err(format!(
            "{label} path '{}' escapes root '{}'",
            canon.display(),
            root_canon.display()
        )
        .into());
    }
    Ok(canon)
}

fn max_abs_diff(a: &[f32], b: &[f32], label: &str) -> Result<f32, Box<dyn Error>> {
    if a.len() != b.len() {
        return Err(format!("{label}: length mismatch {} != {}", a.len(), b.len()).into());
    }
    let mut worst = 0.0_f32;
    for (idx, (&x, &y)) in a.iter().zip(b).enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(format!("{label}: non-finite value at index {idx} ({x}, {y})").into());
        }
        worst = worst.max((x - y).abs());
    }
    Ok(worst)
}

#[allow(clippy::cast_precision_loss)]
fn envelope_metrics(cand: &[f32], reference: &[f32]) -> Result<(f64, f64), Box<dyn Error>> {
    let n = cand.len().min(reference.len());
    if n == 0 {
        return Err("empty waveform in envelope_metrics".into());
    }
    let c_rms = (cand[..n].iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / (n as f64)).sqrt();
    let r_rms = (reference[..n].iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / (n as f64)).sqrt();
    let rms_ratio = if r_rms > 1e-6 { c_rms / r_rms } else { 1.0 };

    let n_frames = n / HOP_SAMPLES_44K;
    if n_frames == 0 {
        return Err("waveform shorter than one acoustic frame".into());
    }
    let mut sum_err = 0.0_f64;
    for f in 0..n_frames {
        let cf = &cand[f * HOP_SAMPLES_44K..(f + 1) * HOP_SAMPLES_44K];
        let rf = &reference[f * HOP_SAMPLES_44K..(f + 1) * HOP_SAMPLES_44K];
        let ce = (cf.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / (HOP_SAMPLES_44K as f64) + 1e-8).ln() * 0.5;
        let re = (rf.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / (HOP_SAMPLES_44K as f64) + 1e-8).ln() * 0.5;
        sum_err += (ce - re).abs();
    }
    let log_rms_mae = sum_err / (n_frames as f64);
    if !rms_ratio.is_finite() || !log_rms_mae.is_finite() {
        return Err(format!("non-finite envelope metrics rms_ratio={rms_ratio} log_rms_mae={log_rms_mae}").into());
    }
    Ok((rms_ratio, log_rms_mae))
}

fn find_json_field<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\"");
    let mut search = obj;
    while let Some(pos) = search.find(&pat) {
        let after_key = &search[pos + pat.len()..];
        let trimmed = after_key.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            return Some(after_colon.trim_start());
        }
        search = after_key;
    }
    None
}

fn parse_json_str(obj: &str, key: &str) -> Result<String, Box<dyn Error>> {
    let rest = find_json_field(obj, key).ok_or_else(|| format!("missing key {key}"))?;
    let rest = rest.strip_prefix('"').ok_or_else(|| format!("expected string for {key}"))?;
    let end = rest.find('"').ok_or_else(|| format!("unterminated string for {key}"))?;
    Ok(rest[..end].to_owned())
}

fn parse_json_u64(obj: &str, key: &str) -> Result<u64, Box<dyn Error>> {
    let rest = find_json_field(obj, key).ok_or_else(|| format!("missing key {key}"))?;
    let end = rest.find([',', '}', ']', ' ', '\t', '\n', '\r']).unwrap_or(rest.len());
    Ok(rest[..end].parse()?)
}

struct SavedCase {
    voice: String,
    phones: Vec<u16>,
    flow_y0: Vec<f32>,
    seed: u64,
    wav: Vec<f32>,
}

#[allow(
    clippy::too_many_lines,
    clippy::case_sensitive_file_extension_comparisons,
    clippy::cast_precision_loss
)]
fn main() -> Result<(), Box<dyn Error>> {
    let mut w8_mode = false;
    let mut args: Vec<String> = Vec::new();
    for arg in std::env::args().skip(1) {
        if arg == "--w8-weights" {
            w8_mode = true;
        } else if arg.starts_with('-') {
            return Err(format!("unknown flag {arg}").into());
        } else {
            args.push(arg);
        }
    }
    if args.len() != 3 {
        return Err("usage: runevox-verify-v8 [--w8-weights] BASE_RUNEVOX VOICES_DIR FIXTURES_DIR".into());
    }

    let base_bytes = fs::read(&args[0])?;
    if w8_mode {
        let arch = Archive::parse(&base_bytes)?;
        for t in arch.tensors() {
            if t.name().ends_with(".scale") || t.name() == "base.fingerprint" {
                continue;
            }
            if t.dimensions().len() >= 2 {
                let want = if is_runevox_v8_w8_tensor(t.name(), t.dimensions()) {
                    DataType::Int8
                } else {
                    DataType::Float16
                };
                if t.data_type() != want {
                    return Err(format!("tensor {} dtype {:?} != {want:?}", t.name(), t.data_type()).into());
                }
            }
        }
    }

    let base = BaseModelV8::from_bytes(&base_bytes)?;
    let voices_root = fs::canonicalize(&args[1])?;
    let fixtures_root = fs::canonicalize(&args[2])?;
    let manifest_path = confined_child(&fixtures_root, "manifest.json", "manifest.json")?;
    let manifest_raw = fs::read_to_string(&manifest_path)?;

    let mut objects = Vec::new();
    let mut depth = 0usize;
    let mut obj_start = None;
    let mut in_string = false;
    let mut escape = false;
    for (i, ch) in manifest_raw.char_indices() {
        if in_string {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => {
                if depth == 0 {
                    obj_start = Some(i);
                }
                depth += 1;
            }
            '}' => {
                if depth == 0 {
                    return Err("malformed manifest.json: unmatched '}'".into());
                }
                depth -= 1;
                if depth == 0
                    && let Some(st) = obj_start.take()
                {
                    objects.push(&manifest_raw[st..=i]);
                }
            }
            _ => {}
        }
    }
    if in_string || depth != 0 {
        return Err("malformed manifest.json: unclosed string or '{'".into());
    }
    if objects.is_empty() {
        return Err("manifest.json contained no fixture cases".into());
    }

    let mut prepared_voices: BTreeMap<String, Arc<PreparedVoiceV8>> = BTreeMap::new();
    for obj in &objects {
        let vname = parse_json_str(obj, "voice")?;
        validate_safe_component(&vname, "voice")?;
        if let std::collections::btree_map::Entry::Vacant(e) = prepared_voices.entry(vname.clone()) {
            let rv_path = confined_child(&voices_root, &format!("{vname}.rvvoice"), "voice")?;
            let rv_bytes = fs::read(&rv_path)?;
            e.insert(base.prepare_voice_bytes(&rv_bytes)?);
        }
    }

    let first_voice = Arc::clone(prepared_voices.values().next().ok_or("no voices")?);
    let mut session = base.session(first_voice, 32)?;
    let mut pcm_tmp = Vec::with_capacity(32 * HOP_SAMPLES_44K + 1024);

    let schedules = [
        ChunkSchedule { ramp: vec![], steady: 1 },
        ChunkSchedule { ramp: vec![2, 4, 8], steady: 16 },
        ChunkSchedule::default_balanced(),
        ChunkSchedule { ramp: vec![], steady: 32 },
    ];

    let mut saved_first: Option<SavedCase> = None;

    for obj in &objects {
        let cid = parse_json_str(obj, "id")?;
        let dir_name = parse_json_str(obj, "dir")?;
        let vname = parse_json_str(obj, "voice")?;
        let seed = parse_json_u64(obj, "seed")?;
        let cdir = confined_child(&fixtures_root, &dir_name, "fixture dir")?;

        let phones: Vec<u16> = read_i32s(&confined_child(&cdir, "phones.i32", "phones.i32")?)?
            .into_iter()
            .map(|v| u16::try_from(v).map_err(|_| format!("{cid}: invalid phone id {v}")))
            .collect::<Result<_, _>>()?;
        if phones.is_empty() {
            return Err(format!("{cid}: empty phones.i32").into());
        }
        let flow_y0 = read_f32s(&confined_child(&cdir, "flow_y0.f32", "flow_y0.f32")?)?;
        let (durs_name, wav_name) = if w8_mode {
            ("w8_durations.i32", "w8_wav_full.f32")
        } else {
            ("durations.i32", "wav_full.f32")
        };
        let ref_durs: Vec<usize> = read_i32s(&confined_child(&cdir, durs_name, durs_name)?)?
            .into_iter()
            .map(|v| {
                let d = usize::try_from(v).map_err(|_| format!("{cid}: invalid dur {v}"))?;
                if !(1..=runevox_voice::schema::MAX_DURATION).contains(&d) {
                    return Err(format!("{cid}: ref dur {d} outside 1..={}", runevox_voice::schema::MAX_DURATION));
                }
                Ok(d)
            })
            .collect::<Result<_, _>>()?;
        if ref_durs.len() != phones.len() {
            return Err(format!("{cid}: ref_durs len {} != phones len {}", ref_durs.len(), phones.len()).into());
        }
        let ref_t: usize = ref_durs.iter().sum();
        if ref_t == 0 {
            return Err(format!("{cid}: zero reference frame count").into());
        }
        let ref_wav = read_f32s(&confined_child(&cdir, wav_name, wav_name)?)?;
        if ref_wav.len() != ref_t * HOP_SAMPLES_44K {
            return Err(format!(
                "{cid}: reference wav len {} != expected {}",
                ref_wav.len(),
                ref_t * HOP_SAMPLES_44K
            )
            .into());
        }
        check_all_finite(&ref_wav, &format!("{cid}:ref_wav"))?;

        let voice = Arc::clone(&prepared_voices[&vname]);
        session.set_voice(voice)?;

        let opts = PlanOptions {
            base_temp: 0.0,
            prosody_temp: 0.70,
            flow_steps: 4,
            speed: 1.0,
            pitch: 1.0,
        };
        let noise = PlanNoise {
            base_eps: [0.0, 0.0],
            flow_seed: seed ^ 0x51A7_E309,
            source_seed: seed,
        };

        let mut base_wav: Option<Vec<f32>> = None;
        let mut worst_stream = 0.0_f32;
        for (si, sched) in schedules.iter().enumerate() {
            let plan = session.begin_with_flow_noise(&phones, opts, noise, &flow_y0)?;
            if si == 0 {
                if w8_mode {
                    let dur_rel = (plan.num_frames as f64 - ref_t as f64).abs() / (ref_t as f64);
                    let phone_mae: f64 = plan
                        .durations
                        .iter()
                        .zip(&ref_durs)
                        .map(|(&a, &b)| (a as f64 - b as f64).abs())
                        .sum::<f64>()
                        / (ref_durs.len() as f64);
                    if !dur_rel.is_finite() || dur_rel > 0.02 || !phone_mae.is_finite() || phone_mae > 0.50 {
                        return Err(format!(
                            "{cid}: W8 duration drift dur_rel={dur_rel:.4} phone_mae={phone_mae:.4}"
                        )
                        .into());
                    }
                } else if plan.durations != ref_durs {
                    return Err(format!("{cid}: FP32 duration mismatch {:?} != {:?}", plan.durations, ref_durs).into());
                }
            }
            let expected = plan.num_frames * HOP_SAMPLES_44K;
            let mut wav = Vec::with_capacity(expected);
            while session.next_chunk(sched, &mut pcm_tmp)? {
                wav.extend_from_slice(&pcm_tmp);
            }
            if wav.len() != expected {
                return Err(format!("{cid}: len {} != {expected}", wav.len()).into());
            }
            if let Some(prev) = &base_wav {
                let se = max_abs_diff(prev, &wav, &format!("{cid}:sched_{si}"))?;
                worst_stream = worst_stream.max(se);
                if se > 1e-5 {
                    return Err(format!("{cid}: streaming schedule {si} diff {se:.3e} > 1e-5").into());
                }
            } else {
                base_wav = Some(wav);
            }
        }

        let got_wav = base_wav.ok_or("no schedule ran")?;
        check_all_finite(&got_wav, &format!("{cid}:got_wav"))?;
        let (rms_ratio, log_rms_mae) = envelope_metrics(&got_wav, &ref_wav)?;
        if w8_mode {
            println!(
                "[PASS-W8 ] {cid:22} ({vname:9}) | len={:6} (ref {:6}) | stream={worst_stream:.2e} | rms_ratio={rms_ratio:.4} | log_rms_mae={log_rms_mae:.4}",
                got_wav.len(),
                ref_wav.len()
            );
            if !(rms_ratio - 1.0).abs().le(&0.05) || !log_rms_mae.le(&0.20) {
                return Err(format!("{cid}: W8 envelope drift rms_ratio={rms_ratio:.4} log_rms_mae={log_rms_mae:.4}").into());
            }
        } else {
            let wav_err = max_abs_diff(&got_wav, &ref_wav, &format!("{cid}:fp32"))?;
            println!(
                "[PASS-F32] {cid:22} ({vname:9}) | len={:6} | max_abs={wav_err:.3e} | stream={worst_stream:.2e} | rms_ratio={rms_ratio:.4}",
                got_wav.len()
            );
            if !wav_err.le(&2e-3) {
                return Err(format!("{cid}: FP32 max_abs {wav_err:.3e} > 2e-3").into());
            }
        }

        if saved_first.is_none() {
            saved_first = Some(SavedCase {
                voice: vname,
                phones,
                flow_y0,
                seed,
                wav: got_wav,
            });
        }
    }

    if let Some(first) = saved_first {
        session.set_voice(Arc::clone(&prepared_voices[&first.voice]))?;
        let opts = PlanOptions { base_temp: 0.0, prosody_temp: 0.70, flow_steps: 4, speed: 1.0, pitch: 1.0 };
        let noise = PlanNoise { base_eps: [0.0, 0.0], flow_seed: first.seed ^ 0x51A7_E309, source_seed: first.seed };
        let plan = session.begin_with_flow_noise(&first.phones, opts, noise, &first.flow_y0)?;
        let mut wav2 = Vec::with_capacity(plan.num_frames * HOP_SAMPLES_44K);
        while session.next_chunk(&schedules[0], &mut pcm_tmp)? {
            wav2.extend_from_slice(&pcm_tmp);
        }
        let sw_err = max_abs_diff(&first.wav, &wav2, "voice_switch_invariance")?;
        if sw_err != 0.0 {
            return Err(format!("voice switch not bit-exact: diff={sw_err:.3e}").into());
        }
        println!("[PASS-SW ] mid-session voice-switch bit-exact invariance verified (max_abs=0.0)");

        // Verify cross-base prepared-voice rejection on both session::new and set_voice!
        let base2 = BaseModelV8::from_bytes(&base_bytes)?;
        let v_for_base1 = Arc::clone(&prepared_voices[&first.voice]);
        if base2.session(Arc::clone(&v_for_base1), 32).is_ok() {
            return Err("expected BaseModelV8::session to reject voice prepared for another base".into());
        }
        let rv_path = confined_child(&voices_root, &format!("{}.rvvoice", first.voice), "voice")?;
        let v_for_base2 = base2.prepare_voice_bytes(&fs::read(&rv_path)?)?;
        if session.set_voice(v_for_base2).is_ok() {
            return Err("expected VoiceSessionV8::set_voice to reject voice prepared for another base".into());
        }
        println!("[PASS-ID ] cross-base PreparedVoiceV8 rejection verified");
    }

    println!("ALL RUNEVOX V8 PARITY, STREAMING, AND VOICE-SWITCH CHECKS PASSED!");
    Ok(())
}
