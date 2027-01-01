# RuneVox

RuneVox is a compact, self-contained, multi-voice streaming neural
text-to-speech (TTS) engine written in Rust for on-device CPU inference on
Android (built for GrapheneOS Speech Services) and desktop hosts.

## Highlights

- **Single-thread real-time `44.1 kHz` multi-voice streaming on mobile CPU** —
  runs the unified **RuneVox v8.5** frozen multi-speaker base
  (`Stage2PlannerV8` with 4-step OT-CFM `ProsodyFlow` over shared `A = S * L`
  knots and a 3-pass looped acoustic phone adapter + strictly causal
  `8× 256/448` `UnifiedTrunkV8` with free `L = 1` input lookahead + 75%-overlap
  `1024/256` periodic-Hann causal STFT harmonic-prior waveform head
  `WaveformHead44k`) paired with plug-in `.rvvoice` speaker packs (`30,208`
  bytes each; zero extra W8A8 trunk/adapter MACs, optional per-sample
  `post_gain` loudness calibration, `~10 ns` switching among prepared voices).
  Uses custom ARM64 NEON / `i8mm` / `dotprod` `W8A8` kernels (`smmla`/`sdot`,
  NEON 512-pt/256-pt complex FFTs for 1024-pt/512-pt real FFTs, NEON 1D/2D
  depthwise convs, zero external BLAS/ONNX Runtime dependencies).
- **1.16 MiB stripped 16 KB-aligned native library** — the complete ARM64
  Android shared library (`librunevox_android.so`: English TTS frontend +
  arbitrary-length G2P v2 + RuneVox v8 multi-voice runtime + Sonic residual
  pitch/rate processor + JNI bridge) strips to **1.16 MiB**
  (`1,213,328` bytes) with zero external ML or BLAS dependencies.
- **Compact `W8A8` frozen base + 29.5 KiB plug-in voice packs** — eliminates
  the separate vocoder entirely:
  - `base-en-44k.runevox`: **5.20 MiB** (`5,449,024` bytes, 53 per-row
    symmetric INT8 matrices — 28 acoustic adapter/trunk/head matrices fine-tuned
    with `W8A8` QAT while the planner is frozen, plus 25 post-training quantized
    planner matrices — IEEE FP16 small weights, 178 archived records)
  - `voices/*.rvvoice`: **29.5 KiB** (`30,208` bytes each, 15 FP16 FiLM/bias/EQ
    speaker-conditioning tensors + FP32 `voice.calib` + 32-byte SHA-256
    `voice.base_fingerprint` identifying the source base checkpoint)
  - `lexicon-v2.bin` (`GOSLEX2\0`) + `g2p-v2.tensors` (schema v2): **2.11 MiB**
    (`923,499` + `1,290,240` bytes; lossless front-coded 6-bit packed lexicon +
    arbitrary-length 2–64-char Inkling 2 Mini `PonderNet` G2P with per-channel
    INT8 + FP16 storage)
- **Linear-time, zero-regex English TTS frontend** — handles real-world
  TalkBack and mobile text (ALL-CAPS alerts, ISO and written dates, slash
  dates with a month-first or day-first preference, 12h/24h
  times, URLs/emails/paths, IPv4/IPv6, phone numbers, currency, units, signed
  ranges, Android build IDs, mixed-case/lowercase technical acronyms,
  superscripts/fractions, emoji, markdown links, bilingual Greek/English alerts
  that skip Greek prose while preserving standalone Greek math/science symbols,
  SI units, and equations, and contextual homographs like `read`, `live`,
  `close`, `use`, `lead`, `invalid`) with hard O(n) safety caps and
  `#![forbid(unsafe_code)]`.
- **Request-scoped multi-sentence prosody continuity & calibrated pauses** —
  uses boundary-aware adaptive phrase splitting (`<= 150` UTF-16 units on the
  first phrase for instant time-to-first-audio, `<= 360` UTF-16 units on
  continuation phrases to avoid artificial mid-sentence cuts), request-scoped
  stationary AR(1) baseline-latent carry (active when `base_temp > 0`; Android
  v8 defaults to deterministic `base_temp = 0.0`) + bounded mid-sentence rate
  EMA in unity coordinates (tested for stationarity over 200 synthetic steps,
  bit-exact single-phrase path), and chunk-schedule-invariant measured silence
  top-up across clause, newline, sentence, and paragraph boundaries (zero
  cross-request state leakage).
- **Native planner speech-rate (`0.5×–1.5×`) and formant-preserving pitch
  (`0.70×–1.50×`) control** — scales duration budgets (with gentle separator
  compression above `1.0×`) and separates the unity-pitch trunk F0 contour from
  the pitch-scaled harmonic oscillator (`50–550 Hz`) so pitch shifts preserve
  natural vocal-tract formants with zero WSOLA artifacts. Sonic transparently
  handles the remaining speedup above `1.5×`, including small steps like
  `1.55×`. It also corrects duration errors of at least `4%` and out-of-range
  pitch, supporting `0.1×–6.0×` speed and `0.25×–4.0×` pitch.

## Workspace Layout

| Path | Description |
| --- | --- |
| `crates/runevox-model` | `#![forbid(unsafe_code)]` `.runevox` archive encoder/validator, `GOSLEX2\0` lossless front-coded lexicon reader/encoder, and G2P v2 schema. Zero external dependencies. |
| `crates/runevox-runtime` | `#![forbid(unsafe_code)]` linear-time English TTS frontend (`src/english/`), G2P v2 Inkling 2 Mini inference (`src/g2p.rs`, `src/g2p_v2.rs`), abbreviation/URL-aware adaptive phrase splitter (`src/phrase_split.rs`), and Sonic WSOLA processor (`src/sonic.rs`). Only depends on `libm`. |
| `crates/runevox-voice` | RuneVox v8 (`44.1 kHz` multi-speaker `src/v8/`) whole-phrase planner (`ProsodyFlow` OT-CFM + `A = S * L` knots), strictly-causal acoustic trunk, 75%-overlap harmonic-prior waveform head, ARM64 NEON / `i8mm` / `dotprod`, x86_64 AVX2 + FMA, and scalar kernels, packer (`runevox-pack-v8`), parity verifier (`runevox-verify-v8`), benchmark (`runevox-bench-v8`), and WAV renderer (`runevox-render-v8`, `--features frontend`). Only depends on `libm`. |
| `crates/runevox-android` | Minimal Android JNI `cdylib` (`Java_app_grapheneos_speechservices_tts_NativeVoice_*`) exposing multi-voice v8 lifecycle and synthesis (`nativeCreateV8`, `nativeGetSampleRate`, `nativeLoadVoice`, `nativeUnloadVoice`, `nativeSynthesize`, `nativeSetCancelled`, `nativeDestroy`), generation-checked `Arc` handle table (up to 16 concurrent engines, 64 voices per engine), batched `rangeStart` word markers, and bounded PCM16 callbacks. |
| `android/build-native.sh` | Reproducible NDK `arm64-v8a` and `x86_64` build script using `CARGO_ENCODED_RUSTFLAGS` path remapping, `llvm-strip`, and 16 KB ELF LOAD alignment checks. |
| `research/g2p_v2/` | PyTorch G2P v2 training, external corpus prep (`prep_external_data.py`), 7-model consensus distillation (`run_ensemble_and_student.py`), 100%-data production student (`train_prod100.py`), and `g2p-v2.tensors` staging/export (`export_g2p_v2.py`). |
| `research/runevox_v8/` | PyTorch `44.1 kHz` multi-speaker corpus prep (`prep_v84_studio.py`), planner and unified training (`train_planner_v8.py`, `train_unified_v8.py`), acoustic `W8A8` QAT (`qat_v8.py`, freezing the planner while fine-tuning adapter/trunk/head), held-out voice enrollment (`enroll_voice_v8.py`), evaluation (`eval_tts_v8.py`), folded export (`export_v8.py`), speaker ranking (`rank_speakers_v8.py`), Tier-1b voice polishing (`polish_voices_v8.py`), and loudness/EQ roster calibration (`calibrate_roster_v8.py`). |
| `research/runevox_v7/`, `runevox_v6/`, `stage2_v5/`, `stage2_v3/`, `vocos_v4/`, `export_v3v4/` | Prior single-speaker training pipelines, shared losses/discriminators, and tensor staging utilities retained for provenance. |
| `docs/` | Technical notes: [Architecture](docs/architecture.md), [Model Format](docs/model-format.md), [English Frontend](docs/english-frontend.md). |

## Quick Start

### Run host tests and strict lints

```bash
cargo test --workspace --all-targets --locked
cargo test -p runevox-voice --features frontend --all-targets --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy -p runevox-voice --features frontend --all-targets --locked -- -D warnings
```

### Test the release models

Plain `cargo test` and CI report the real-model tests as ignored. Before a
release, run them on a Unix host with GNU `sha256sum`. Point the command at
the Android asset directory containing `base-en-44k.runevox`, `lexicon.bin`,
`g2p.tensors`, and all 19 `voices/*.rvvoice` packs. Relative paths start at
the workspace root.

```bash
RUNEVOX_V8_TEST_DIR=/path/to/assets cargo +1.100.1 test \
  -p runevox-android -p runevox-voice --features runevox-voice/frontend \
  --lib --release --locked -- --ignored
```

The tests verify all 22 files against [the v8.5 release hashes](crates/v8-models.sha256).
They check audio and word markers for every voice at 1×, 2×, 3× and 6×,
plus request isolation, cancellation, voice switching and streaming parity.

### Runtime assets

Binary model, voice pack, and frontend assets are not checked into git (the
Android checkout expects staged outputs under `data/runevox_v8/android/`,
`data/runevox_v7/android/lexicon-v2.bin`, and `data/stage2_v3/android/g2p-v2.tensors`):

- `base-en-44k.runevox` (`5,449,024` bytes, SHA-256
  `f93e0f686f4f3eb606db5c4c013e0b07fe843e87d7c22093e93a9e6703c7cbff`) and
  `voices/*.rvvoice` (`30,208` bytes each in FP16 mode): Android builds in
  Speech Services verify exact SHA-256 hashes for `base-en-44k.runevox` and the
  19 pinned, loudness-calibrated `.rvvoice` packs (staged under
  `data/runevox_v8/android/voices/`, distributed as prebuilt release artifacts).
  For host export and parity verification against a v8.5 checkpoint exported
  with `research/runevox_v8/export_v8.py` (which writes `base_staging/`,
  `voices_staging/`, and `fixtures/`), pack and verify with `runevox-pack-v8`
  and `runevox-verify-v8`:
  ```bash
  cargo run --release -p runevox-voice --bin runevox-pack-v8 -- \
    --base --w8 path/to/export/base_staging path/to/export/base-w8.runevox
  mkdir -p path/to/export/voices_fp16
  find path/to/export/voices_staging -mindepth 1 -maxdepth 1 -type d -print0 | \
    while IFS= read -r -d '' d; do
      name=$(basename "$d")
      cargo run --release -p runevox-voice --bin runevox-pack-v8 -- \
        --voice --fp16 "$d" "path/to/export/voices_fp16/${name}.rvvoice"
    done
  ```
  Verify `W8A8` parity against every voice listed in `fixtures/manifest.json`
  (or pass an FP32 base packed with `--base --fp32` and FP32 voice packs packed
  with `--voice --fp32` without `--w8-weights` for default FP32 parity mode):
  ```bash
  cargo run --release -p runevox-voice --bin runevox-verify-v8 -- \
    --w8-weights path/to/export/base-w8.runevox \
    path/to/export/voices_fp16 \
    path/to/export/fixtures
  ```
- `lexicon-v2.bin` (`GOSLEX2\0`, `923,499` bytes, SHA-256
  `a6d76b3db23e9c05448b908133aa17b18b8d0ff46c7a66862d93491ec6b5010c`) and
  `g2p-v2.tensors` (schema v2, `1,290,240` bytes, SHA-256
  `a59c4aea9ee80163c4d02fd3fab85d911caee37388af8d03a25d61e3cddb1fbe`):
  use prepacked archives from a release bundle, pack directly from Misaki's
  `us_gold.json` (or convert a legacy `GOSLEX1\0` file) via
  `runevox-pack-lexicon`, or stage and pack G2P v2 tensors via
  `research/g2p_v2/export_g2p_v2.py` + `runevox-pack-g2p-v2`. Training-data
  provenance is documented in [CREDITS](CREDITS).

### Verify English phonemization on CLI

```bash
cargo run --release -p runevox-runtime --bin runevox-verify-english -- \
  path/to/lexicon.bin path/to/g2p.tensors \
  "WARNING: LOW BATTERY. 87% remaining as of 2026-11-24 at 9:42 AM."
```

### Build the stripped Android libraries (`arm64-v8a` and `x86_64`)

Requires the Android NDK and Rust `1.100.1` (matching `CREDITS`) with the
`aarch64-linux-android` and `x86_64-linux-android` targets installed.

```bash
rustup toolchain install 1.100.1 --target aarch64-linux-android,x86_64-linux-android
ANDROID_NDK_ROOT=/path/to/ndk RUSTUP_TOOLCHAIN=1.100.1 ./android/build-native.sh ./out/jniLibs
```

Pass specific ABI names after the output directory (for example,
`./android/build-native.sh ./out/jniLibs arm64-v8a`) to build a single ABI.
For local builds, `RUNEVOX_RUST_VERSION` overrides the expected compiler
version (`any` skips the check). Use `RUSTUP_TOOLCHAIN` to select a toolchain.

When redistributing `librunevox_android.so` (for example inside an Android APK),
package repository-root `LICENSE` and `CREDITS` alongside the binary.

## License & Attribution

RuneVox, including its trained weights, is released under the [MIT
License](LICENSE). The packed lexicon (`lexicon.bin`) remains under Apache-2.0.
Third-party upstream notices, training and enrollment dataset provenance (Hi-Fi
TTS OpenSLR 109 CC BY 4.0, CSTR VCTK 0.92 CC BY 4.0, public-domain LJSpeech
1.1, Misaki Apache-2.0, CMUdict BSD-2-Clause, Brandeis MOT v1.11 / VOA
Editorials, Open English WordNet 2025), and linked crate notices are documented
in [CREDITS](CREDITS).
