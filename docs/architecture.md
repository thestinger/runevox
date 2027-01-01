# RuneVox Architecture

RuneVox synthesizes `44,100 Hz` mono multi-speaker speech end-to-end on a single
CPU thread without external ML runtimes.

## End-to-End Pipeline (RuneVox v8.5)

```text
UTF-8 text
  └─▶ strip_markdown_links_mapped -> sentence_spans -> checked piece splitting (150 first / 360 continuation, hit_limit retry)
        └─▶ EnglishFrontend (normalize -> disambiguate -> lexicon/G2P -> IPA)
              └─▶ PhoneTokenizer (179-symbol acoustic phone IDs)
                    └─▶ Stage2PlannerV8 (192d hybrid encoder + arithmetic duration expectation + 4-step Euler ProsodyFlow + 3-pass adapter)
                          ├─ plug-in .rvvoice FiLM/bias/EQ speaker conditioning (bound via SHA-256 checkpoint fingerprint)
                          ├─ request-scoped 2D stationary AR(1) baseline carry (when base_temp > 0) + mid-sentence rate EMA (unity coords)
                          ├─ native speed (`0.5x–1.5x`) & formant-preserving pitch (`0.70x–1.50x`)
                          └─▶ UnifiedTrunkV8 (`L=1` free input lookahead, 8× 256/448 causal ConvNeXt)
                                └─▶ WaveformHead44k (`H1024Full513Slim`, 75%-overlap 1024/256 causal STFT harmonic-prior head)
                                      └─▶ SonicProcessor (residual speed and pitch)
                                            └─▶ Measured quiet-tail pause top-up (clause/newline/sentence/paragraph)
                                                  └─▶ PCM16 LE callbacks (Android JNI)
```

## Multi-Speaker RuneVox v8.5 Model (`crates/runevox-voice/src/v8/`)

- **Input**: Unpadded sequence of non-zero acoustic phone IDs (`1..=178`,
  `VOCAB_SIZE = 180`; padding ID `0` is filtered out during text synthesis),
  active `.rvvoice` speaker pack token, deterministic per-utterance RNG seed
  (FNV-1a hash of request text in Android JNI), and optional speech rate and
  pitch.
- **Planner & Looped Adapter (`v8/planner.rs`)**: Encodes whole-phrase phoneme
  context and 22 deterministic linguistic/prosodic side features
  (`Stage2PlannerV8`, `dim = 192`, `exp = 512`, 3 symmetric ConvNeXt + 2 RoPE
  attention blocks), predicts per-phone durations using arithmetic expectations
  (separating both spaces and pause-punctuation tokens into `rate_sep`), a 2D
  Cholesky phrase baseline `[mu_f0, rmed]` calibrated per speaker via
  `voice.calib`, shared-boundary voicing with unified morphology `M(2, 2)`, and
  a 4-step forward-Euler OT-CFM `ProsodyFlow` (`dim = 128`, `exp = 256`, 3
  AdaLN-Zero ConvNeXt + 1 RoPE attention block) predicting `2N + 1` shared
  `[f0, log_rms]` knots rendered via the exact linear operator `A = S * L`
  (piecewise-linear interpolation + `[1, 4, 6, 4, 1] / 16` binomial smoothing);
  rendered F0 is clamped to `[voice.calib[4] - 2, voice.calib[5] + 2]` semitones
  (speaker percentile bounds stored in `voice.calib`), and rendered log RMS is
  clamped to `[-10, 0]`. Acoustic phone states are then refined through a 3-pass weight-shared looped
  phone adapter (`dim = 192`, `exp = 384`, untied depthwise dilations `1, 2, 4`
  + per-pass residual gates) before expanding to 512-sample frame rate
  (`44,100 / 512 ≈ 86.13` frames/sec).
- **Plug-In Voice Packs (`v8/schema.rs`, `v8/session.rs`)**: Each `30,208`-byte
  `.rvvoice` pack (`VoicePackV8` / `PreparedVoiceV8`) supplies speaker-specific
  planner biases, adapter/trunk FiLM scales and biases, harmonic/noise spectral
  EQ tilts (`513` bins each), speaker prosody/rail/gain calibration
  (`voice.calib`, including `post_gain`), and a 32-byte `voice.base_fingerprint`
  SHA-256 identifying the source base checkpoint (verified against the
  fingerprint embedded in `BaseModelV8`). When preparing a voice, adapter FiLM
  scales fold into RMSNorm weights and `W8A8` trunk FiLM scales fold directly
  into per-row output dequantization scales (zero extra MACs in `W8A8` mode;
  FP32 trunk execution applies `mul_add` per frame, and non-unity `post_gain`
  multiplies each output PCM sample). Switching between already-prepared voices
  takes `~10 ns`.
- **Strictly Causal Acoustic Trunk (`v8/trunk.rs`, `UnifiedTrunkV8`)**: 8-block
  strictly causal ConvNeXt backbone (`dim = 256`, `exp = 448`, dilations
  `1, 2, 4, 8, 1, 2, 4, 8`) with free `L = 1` input-side lookahead (applied to
  planner-expanded inputs before frame 0, adding 0 ms streaming latency) and
  zero intermediate mel bottleneck or separate vocoder.
- **44.1 kHz Harmonic-Prior Causal Waveform Head (`v8/head44k.rs`)**: Upsamples
  256-dim trunk features 2× to 256-sample subframe rate (`172.27` Hz), predicts
  513-bin log-magnitude harmonic/noise filter gains (modulated by per-voice
  `hd_eq_h`/`hd_eq_n`) and 2D causal ConvNeXt spectral phase-rotation
  refinements (`c_mid = 16`, `c_exp = 24`, 3 causal 2D blocks), excites a
  strictly causal continuous-phase band-limited harmonic oscillator (`50–550 Hz`)
  plus SplitMix64 counter-based Irwin-Hall noise, and synthesizes `44,100 Hz`
  PCM via 75%-overlap 1024-point periodic-Hann inverse RFFT overlap-add
  (3-hop trailing flush emitting up to `768` samples).
- **Native speed & pitch control**: Accepts the full Android TTS range
  (`0.1×–6.0×` speech rate, `0.25×–4.0×` pitch). For rates in `[0.5, 1.5]`,
  duration budgets scale inversely with `speed` (compressing separator pauses
  slightly faster above `1.0×` to preserve lexical clarity while respecting
  per-phone bounds) before trunk generation. For pitches in `[0.70, 1.50]`, the
  planner keeps the trunk F0 conditioning contour at unity (`1.0×`) and scales
  only the harmonic oscillator frequency `f0_osc_hz` (clamped safely to
  `[50, 550]` Hz) so vocal-tract formants remain natural without chipmunk or
  Darth-Vader distortion.
  Above `1.5×`, `SonicProcessor` applies any remaining speedup relative to
  the planner’s realized rate. For example, a `1.55×` request with a
  `1.5×` plan uses a `1.033×` Sonic speedup. Otherwise, the threshold for
  correcting duration rounding or clamping is `4%`. Residual pitch is
  corrected independently at a threshold of `0.1%`.
- **Streaming, continuity & chunking (`text_synth.rs`)**: Strips bounded
  Markdown `[label](url)` links once (`strip_markdown_links_mapped`, zero-alloc
  fast path when absent, preserving original byte offsets for word markers),
  splits sentences via `sentence_spans`, and pulls checked
  pieces with `take_next_phrase_piece` (`<= 150` UTF-16 units until an earlier
  piece actually emits audio, widening immediately to `<= 360` UTF-16 units for
  continuations). On a frontend budget hit, a piece longer than `150` UTF-16
  units retries at `150`. Subsequent retries halve the limit down to `4`.
  For a first piece over 192 phones the planner targets 128 phones until
  audio starts. It then targets 224 when over 288 remain. A new continuation
  piece must also exceed 192 phones per 150 UTF-16 units to trigger this
  policy. Both streaming APIs use the nearest nonoverlapping source word
  boundary after a space so expanded numbers stay together. To keep short
  labels with their values, the planner prefers boundaries that leave at
  least 48 phones on each side. It accepts a shorter piece only if no such
  boundary fits and the input exceeds 512 phones. Without any source word
  boundary in range, it uses the last space or cuts at the limit.
  A stack-local `RequestProsody` carries
  stationary AR(1) whitened 2D phrase-baseline draws (`[mu_f0, rmed]`,
  `e_k = α_b ⊙ e_{k-1} + √(1 - α_b²) ⊙ ε_k`, `|α| <= 0.75`, halved on
  pitch for `?`/`!`, active when `base_temp > 0`; Android v8 defaults to
  `base_temp = 0.0`) and a bounded mid-sentence `ln(rate_lex)` EMA in unity
  coordinates across chunks within one request, then drops on return, error,
  callback stop, or cancellation. Between non-empty chunks, a
  chunk-schedule-invariant RMS quiet-tail tracker credits natural trailing
  silence on the emitted PCM and tops up only the positive deficit to
  speed-scaled clause/newline/sentence/paragraph targets.
  The balanced schedule starts with `[3, 8]` acoustic frames for native
  playback. When Sonic is active, it starts with `[5, 11, 8]` instead.
  Five frames leave 1,792 samples after overlap-add priming, enough for
  Sonic’s 1,356-sample window. Cumulative frame counts of 16, 24 and 40
  target the Pixel 7a’s measured 4,430-sample `AudioTrack` minimum at
  `2×`, `3×` and `6×`. Both ramps continue with 16-frame chunks.
  Other schedules keep their caller-specified chunk sizes.

## SIMD & Quantized Kernels (`crates/runevox-voice/src/kernels/`)

- **W8A8 integer GEMM (`kernels/i8.rs`)**: Per-output-row symmetric `Int8`
  weights paired with per-token symmetric `Int8` activation quantization and
  `Int32` accumulation across the 53 high-MAC / large pointwise and attention
  matrices (`25` in `Stage2PlannerV8`, `3` in the looped adapter, `17` in
  `UnifiedTrunkV8`, `8` in `WaveformHead44k`). Dispatches at load time to
  ARMv8.6 `i8mm` (`smmla`), ARMv8.2 `dotprod` (`sdot`), x86_64 AVX2
  (`vpmaddwd` on sign-extended pairs), or scalar fallback.
- **FP32 NEON & DSP kernels (`kernels/neon.rs`, `kernels/dsp_neon.rs`, `kernels/scalar.rs`)**:
  Hand-tuned `aarch64` NEON kernels for pre-packed 8-channel FP32 GEMMs, causal
  1D/2D depthwise convolutions, and 512-point / 256-point complex FFTs (used for
  1024-point / 512-point real RFFT/iRFFT) with zero per-frame heap allocations.
- **x86_64 runtime dispatch** requires both AVX2 and FMA for the accelerated
  INT8 and FP32 paths. FP32 projections, unit RMSNorm, depthwise convolutions
  and activation quantization reuse the portable loops compiled for those
  features. They preserve the portable rounding and accumulation order.
  Other x86_64 CPUs use the portable kernels.

## Android JNI Boundary (`crates/runevox-android/src/android/voice.rs`)

- Exposes multi-voice v8 methods under
  `app.grapheneos.speechservices.tts.NativeVoice` backed by a generation-checked
  `Arc` handle table (`MAX_ENGINES = 16` concurrent engines, up to
  `MAX_VOICES_PER_ENGINE = 64` voices per engine, eliminating raw-pointer
  use-after-free):
  - `nativeCreate(fds, offsets, lengths) -> jlong` — sequentially reads
    (using `try_reserve_exact`) the 4 asset FD slices (`lexicon.bin`,
    `g2p.tensors`, `base-en-44k.runevox`, and pinned default `.rvvoice` pack at
    voice token `0`) via duplicated descriptors, retaining the packed lexicon
    buffer while unpacking and dropping the raw G2P, base, and voice buffers to
    keep peak load RAM minimal.
  - `nativeGetSampleRate(handle) -> jint` — returns the loaded engine sample
    rate (`44100`).
  - `nativeLoadVoice(handle, fd, offset, length) -> jlong` — verifies
    `voice.base_fingerprint` against the shared base and returns a nonzero
    token for the loaded `.rvvoice` pack. The token is valid only for this
    engine and expires when `nativeDestroy` removes the engine.
  - `nativeSynthesize(handle, voiceToken, textUtf16, speed, pitch, dayFirst: jboolean, pcmBuf, markerBuf, sink) -> jlong`
    — SpeechServices supplies the numeric date order for its Android context on
    each request, independently of the selected voice. Only ambiguous dates such
    as `03/04/2026` depend on it. The engine decodes exact Java UTF-16
    code units with a byte→UTF-16 lookup table,
    copies `44.1 kHz` PCM16 LE chunks into `pcmBuf` and batched
    `(frame, startUtf16, endUtf16)` word markers into `markerBuf`, and invokes
    `sink.onChunk(pcmByteCount: jint, markerCount: jint) -> jboolean` (returning
    `false` halts synthesis cleanly; mapped to Android
    `SynthesisCallback.rangeStart` + `audioAvailable`).
  - `nativeSetCancelled(handle, cancelled)` — atomic teardown cancellation
    flag for `onDestroy`.
  - `nativeDestroy(handle)` — removes the handle from the table, drops the
    `Arc` outside the lock, and hints `mallopt(M_PURGE_ALL, 0)` (falling back to
    `mallopt(M_PURGE, 0)` for GrapheneOS `hardened_malloc`) so idle/trimmed
    weight pages return to Android.
