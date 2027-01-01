# RuneVox Binary Model Formats

RuneVox uses two compact binary formats validated by `crates/runevox-model`
(`#![forbid(unsafe_code)]`).

## 1. `.runevox` / `.rvvoice` Tensor Archive (`crates/runevox-model/src/archive.rs`)

Used for `base-en-44k.runevox`, `voices/*.rvvoice`, and `g2p.tensors`.

### Layout

- **64-byte header**:
  - Magic: `RUNEVOX\0` (8 bytes)
  - Format version: `2` (`u16` LE)
  - `ModelKind`: `u16` LE (`8` = `GraphemeToPhoneme`, `14` = `InferenceWeights`)
  - Schema version: `u32` LE
    - `g2p.tensors`: `ModelKind::GraphemeToPhoneme`, schema `2` (arbitrary-length
      Inkling 2 Mini `PonderNet` with per-output-channel `Int8` + `Float32`
      scales and `Float16` small tensors)
    - `base-en-44k.runevox`: `ModelKind::InferenceWeights`, schema `0x52560801`
      (`44.1 kHz` multi-speaker frozen base; 124 folded weight tensors plus 1
      32-byte `UInt8` checkpoint fingerprint record = 125 logical records, 178
      archived records in `W8A8` mode including 53 `.scale` vectors, `5,449,024`
      bytes on disk)
    - `voices/*.rvvoice`: `ModelKind::InferenceWeights`, schema `0x52565601`
      (Tier 1b plug-in voice pack; 17 archived tensors — 15 speaker-conditioning
      FiLM/bias/EQ tensors, 1 `Float32` `voice.calib` vector holding per-speaker
      prosody/rail/gain calibration, and 1 32-byte `UInt8`
      `voice.base_fingerprint` SHA-256 identifying the source base checkpoint
      and matched against the fingerprint embedded in the base archive —
      `30,208` bytes on disk in `--voice --fp16` mode with `Float16`
      conditioning tensors, or `58,176` bytes in `--voice --fp32` mode with
      `Float32` conditioning tensors)
  - Tensor count (`u32`, max `4,096`), section offsets, archive size, and an
    `xxh64` archive checksum at header bytes `56..64` covering bytes `[64..]`
    (tensor records, name table, padding, and aligned payloads).
- **96-byte tensor records** (strictly sorted by UTF-8 tensor name for
  deterministic encoding and binary search, each with its own `xxh64` payload
  checksum) + 64-byte-aligned raw payloads.
- **Validation**: Rejects truncated headers, archive/tensor checksum mismatches,
  duplicate or unsorted tensor names, non-zero padding, invalid layouts, missing
  or malformed `.scale` tensors, overflowing/negative scales, non-finite
  floating-point values (`NaN`/`Inf`), and mismatched `voice.base_fingerprint`
  hashes when attaching a `.rvvoice` pack to a frozen base.

### W8A8 & FP16 Weight Storage

`runevox-pack-v8 --base --w8` packs the frozen RuneVox v8 base with
per-output-row symmetric `DataType::Int8` + `Float32` `.scale` tensors for the
53 high-MAC / large pointwise and attention matrices (`25` in `Stage2PlannerV8`
across conv/attn/flow blocks and `dur_fc1`, `3` in the looped adapter, `17` in
`UnifiedTrunkV8`, and `8` in `WaveformHead44k`), IEEE 754 binary16
(`DataType::Float16`, round-to-nearest-even) for the remaining 2-D/3-D/4-D
tensors (folded phone+class embeddings, side/cond projections, AdaLN modulation
heads, depthwise convolutions, and waveform spectral gain/phase heads), and
`Float32` for all 1-D biases, norms, and gates (speaker prosody/rail/gain
statistics live in each `.rvvoice` pack's `voice.calib` tensor).

At load time, `runevox-voice` packs the 53 `Int8` matrices directly into
architecture-specific `i8mm` (`[out/8, k/8, 4, 2, 8]`), `dotprod`
(`[out/4, k/4, 4, 4]`), x86_64 AVX2 + FMA (`[out/8, k/2, 8, 2]`), or
row-major scalar `PackedLinearI8` tiles for native `W8A8` execution (never
expanding them to `Float32`), and dequantizes the small `Float16` tensors once
into packed `Float32` buffers. When preparing a `.rvvoice` pack, adapter FiLM
scales fold into RMSNorm weights and `W8A8` trunk FiLM scales fold into per-row
output dequantization scales (zero extra MACs in `W8A8` mode). FP32 trunk
execution applies `mul_add` per frame, and non-unity `post_gain` scales output
PCM samples.

## 2. `GOSLEX2\0` Packed Lexicon (`crates/runevox-model/src/text_frontend.rs`)

Used for `lexicon.bin` (`923,499` bytes, 90,248 English pronunciation entries —
68.1% smaller than `GOSLEX1\0` with 100% lossless bit-exact fidelity while
retaining packed storage in memory).

- **Header (16 bytes)**: Magic `GOSLEX2\0` (8 bytes), `entry_count` (`u32` LE),
  `block_size` (`u16` LE, default `32`), `phone_count` (`u8`, `1..=64`), and
  `pos_count` (`u8`, `0..=127`).
- **Symbol tables**: Sorted unique UTF-8 phone characters (46 symbols in English
  Misaki, fitting in 6 bits each) followed by sorted unique POS tag names
  (10 tags: `ADJ`, `ADV`, `DEFAULT`, `DT`, `NOUN`, `None`, `VBD`, `VBN`, `VBP`,
  `VERB`).
- **Block offset table**: `ceil(entry_count / block_size) + 1` little-endian
  `u32` relative byte offsets into the block payload.
- **Front-coded blocks**: Each block begins with a full UTF-8 anchor key for
  direct binary search; subsequent entries front-code both UTF-8 keys and
  6-bit-packed phone IDs against the previous entry in the block (with compact
  1-byte prefix/suffix headers and escape codes for long tokens), plus 1-byte
  POS tag IDs for context maps. Lookups avoid heap allocation via `LexiconText`
  (`~460 ns` median decoded `get` on shuffled hits, faster `contains_key`
  presence checks, and `~2.7 ms` load+validate decoding entries into scratch
  buffers while keeping packed storage in memory) under `#![forbid(unsafe_code)]`.
