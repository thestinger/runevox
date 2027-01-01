# English TTS Frontend (`crates/runevox-runtime/src/english/`)

RuneVox's English frontend converts arbitrary UTF-8 text into acoustic phone
symbols (`PHONE_SYMBOLS`) in strict linear time with zero regex crates and zero
external Unicode table crates.

## Three-Stage Architecture

1. **Normalize & Verbalize (`normalize.rs`, `chars.rs`, `tables.rs`)**:
   - Linear Unicode cleanup: strips invisible controls and skin-tone modifiers,
     caps combining marks (Zalgo defense), folds fullwidth/accented Latin and
     Unicode decimal digits, preserves superscript powers (`10³` → `ten cubed`,
     `10⁻³` → `ten to the minus three`) while folding subscripts (`H₂O` → `H2O`),
     and extracts markdown `[label](url)` links with balanced parentheses.
     A zero-width space (U+200B) separates words. Highlight ranges still
     refer to the original text.
   - Phrase-level shout detection: distinguishes ALL-CAPS alerts
     (`WARNING: LOW BATTERY.`) from acronyms (`HTTPS`, `USB-C`, `2FA`, `APK`).
     Network labels like `GSM/WCDMA` keep their letter names in lists.
   - Explicit semiotic parsers emit ordinary spoken words (never raw IPA),
     guaranteeing natural word spacing across joined tokens:
     - URLs (including bracketed IPv6 hosts and ports), emails, file paths, and
       filenames with alphanumeric extensions (`.mp3`, `.mp4`).
     - ISO dates/datetimes with calendar validation and timezone offsets
       (`2026-11-24`, `2026-11-24T09:42:00+01:00`; invalid dates like
       `2026-02-30` are read literally).
     - Slash dates with a two- or four-digit year. `03/04/2026` means March
       fourth by default. Calling `set_slash_date_order(SlashDateOrder::DayFirst)`
       on `EnglishFrontend` or `TextSynthesizer` selects April third instead.
       Both orders read `11/24/2026` and `24/11/2026` as November twenty-fourth.
     - Capitalized written month dates (`Nov. 24, 2026`),
       12h/24h times (`9:42 AM`, `3:30`, `14:00`), and phone numbers
       (`+1 (202) 555-0100`, `+12025550100`). A leading `+` and 10–15 digits
       starting with a nonzero digit suggest a phone number outside arithmetic
       and quantity contexts. North American numbers use 1–3–3–4 grouping.
     - IPv4/IPv6 (including trailing `::` and IPv4-mapped `::ffff:1.23.4.5`),
       dotted versions (`16.0.4`, `v2.1`), currency, percentages, units, signed
       and mixed vulgar fractions (`−½`, `1½`), dimensions, ordinals, decades,
       years, digit codes (`PIN 482910`), abbreviations, curated UI/alert emoji
       (with duplicate run collapsing), and regional-indicator flags.
     - **Greek prose filtering vs. math/science symbols**: skips multi-letter or
       accented Greek prose words (e.g., bilingual Greek/English emergency
       alerts), same-clause single-letter articles (`ο`/`η`), elisions, slash
       choice lists, and orphaned skipped-Greek punctuation without emitting
       spurious range anchors, while preserving standalone Greek math/science
       symbols (`π`, `Δx`, `α`), SI units (`μΩ`, `µs`), clause-scoped equations
       (`αβ = γ`, `αβ + 2`), and Greek URLs/paths/filenames.

2. **Contextual Homograph Disambiguation (`disambiguate.rs`)**:
   - Sentence-scoped contextual rules resolve high-frequency English homographs
     and UI control labels without a heavy neural POS tagger: `read`, `live` /
     `lives`, `close` (including standalone/imperative controls like `Close`,
     `Please close.`, `Close app` vs `Very close!`), `use` / `uses` / `used`,
     `lead`, `wind`, `tear`, `bow`, `bass`, `wound`, `invalid`, `minute`,
     `content`, `record`, `separate`, `project`, `abuse`, `present`, `object`,
     `contract`, `produce`, `permit`,
     `refuse`, `desert`, `resume`, `number`, and function words (`a`, `the`,
     `to`).

3. **Pronounce & Assemble (`pronounce.rs`)**:
   - Resolution priority: contextual function/homograph rules → curated owned
     IPA overrides → `PackedLexicon` (`GOSLEX2\0`) → productive English
     suffix morphology (`-s`/`-'s`/`-es`/`-ies`, `-ed`, `-ing`, `-ly`, `-er`,
     `-est`, `-ness`) → productive English prefix decomposition (`un-`, `re-`,
     `de-`, `over-`, `under-`, `micro-`, `auto-`, etc., with suffix resolution
     on the stem) → lowercase closed-compound split → gated neural G2P v2
     fallback (arbitrary-length schema v2 Inkling 2 Mini `PonderNet` up to 64
     chars in one pass) with a request-scoped bounded FIFO cache (`G2pCache`,
     256 entries) → letter/digit spelling fallback.
   - Single-pass `assemble_phonemes_tracked` enforces hard byte caps
     (`MAX_WINDOW_PHONES`, `MAX_TOTAL_PHONES`) and restricts every output
     character to `PHONE_SYMBOLS`, while keeping `phonemize_with_token_trace`
     byte-for-byte consistent with emitted phonemes.

## Safety Bounds

- `MAX_INPUT_BYTES = 65_536` per call, windowed in `MAX_WINDOW_BYTES = 2_048`
  chunks preferring boundaries outside URLs and markdown links (falling back to
  a hard UTF-8 boundary cut when no safe boundary fits within the cap).
- `MAX_CHUNK_BYTES = 128`, `MAX_SPOKEN_PER_CHUNK = 64`, `MAX_URL_SEGMENTS = 16`.
- Whole currency amounts and ordinals beyond 18 significant digits use
  digit-by-digit speech. Only the first 32 significant digits are read,
  followed by any minor units or the ordinal suffix.
- `MAX_G2P_CALLS_PER_WINDOW = 16` charged in deterministic forward order before
  cache lookup (1 call per eligible word up to 64 chars with G2P v2).
- `EnglishFrontend` retains zero cross-request OOV cache state: standalone
  `phonemize*` calls use a local `G2pCache`, and `TextSynthesizer::synthesize`
  strips bounded Markdown `[label](url)` links once
  (`strip_markdown_links_mapped`, preserving original offsets for word markers)
  before splitting sentences and pieces, sharing one request-local `G2pCache`
  via `phonemize_checked_prestripped_with_cache` and dropping it automatically
  on return, error, or cancellation.
- `mini_phrases`, `split_phrase_to_limit`, `take_next_phrase_piece`, and
  `streaming_phrase_spans` (`phrase_split.rs`) split input in strict O(n) time
  and strictly obey their UTF-16 caps (clamping `0` to `1`, with the single
  surrogate-pair scalar exception at effective cap `1`), preferring boundaries
  outside abbreviations, versions, URLs, and bounded Markdown links that fit
  within the active cap. `mini_phrases` preserves the uniform `<= 150`
  UTF-16-unit limit, while `streaming_phrase_spans` uses `<= 150` UTF-16 units
  on phrase 0, expands continuation phrases to `<= 360` UTF-16 units, and tags
  each boundary (`Forced`, `Clause`, `Newline`, `Sentence`, `Paragraph`, `End`).
