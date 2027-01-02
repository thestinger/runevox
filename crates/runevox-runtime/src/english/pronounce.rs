//! Stage 3: `PackedLexicon` resolution, productive morphology, letter spelling, G2P, and IPA assembly.

use std::collections::VecDeque;
use std::fmt::{self, Debug, Formatter};

use runevox_model::text_frontend::{LexiconText, LexiconValue, PHONE_SYMBOLS, PackedLexicon};

use super::disambiguate::HomographRole;
use super::tables::owned_ipa;
use crate::g2p::GraphemeToPhoneme;

/// Unknown-word spoken fallback phonemes (valid in `PHONE_SYMBOLS`).
pub(crate) const UNKNOWN_PHONEMES: &str = "ˌʌnnˈOn";

const PRIMARY_STRESS: char = 'ˈ';
const SECONDARY_STRESS: char = 'ˌ';
const DIPHTHONGS: &str = "AIOQWYʤʧ";
const VOWELS: &str = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
const UNVOICED_S_ENDINGS: &str = "ptkfθ";
const SYLLABIC_S_ENDINGS: &str = "szʃʒʧʤ";
const UNVOICED_ED_ENDINGS: &str = "pkfθʃsʧ";
const US_TAUS: &str = "AIOWYiuæɑəɛɪɹʊʌ";
const DOUBLED_ING_CONSONANTS: &str = "bcdgklmnprstvxz";
const MAX_G2P_WORD_CHARS: usize = 64;
const MAX_G2P_CACHE_ENTRIES: usize = 256;
const MAX_G2P_CALLS_PER_WINDOW: usize = 16;

/// How one spoken item should be pronounced.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PronounceMode {
    /// Ordinary word resolved through lexicon, morphology, compound split, or G2P.
    Lexical,
    /// Explicit letter-by-letter spelling as one bound acronym (e.g. `HTTPS`, `AM`, `FA`).
    Spell,
    /// Curated owned IPA string (must consist solely of `PHONE_SYMBOLS`).
    Owned(&'static str),
    /// Prosodic punctuation mark emitted directly (`; : , . ! ? —`).
    Prosody(char),
}

/// Spacing between this spoken item and the preceding spoken item.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum JoinMode {
    /// Separate spoken word (emits one `' '` phone between adjacent audible items).
    Space,
    /// Bound compound part (concatenated directly onto preceding item, e.g. `well-merited`).
    Bound,
}

/// One spoken unit emitted by Stage 1 normalization and annotated by Stage 2 disambiguation.
#[derive(Clone, Debug)]
pub(crate) struct SpokenItem {
    /// Canonical text to look up or spell.
    pub(crate) text: String,
    /// Whether the original text was all-lowercase, title-case, or all-uppercase (for stress/case).
    pub(crate) case_stress: Option<f64>,
    /// How to pronounce this item.
    pub(crate) mode: PronounceMode,
    /// Join boundary with the preceding item.
    pub(crate) join: JoinMode,
    /// Source chunk index for token-trace ownership.
    pub(crate) src_idx: usize,
    /// Monotonic `verbalize_at` group identifier for ordering-safe range attribution.
    pub(crate) group_id: u32,
    /// Enclosing `(orig_start, orig_end)` byte span of all chunks consumed by `group_id`.
    pub(crate) group_span: (usize, usize),
    /// Optional sub-chunk `(orig_start, orig_end)` byte span for mixed chunks (`Hello,world!`, `🔔café`).
    pub(crate) sub_span: Option<(usize, usize)>,
    /// Coarse POS tag index into `POS_OUTCOMES`.
    pub(crate) tag_id: u8,
    /// Optional targeted homograph role from Stage 2.
    pub(crate) role: Option<HomographRole>,
    /// Optional plural suffix (`-s`) to append after spelling an acronym (`APIs`, `URLs`).
    pub(crate) spell_plural: bool,
    /// True when this item is part of a bound hyphenated compound (enables compound stress balance).
    pub(crate) compound_group: Option<u32>,
}

/// One pronounced item ready for Stage 3 IPA assembly and tracing.
#[derive(Clone, Debug)]
pub(crate) struct PronouncedItem {
    pub(crate) phonemes: String,
    pub(crate) join: JoinMode,
    pub(crate) is_prosody: bool,
    pub(crate) src_idx: usize,
    pub(crate) group_id: u32,
    pub(crate) group_span: (usize, usize),
    pub(crate) sub_span: Option<(usize, usize)>,
    pub(crate) tag_id: u8,
    pub(crate) rating: u8,
}

/// Maps one spoken token's onset byte offset in an emitted IPA phoneme string back to its
/// half-open byte range `[byte_start, byte_end)` in the input text passed to the frontend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WordByteAnchor {
    /// Byte offset in `phonemes` where this token's first acoustic phone begins.
    pub phoneme_byte: usize,
    /// Inclusive start byte offset in the frontend input text.
    pub byte_start: usize,
    /// Exclusive end byte offset in the frontend input text.
    pub byte_end: usize,
}

/// Request-scoped bounded FIFO cache for neural G2P spellings.
///
/// Callers create a fresh `G2pCache` per synthesis request and drop it when the request ends
/// (including on error or cancellation), allowing repeated OOV words to hit cache within one
/// utterance/document while retaining zero user text across requests.
#[derive(Default)]
pub struct G2pCache {
    entries: VecDeque<(String, String)>,
}

impl Debug for G2pCache {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("G2pCache")
            .field("entries_len", &self.entries.len())
            .finish()
    }
}

impl G2pCache {
    /// Creates an empty request-scoped G2P cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, key: &str) -> bool {
        self.entries.iter().any(|(k, _)| k == key)
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn insert(&mut self, key: String, value: String) {
        if self.entries.iter().any(|(k, _)| k == &key) {
            return;
        }
        if self.entries.len() >= MAX_G2P_CACHE_ENTRIES {
            self.entries.pop_front();
        }
        self.entries.push_back((key, value));
    }
}

/// Pronounces a full sequence of annotated `SpokenItem`s right-to-left (for vowel-linking weak
/// forms) and returns `(pronounced_items, hit_g2p_budget_limit)` in forward order.
pub(crate) fn pronounce_items(
    items: &[SpokenItem],
    lexicon: &PackedLexicon,
    g2p: &mut GraphemeToPhoneme,
    cache: &mut G2pCache,
) -> (Vec<PronouncedItem>, bool) {
    // Charge G2P budget in deterministic forward source order BEFORE cache lookup so cache warmth
    // never changes which OOV words receive neural G2P vs letter-spelling fallback.
    // G2P v2 executes any eligible word up to 64 chars in 1 pass.
    let mut g2p_eligible = vec![false; items.len()];
    let mut g2p_budget_used = 0_usize;
    let mut hit_g2p_limit = false;
    for (idx, item) in items.iter().enumerate() {
        if item.mode == PronounceMode::Lexical && needs_g2p(item, lexicon, MAX_G2P_WORD_CHARS) {
            if g2p_budget_used < MAX_G2P_CALLS_PER_WINDOW {
                g2p_eligible[idx] = true;
                g2p_budget_used += 1;
            } else {
                hit_g2p_limit = true;
            }
        }
    }

    let mut out = vec![
        PronouncedItem {
            phonemes: String::new(),
            join: JoinMode::Space,
            is_prosody: false,
            src_idx: 0,
            group_id: 0,
            group_span: (0, 0),
            sub_span: None,
            tag_id: 22,
            rating: 4,
        };
        items.len()
    ];

    let mut future_vowel: Option<bool> = None;

    for idx in (0..items.len()).rev() {
        let item = &items[idx];
        let (phonemes, rating, is_prosody) = match item.mode {
            PronounceMode::Prosody(ch) => {
                future_vowel = None;
                (ch.to_string(), 4, true)
            }
            PronounceMode::Owned(ipa) => {
                let norm = normalize_phonemes(ipa);
                if let Some(v) = starts_with_vowel(&norm) {
                    future_vowel = Some(v);
                }
                (norm, 4, false)
            }
            PronounceMode::Spell => {
                let mut sp = spell_letters(&item.text, lexicon);
                if item.spell_plural
                    && let Some(p) = plural_allomorph(&sp)
                {
                    sp = p;
                }
                let norm = normalize_phonemes(&sp);
                if let Some(v) = starts_with_vowel(&norm) {
                    future_vowel = Some(v);
                }
                (norm, 3, false)
            }
            PronounceMode::Lexical => {
                let (raw, r) =
                    resolve_lexical(item, future_vowel, lexicon, g2p, cache, g2p_eligible[idx]);
                let norm = normalize_phonemes(&raw);
                if let Some(v) = starts_with_vowel(&norm) {
                    future_vowel = Some(v);
                }
                (norm, r, false)
            }
        };
        out[idx] = PronouncedItem {
            phonemes,
            join: item.join,
            is_prosody,
            src_idx: item.src_idx,
            group_id: item.group_id,
            group_span: item.group_span,
            sub_span: item.sub_span,
            tag_id: item.tag_id,
            rating,
        };
    }

    // Apply balanced stress demotion on bound lexical compounds (e.g. `well-merited`, `hiding-place`).
    balance_compound_groups(items, &mut out);

    (out, hit_g2p_limit)
}

/// A function word read in isolation needs a stress nucleus, even when the
/// lexicon's connected-speech form has no stress marker at all.
pub(crate) fn stress_isolated_word(items: &mut [PronouncedItem]) {
    let mut words = items
        .iter_mut()
        .filter(|it| !it.is_prosody && !it.phonemes.is_empty());
    if let Some(word) = words.next()
        && words.next().is_none()
        && !word.phonemes.contains(PRIMARY_STRESS)
    {
        word.phonemes = apply_stress(&word.phonemes, Some(2.0));
    }
}

/// Assembles pronounced items into a final IPA string strictly within `PHONE_SYMBOLS` and `max_bytes`.
#[cfg(test)]
pub(crate) fn assemble_phonemes(pronounced: &[PronouncedItem], max_bytes: usize) -> String {
    assemble_phonemes_tracked(pronounced, max_bytes, None, None).0
}

/// Assembles pronounced items into a final IPA string strictly within `PHONE_SYMBOLS` and
/// `max_bytes`, returning `(phonemes, per_chunk_traces, anchors, truncated)` from the exact same
/// capped stream so token traces and range anchors never diverge from the utterance.
#[allow(clippy::too_many_lines, clippy::type_complexity)]
pub(crate) fn assemble_phonemes_tracked(
    pronounced: &[PronouncedItem],
    max_bytes: usize,
    chunk_count: Option<usize>,
    anchor_chunks: Option<&[super::normalize::SourceChunk]>,
) -> (String, Vec<(String, String)>, Vec<WordByteAnchor>, bool) {
    let mut out = String::with_capacity(pronounced.len().saturating_mul(8).min(max_bytes));
    let mut per_chunk =
        chunk_count.map_or_else(Vec::new, |n| vec![(String::new(), String::new()); n]);
    let mut anchors: Vec<WordByteAnchor> = Vec::new();
    let mut prev_audible = false;
    let mut prev_dash = false;
    let mut last_emitted_chunk: Option<usize> = None;
    let mut truncated = false;

    // Precompute per-item effective source byte range when anchors are requested:
    // if a contiguous `group_id` emits non-prosody items with non-decreasing `src_idx` in bounds,
    // each item anchors to its own chunk (`Nov.` / `24,` / `2026`); if reordered (e.g. `USD 5` ->
    // "five dollars"), the whole group anchors once to `group_span`.
    let item_anchor_spans: Vec<(usize, usize)> = if let Some(chunks) = anchor_chunks {
        let mut spans = vec![(0_usize, 0_usize); pronounced.len()];
        let mut g_start = 0;
        while g_start < pronounced.len() {
            let gid = pronounced[g_start].group_id;
            let mut g_end = g_start + 1;
            while g_end < pronounced.len() && pronounced[g_end].group_id == gid {
                g_end += 1;
            }
            let mut monotonic = true;
            let mut prev_src: Option<usize> = None;
            for item in &pronounced[g_start..g_end] {
                if item.is_prosody {
                    continue;
                }
                if item.src_idx >= chunks.len() || prev_src.is_some_and(|p| item.src_idx < p) {
                    monotonic = false;
                    break;
                }
                prev_src = Some(item.src_idx);
            }
            for idx in g_start..g_end {
                let item = &pronounced[idx];
                spans[idx] = if monotonic {
                    if let Some(sub) = item.sub_span {
                        sub
                    } else if item.src_idx < chunks.len() {
                        (
                            chunks[item.src_idx].orig_start,
                            chunks[item.src_idx].orig_end,
                        )
                    } else {
                        item.group_span
                    }
                } else {
                    item.group_span
                };
            }
            g_start = g_end;
        }
        spans
    } else {
        Vec::new()
    };
    let mut last_anchor_span: Option<(usize, usize)> = None;

    for (item_idx, item) in pronounced.iter().enumerate() {
        if item.phonemes.is_empty() {
            continue;
        }
        if out.len() >= max_bytes {
            truncated = true;
            break;
        }
        if item.is_prosody {
            if item.phonemes == "—" {
                let need_space = prev_audible && !out.ends_with(' ');
                if out.len() + usize::from(need_space) + '—'.len_utf8() > max_bytes {
                    truncated = true;
                    break;
                }
                if need_space {
                    out.push(' ');
                    if let Some(prev_ci) = last_emitted_chunk
                        && prev_ci != item.src_idx
                        && let Some(slot) = per_chunk.get_mut(prev_ci)
                    {
                        slot.1.push(' ');
                    } else if let Some(slot) = per_chunk.get_mut(item.src_idx) {
                        slot.0.push(' ');
                    }
                }
                out.push('—');
                if let Some(slot) = per_chunk.get_mut(item.src_idx) {
                    slot.0.push('—');
                }
                last_emitted_chunk = Some(item.src_idx);
                prev_audible = true;
                prev_dash = true;
            } else {
                // Attach punctuation directly to the preceding token while respecting `max_bytes`.
                let mut wrote_any = false;
                for ch in item.phonemes.chars() {
                    if !is_valid_phone_char(ch) {
                        continue;
                    }
                    if out.len() + ch.len_utf8() > max_bytes {
                        return (out, per_chunk, anchors, true);
                    }
                    out.push(ch);
                    if let Some(slot) = per_chunk.get_mut(item.src_idx) {
                        slot.0.push(ch);
                    }
                    wrote_any = true;
                }
                if wrote_any {
                    last_emitted_chunk = Some(item.src_idx);
                    prev_audible = true;
                    prev_dash = false;
                }
            }
            continue;
        }
        if prev_audible && (item.join == JoinMode::Space || prev_dash) && !out.ends_with(' ') {
            // Ensure space + at least the first valid char of this item fits before writing the space.
            let first_char_len = item
                .phonemes
                .chars()
                .find(|&c| is_valid_phone_char(c))
                .map_or(0, char::len_utf8);
            if first_char_len == 0 {
                continue;
            }
            if out.len() + 1 + first_char_len > max_bytes {
                truncated = true;
                break;
            }
            out.push(' ');
            if let Some(prev_ci) = last_emitted_chunk
                && prev_ci != item.src_idx
                && let Some(slot) = per_chunk.get_mut(prev_ci)
            {
                slot.1.push(' ');
            } else if let Some(slot) = per_chunk.get_mut(item.src_idx) {
                slot.0.push(' ');
            }
        }
        let mut wrote_any = false;
        let item_start_byte = out.len();
        for ch in item.phonemes.chars() {
            if !is_valid_phone_char(ch) {
                continue;
            }
            if out.len() + ch.len_utf8() > max_bytes {
                if wrote_any
                    && let Some(&(byte_start, byte_end)) = item_anchor_spans.get(item_idx)
                    && byte_start < byte_end
                    && last_anchor_span != Some((byte_start, byte_end))
                    && last_anchor_span.is_none_or(|(prev_s, _)| byte_start >= prev_s)
                {
                    anchors.push(WordByteAnchor {
                        phoneme_byte: item_start_byte,
                        byte_start,
                        byte_end,
                    });
                }
                return (out, per_chunk, anchors, true);
            }
            out.push(ch);
            if let Some(slot) = per_chunk.get_mut(item.src_idx) {
                slot.0.push(ch);
            }
            wrote_any = true;
        }
        if wrote_any {
            if let Some(&(byte_start, byte_end)) = item_anchor_spans.get(item_idx)
                && byte_start < byte_end
                && last_anchor_span != Some((byte_start, byte_end))
                && last_anchor_span.is_none_or(|(prev_s, _)| byte_start >= prev_s)
            {
                anchors.push(WordByteAnchor {
                    phoneme_byte: item_start_byte,
                    byte_start,
                    byte_end,
                });
                last_anchor_span = Some((byte_start, byte_end));
            }
            last_emitted_chunk = Some(item.src_idx);
            prev_audible = true;
            prev_dash = false;
        }
    }
    (out, per_chunk, anchors, truncated)
}

/// Normalizes lexicon/G2P phones to the acoustic model's accepted symbol subset.
pub(crate) fn normalize_phonemes(phonemes: &str) -> String {
    let mut normalized = String::with_capacity(phonemes.len());
    let mut chars = phonemes.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            'ɾ' => normalized.push('T'),
            // A bare tn can stretch into a long unvoiced stop in words like “button”.
            'ʔ' if chars.peek() == Some(&'n') => normalized.push_str("tᵊ"),
            'ʔ' => normalized.push('t'),
            _ => normalized.push(ch),
        }
    }
    normalized
}

/// Reports whether a character belongs to the acoustic model's `PHONE_SYMBOLS` table.
#[must_use]
pub(crate) fn is_valid_phone_char(c: char) -> bool {
    PHONE_SYMBOLS.contains(c)
}

/// Returns whether a lexical item will fall through to neural G2P.
fn needs_g2p(item: &SpokenItem, lexicon: &PackedLexicon, max_g2p_chars: usize) -> bool {
    let lower = item.text.to_ascii_lowercase();
    if is_special_function_word(&lower) || owned_ipa(&lower).is_some() {
        return false;
    }
    if lookup_case_variants(&item.text, &lower, lexicon).is_some() {
        return false;
    }
    if resolve_morphology(&lower, lexicon).is_some() {
        return false;
    }
    if resolve_prefixed(&lower, lexicon).is_some() {
        return false;
    }
    if item.text == lower && resolve_closed_compound(&lower, lexicon).is_some() {
        return false;
    }
    is_g2p_eligible_word(&lower, max_g2p_chars)
}

fn is_special_function_word(lower: &str) -> bool {
    matches!(
        lower,
        "a" | "an" | "the" | "to" | "in" | "by" | "i" | "am" | "ragged" | "close" | "lead" | "bass"
    )
}

fn is_g2p_eligible_word(lower: &str, max_g2p_chars: usize) -> bool {
    let len = lower.len();
    (2..=max_g2p_chars).contains(&len)
        && lower.bytes().all(|b| b.is_ascii_lowercase() || b == b'\'')
        && lower.bytes().any(|b| b.is_ascii_lowercase())
}

fn resolve_lexical(
    item: &SpokenItem,
    future_vowel: Option<bool>,
    lexicon: &PackedLexicon,
    g2p: &mut GraphemeToPhoneme,
    cache: &mut G2pCache,
    allow_g2p: bool,
) -> (String, u8) {
    let lower = item.text.to_ascii_lowercase();
    let tag = runevox_model::text_frontend::POS_OUTCOMES
        .get(usize::from(item.tag_id))
        .copied()
        .unwrap_or("NOUN");

    // 1. Contextual function words & special homographs
    if let Some(p) = resolve_function_or_special(item, &lower, tag, future_vowel, lexicon) {
        return (p, 4);
    }

    // 2. Curated owned IPA overrides
    if let Some(ipa) = owned_ipa(&lower) {
        return (ipa.to_owned(), 4);
    }

    // 3. Direct & canonical-case lexicon lookup
    if let Some(val) = lookup_case_variants(&item.text, &lower, lexicon) {
        let selected = select_lexicon_option(val, tag, item.role, future_vowel);
        if let Some(raw) = selected {
            let stressed = apply_stress(&raw, item.case_stress);
            return (stressed, 4);
        }
        // Explicit `None` MAP entry (e.g. `AM` with NOUN role) -> spell letters.
        return (spell_letters(&item.text, lexicon), 3);
    }

    // 4. Productive English morphology (-s/'s/-es/-ies, -ed, -ing, -ly, -er, -est, -ness)
    if let Some(morph) = resolve_morphology(&lower, lexicon) {
        return (apply_stress(&morph, item.case_stress), 3);
    }

    // 5. Productive English prefix decomposition (e.g. `reinitialized`, `deobfuscated`, `overprovisioning`)
    if let Some(prefixed) = resolve_prefixed(&lower, lexicon) {
        return (apply_stress(&prefixed, item.case_stress), 3);
    }

    // 6. Closed-compound split (lowercase non-proper words only, e.g. `roominghouse`)
    if item.text == lower
        && let Some(comp) = resolve_closed_compound(&lower, lexicon)
    {
        return (comp, 3);
    }

    // 7. Gated neural G2P v2 fallback with request-scoped FIFO cache.
    if allow_g2p && is_g2p_eligible_word(&lower, MAX_G2P_WORD_CHARS) {
        let g2p_key = lower.as_str();
        if let Some(cached) = cache.get(g2p_key) {
            return (cached.to_owned(), 1);
        }
        if let Ok(predicted) = g2p.phonemize(g2p_key)
            && !predicted.is_empty()
        {
            cache.insert(g2p_key.to_owned(), predicted.clone());
            return (predicted, 1);
        }
    }

    // 7. Letter-spelling fallback for alphabetic tokens, else UNKNOWN_PHONEMES
    if item.text.bytes().any(|b| b.is_ascii_alphabetic()) {
        return (spell_letters(&item.text, lexicon), 3);
    }
    (UNKNOWN_PHONEMES.to_owned(), 3)
}

fn resolve_function_or_special(
    item: &SpokenItem,
    lower: &str,
    tag: &str,
    future_vowel: Option<bool>,
    lexicon: &PackedLexicon,
) -> Option<String> {
    match lower {
        "a" => {
            let letter = item.role == Some(HomographRole::LetterName);
            Some(if letter { "ˈA" } else { "ɐ" }.to_owned())
        }
        "an" => Some("ɐn".to_owned()),
        "the" => Some(
            if future_vowel == Some(true) {
                "ði"
            } else {
                "ðə"
            }
            .to_owned(),
        ),
        "to" => Some(
            match future_vowel {
                None => "tu",
                Some(true) => "tʊ",
                Some(false) => "tə",
            }
            .to_owned(),
        ),
        "i" => Some("ˌI".to_owned()),
        "am" => {
            if item.role == Some(HomographRole::SpellLetters) {
                return Some(spell_letters("AM", lexicon));
            }
            if future_vowel.is_none() || item.case_stress.is_some() {
                Some("æm".to_owned())
            } else {
                Some("ɐm".to_owned())
            }
        }
        "in" => {
            let strong = future_vowel.is_none()
                || item.role == Some(HomographRole::StrongForm)
                || !matches!(tag, "ADP" | "SCONJ");
            Some(if strong { "ˈɪn" } else { "ɪn" }.to_owned())
        }
        "by" if tag == "ADV" => Some("bˈI".to_owned()),
        "ragged" => {
            let ipa = if item.role == Some(HomographRole::Verb) {
                "ɹˈæɡd"
            } else {
                "ɹˈæɡɪd"
            };
            Some(apply_stress(ipa, item.case_stress))
        }
        "close" => {
            let ipa = match item.role {
                Some(HomographRole::Adjective) => "klˈOs",
                Some(HomographRole::Verb | HomographRole::Noun) => "klˈOz",
                _ => return None,
            };
            Some(apply_stress(ipa, item.case_stress))
        }
        "lead" if item.role == Some(HomographRole::LeadMetal) => {
            Some(apply_stress("lˈɛd", item.case_stress))
        }
        "bass" if item.role == Some(HomographRole::BassMusic) => {
            Some(apply_stress("bˈAs", item.case_stress))
        }
        _ => None,
    }
}

/// Looks up exact spelling, lowercase, Titlecase, and UPPERCASE in `PackedLexicon` using a
/// stack buffer to avoid heap allocation on the hot path.
fn lookup_case_variants<'a>(
    exact: &str,
    lower: &str,
    lexicon: &'a PackedLexicon,
) -> Option<LexiconValue<'a>> {
    if let Some(v) = lexicon.get(exact) {
        return Some(v);
    }
    if lower != exact
        && let Some(v) = lexicon.get(lower)
    {
        return Some(v);
    }
    // Titlecase in stack buffer (lexicon max key is 45 bytes)
    if !lower.is_empty() && lower.len() <= 48 && lower.is_ascii() {
        let mut buf = [0_u8; 48];
        buf[..lower.len()].copy_from_slice(lower.as_bytes());
        buf[0] = buf[0].to_ascii_uppercase();
        if let Ok(title) = std::str::from_utf8(&buf[..lower.len()])
            && title != exact
            && let Some(v) = lexicon.get(title)
        {
            return Some(v);
        }
    }
    None
}

fn select_lexicon_option(
    value: LexiconValue<'_>,
    tag: &str,
    role: Option<HomographRole>,
    future_vowel: Option<bool>,
) -> Option<LexiconText> {
    match value {
        LexiconValue::String(s) => Some(s),
        LexiconValue::Map(options) => {
            let key = match role {
                Some(HomographRole::Verb) => Some("VERB"),
                Some(HomographRole::Noun) => Some("NOUN"),
                Some(HomographRole::Adjective) => Some("ADJ"),
                Some(HomographRole::PastTense | HomographRole::HabitualPast) => Some("VBD"),
                Some(HomographRole::Participle) => {
                    if options.get("VBN").is_some() {
                        Some("VBN")
                    } else {
                        Some("DEFAULT")
                    }
                }
                Some(HomographRole::PresentVerb) => Some("DEFAULT"),
                Some(HomographRole::Determiner) => {
                    if options.get("DT").is_some() {
                        Some("DT")
                    } else {
                        Some("DEFAULT")
                    }
                }
                Some(HomographRole::StrongForm) => Some("None"),
                Some(HomographRole::SpellLetters) => return None,
                _ => {
                    // Only override DEFAULT when there is a real phrase-final strong form or
                    // explicit non-fallback tag (never blindly apply fallback NOUN over DEFAULT!).
                    if future_vowel.is_none() && options.get("None").is_some() {
                        Some("None")
                    } else if tag == "DET" && options.get("DT").is_some() {
                        Some("DT")
                    } else {
                        Some("DEFAULT")
                    }
                }
            };
            if let Some(k) = key
                && let Some(entry) = options.get(k)
            {
                return entry;
            }
            options.get("DEFAULT").flatten()
        }
    }
}

/// Spells ASCII letters (and any attached digits) using `PackedLexicon`'s uppercase letter and
/// digit entries, with secondary stress on non-final letters and primary stress on the final item.
pub(crate) fn spell_letters(text: &str, lexicon: &PackedLexicon) -> String {
    const DIGIT_WORDS: [&str; 10] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    ];
    let mut phonemes = String::new();
    for ch in text.chars() {
        let lookup_key = if ch.is_ascii_alphabetic() {
            let upper = [ch.to_ascii_uppercase() as u8];
            std::str::from_utf8(&upper).unwrap_or("A").to_owned()
        } else if ch.is_ascii_digit() {
            DIGIT_WORDS[usize::from(ch as u8 - b'0')].to_owned()
        } else {
            continue;
        };
        let val = lexicon.get(&lookup_key).and_then(|v| match v {
            LexiconValue::String(s) => Some(s),
            LexiconValue::Map(m) => m.get("DEFAULT").flatten(),
        });
        if let Some(p) = val {
            phonemes.push_str(&p);
        }
    }
    if phonemes.is_empty() {
        return UNKNOWN_PHONEMES.to_owned();
    }
    let mut stressed = apply_stress(&phonemes, Some(0.0));
    if let Some(idx) = stressed.rfind(SECONDARY_STRESS) {
        stressed.replace_range(idx..idx + SECONDARY_STRESS.len_utf8(), "ˈ");
    }
    stressed
}

fn lexicon_default_ipa(word: &str, lexicon: &PackedLexicon) -> Option<String> {
    if let Some(ipa) = owned_ipa(word) {
        return Some(ipa.to_owned());
    }
    let val = lookup_case_variants(word, word, lexicon)?;
    match val {
        LexiconValue::String(s) => Some(s.as_str().to_owned()),
        LexiconValue::Map(m) => m.get("DEFAULT").flatten().map(|s| s.as_str().to_owned()),
    }
}

fn lexicon_verb_ipa(word: &str, lexicon: &PackedLexicon) -> Option<String> {
    if let Some(ipa) = owned_ipa(word) {
        return Some(ipa.to_owned());
    }
    let val = lookup_case_variants(word, word, lexicon)?;
    match val {
        LexiconValue::String(s) => Some(s.as_str().to_owned()),
        LexiconValue::Map(m) => m
            .get("VERB")
            .flatten()
            .or_else(|| m.get("DEFAULT").flatten())
            .map(|s| s.as_str().to_owned()),
    }
}

/// Resolves productive English inflections and derivational suffixes over `PackedLexicon`.
fn resolve_morphology(lower: &str, lexicon: &PackedLexicon) -> Option<String> {
    if !lower.is_ascii() {
        return None;
    }
    // 1. Plural / possessive (-s, -'s, -s', -es, -ies)
    if lower.len() >= 3 && lower.ends_with('\'') && lower.ends_with("s'") {
        let without_apos = &lower[..lower.len() - 1];
        if let Some(p) = lexicon_default_ipa(without_apos, lexicon)
            .or_else(|| resolve_plural_only(without_apos, lexicon))
        {
            return Some(p);
        }
    }
    if let Some(p) = resolve_plural_only(lower, lexicon) {
        return Some(p);
    }

    // 2. Past tense (-d, -ed, doubled consonant + -ed, -ied) — prefer VERB stem (`lived` -> `lˈɪvd`!)
    if lower.len() >= 4 && lower.ends_with('d') {
        if !lower.ends_with("dd")
            && let Some(stem) = lexicon_verb_ipa(&lower[..lower.len() - 1], lexicon)
        {
            return past_allomorph(&stem);
        }
        if lower.len() > 4 && lower.ends_with("ed") && !lower.ends_with("eed") {
            let base = &lower[..lower.len() - 2];
            if let Some(stem) = lexicon_verb_ipa(base, lexicon) {
                return past_allomorph(&stem);
            }
            if base.len() >= 3
                && ends_with_doubled_consonant(base)
                && let Some(stem) = lexicon_verb_ipa(&base[..base.len() - 1], lexicon)
            {
                return past_allomorph(&stem);
            }
        }
        if lower.len() > 4 && lower.ends_with("ied") {
            let cand = format!("{}y", &lower[..lower.len() - 3]);
            if let Some(stem) = lexicon_verb_ipa(&cand, lexicon) {
                return past_allomorph(&stem);
            }
        }
    }

    // 3. Progressive (-ing, silent-e restoration, doubled consonant) — prefer VERB stem!
    if lower.len() >= 5 && lower.ends_with("ing") {
        let base = &lower[..lower.len() - 3];
        if base.len() >= 3
            && let Some(stem) = lexicon_verb_ipa(base, lexicon)
        {
            return progressive_allomorph(&stem);
        }
        let with_e = format!("{base}e");
        if let Some(stem) = lexicon_verb_ipa(&with_e, lexicon) {
            return progressive_allomorph(&stem);
        }
        if base.len() >= 3
            && ends_with_doubled_consonant(base)
            && let Some(stem) = lexicon_verb_ipa(&base[..base.len() - 1], lexicon)
        {
            return progressive_allomorph(&stem);
        }
    }

    // 4. Productive -ly / -ness / -er / -est
    if lower.len() >= 5 && lower.ends_with("ly") {
        let base = &lower[..lower.len() - 2];
        if let Some(stem) = lexicon_default_ipa(base, lexicon) {
            return Some(format!("{stem}li"));
        }
    }
    if lower.len() >= 6 && lower.ends_with("ness") {
        let base = &lower[..lower.len() - 4];
        if let Some(stem) = lexicon_default_ipa(base, lexicon) {
            return Some(format!("{stem}nəs"));
        }
    }
    if lower.len() >= 5 && lower.ends_with("er") {
        let base = &lower[..lower.len() - 2];
        if base.len() >= 3
            && let Some(stem) = lexicon_default_ipa(base, lexicon)
        {
            return Some(format!("{stem}əɹ"));
        }
    }
    if lower.len() >= 6 && lower.ends_with("est") {
        let base = &lower[..lower.len() - 3];
        if base.len() >= 3
            && let Some(stem) = lexicon_default_ipa(base, lexicon)
        {
            return Some(format!("{stem}əst"));
        }
    }

    None
}

fn resolve_plural_only(lower: &str, lexicon: &PackedLexicon) -> Option<String> {
    if !lower.is_ascii() || lower.len() < 3 || !lower.ends_with('s') {
        return None;
    }
    if let Some(base) = lower.strip_suffix("'s")
        && let Some(stem) = lexicon_default_ipa(base, lexicon)
    {
        return plural_allomorph(&stem);
    }
    if !lower.ends_with("ss") {
        let base = &lower[..lower.len() - 1];
        if base.len() >= 3
            && let Some(stem) = lexicon_default_ipa(base, lexicon)
        {
            return plural_allomorph(&stem);
        }
    }
    if lower.len() > 4 && lower.ends_with("es") && !lower.ends_with("ies") {
        let base = &lower[..lower.len() - 2];
        if let Some(stem) = lexicon_default_ipa(base, lexicon) {
            return plural_allomorph(&stem);
        }
    }
    if lower.len() > 4 && lower.ends_with("ies") {
        let cand = format!("{}y", &lower[..lower.len() - 3]);
        if let Some(stem) = lexicon_default_ipa(&cand, lexicon) {
            return plural_allomorph(&stem);
        }
    }
    None
}

/// Resolves productive English prefixes combined with a lexicon or inflected stem (e.g.
/// `reinitialized` -> `re-` + `initialized`, `deobfuscated` -> `de-` + `obfuscated`,
/// `overprovisioning` -> `over-` + `provisioning`), keeping stems >= 4 ASCII letters so
/// short non-prefixed words never split spuriously.
fn resolve_prefixed(lower: &str, lexicon: &PackedLexicon) -> Option<String> {
    const PREFIXES: &[(&str, &str)] = &[
        ("pseudo", "sˌudO"),
        ("inter", "ˌɪntəɹ"),
        ("macro", "mˌækɹO"),
        ("micro", "mˌIkɹO"),
        ("multi", "mˌʌlti"),
        ("super", "sˌupəɹ"),
        ("trans", "tɹˌænz"),
        ("ultra", "ˌʌltɹə"),
        ("under", "ˌʌndəɹ"),
        ("cyber", "sˌIbəɹ"),
        ("anti", "ˌænti"),
        ("auto", "ˌɔTO"),
        ("over", "ˌOvəɹ"),
        ("post", "pˌOst"),
        ("semi", "sˌɛmi"),
        ("tele", "tˌɛlə"),
        ("bio", "bˌIO"),
        ("dis", "dˌɪs"),
        ("mis", "mˌɪs"),
        ("non", "nˌɑn"),
        ("out", "ˌWt"),
        ("pre", "pɹˌi"),
        ("sub", "sˌʌb"),
        ("de", "dˌi"),
        ("re", "ɹˌi"),
        ("un", "ˌʌn"),
    ];
    if lower.len() < 6 || lower.len() > 36 || !lower.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    for &(prefix, prefix_ipa) in PREFIXES {
        let Some(stem) = lower.strip_prefix(prefix) else {
            continue;
        };
        if stem.len() < 4 {
            continue;
        }
        if let Some(stem_ipa) =
            lexicon_default_ipa(stem, lexicon).or_else(|| resolve_morphology(stem, lexicon))
        {
            return Some(format!("{prefix_ipa}{stem_ipa}"));
        }
    }
    None
}

/// Splits a closed English compound (e.g. `roominghouse` -> `rooming` + `house`) when both halves
/// (`>= 4` chars) resolve via lexicon or progressive morphology, demoting the second part's stress.
fn resolve_closed_compound(lower: &str, lexicon: &PackedLexicon) -> Option<String> {
    if lower.len() < 8 || lower.len() > 32 || !lower.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    for split in 4..=(lower.len() - 4) {
        let left = &lower[..split];
        let right = &lower[split..];
        let Some(rp) = lexicon_default_ipa(right, lexicon) else {
            continue;
        };
        let lp = lexicon_default_ipa(left, lexicon).or_else(|| {
            if left.ends_with("ing") && left.len() >= 6 {
                resolve_morphology(left, lexicon)
            } else {
                None
            }
        });
        let Some(lp) = lp else {
            continue;
        };
        let rp_demoted = apply_stress(&rp, Some(-0.5));
        return Some(format!("{lp}{rp_demoted}"));
    }
    None
}

fn ends_with_doubled_consonant(word: &str) -> bool {
    let bytes = word.as_bytes();
    if bytes.len() < 2 {
        return false;
    }
    let last = bytes[bytes.len() - 1];
    last == bytes[bytes.len() - 2] && DOUBLED_ING_CONSONANTS.contains(char::from(last))
}

/// Appends the productive US English plural/possessive allomorph (`-s`, `-ᵻz`, `-z`).
pub(crate) fn plural_allomorph(stem: &str) -> Option<String> {
    let last = stem.chars().last()?;
    if UNVOICED_S_ENDINGS.contains(last) {
        Some(format!("{stem}s"))
    } else if SYLLABIC_S_ENDINGS.contains(last) {
        Some(format!("{stem}ᵻz"))
    } else {
        Some(format!("{stem}z"))
    }
}

fn past_allomorph(stem: &str) -> Option<String> {
    let last = stem.chars().last()?;
    if UNVOICED_ED_ENDINGS.contains(last) {
        return Some(format!("{stem}t"));
    }
    if last == 'd' {
        return Some(format!("{stem}ᵻd"));
    }
    if last != 't' {
        return Some(format!("{stem}d"));
    }
    let chars: Vec<char> = stem.chars().collect();
    if chars.len() >= 2 && US_TAUS.contains(chars[chars.len() - 2]) {
        let prefix: String = chars[..chars.len() - 1].iter().collect();
        return Some(format!("{prefix}ɾᵻd"));
    }
    Some(format!("{stem}ᵻd"))
}

fn progressive_allomorph(stem: &str) -> Option<String> {
    let chars: Vec<char> = stem.chars().collect();
    let last = *chars.last()?;
    if chars.len() >= 2 && last == 't' && US_TAUS.contains(chars[chars.len() - 2]) {
        let prefix: String = chars[..chars.len() - 1].iter().collect();
        return Some(format!("{prefix}ɾɪŋ"));
    }
    Some(format!("{stem}ɪŋ"))
}

/// Applies Misaki/Stage-2 stress modification rules cleanly.
#[allow(clippy::float_cmp)]
pub(crate) fn apply_stress(phonemes: &str, stress: Option<f64>) -> String {
    let Some(stress) = stress else {
        return phonemes.to_owned();
    };
    if stress < -1.0 {
        return phonemes
            .chars()
            .filter(|c| !matches!(*c, PRIMARY_STRESS | SECONDARY_STRESS))
            .collect();
    }
    if stress == -1.0 || (matches!(stress, 0.0 | -0.5) && phonemes.contains(PRIMARY_STRESS)) {
        return phonemes
            .replace(SECONDARY_STRESS, "")
            .replace(PRIMARY_STRESS, "ˌ");
    }
    if matches!(stress, 0.0 | 0.5 | 1.0) && !contains_stress(phonemes) {
        if !phonemes.chars().any(|c| VOWELS.contains(c)) {
            return phonemes.to_owned();
        }
        return restress(phonemes, SECONDARY_STRESS);
    }
    if stress >= 1.0 && !phonemes.contains(PRIMARY_STRESS) && phonemes.contains(SECONDARY_STRESS) {
        return phonemes.replace(SECONDARY_STRESS, "ˈ");
    }
    if stress > 1.0 && !contains_stress(phonemes) {
        if !phonemes.chars().any(|c| VOWELS.contains(c)) {
            return phonemes.to_owned();
        }
        return restress(phonemes, PRIMARY_STRESS);
    }
    phonemes.to_owned()
}

fn contains_stress(phonemes: &str) -> bool {
    phonemes.contains(PRIMARY_STRESS) || phonemes.contains(SECONDARY_STRESS)
}

fn restress(phonemes: &str, stress: char) -> String {
    let mut result = String::with_capacity(phonemes.len() + stress.len_utf8());
    let mut pending = Some(stress);
    for c in phonemes.chars() {
        if matches!(c, PRIMARY_STRESS | SECONDARY_STRESS) {
            pending = Some(c);
            continue;
        }
        if VOWELS.contains(c)
            && let Some(s) = pending.take()
        {
            result.push(s);
        }
        result.push(c);
    }
    result
}

fn starts_with_vowel(phonemes: &str) -> Option<bool> {
    for c in phonemes.chars() {
        if matches!(c, PRIMARY_STRESS | SECONDARY_STRESS) {
            continue;
        }
        return Some(VOWELS.contains(c));
    }
    None
}

fn stress_weight(phonemes: &str) -> usize {
    phonemes
        .chars()
        .map(|c| if DIPHTHONGS.contains(c) { 2 } else { 1 })
        .sum()
}

/// Balances primary/secondary stress across bound hyphenated compound groups (e.g., `well-merited`
/// demotes the lighter first element, `hiding-place` demotes the lighter second element).
fn balance_compound_groups(items: &[SpokenItem], out: &mut [PronouncedItem]) {
    let mut i = 0;
    while i < items.len() {
        let Some(gid) = items[i].compound_group else {
            i += 1;
            continue;
        };
        let start = i;
        while i < items.len() && items[i].compound_group == Some(gid) {
            i += 1;
        }
        let end = i;
        if end - start != 2 {
            continue;
        }
        let w0 = stress_weight(&out[start].phonemes);
        let w1 = stress_weight(&out[start + 1].phonemes);
        if out[start].phonemes.contains(PRIMARY_STRESS)
            && out[start + 1].phonemes.contains(PRIMARY_STRESS)
        {
            if w0 < w1 {
                out[start].phonemes = apply_stress(&out[start].phonemes, Some(-0.5));
            } else {
                out[start + 1].phonemes = apply_stress(&out[start + 1].phonemes, Some(-0.5));
            }
        }
    }
}
