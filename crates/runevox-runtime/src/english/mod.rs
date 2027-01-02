//! Clean-slate linear-time English TTS frontend:
//! Semiotic Text Normalization -> Contextual Homograph Disambiguation -> `PackedLexicon` & G2P -> IPA.

pub(crate) mod chars;
mod disambiguate;
mod normalize;
mod pronounce;
pub(crate) mod tables;

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use runevox_model::text_frontend::POS_OUTCOMES;

use crate::{G2pError, GraphemeToPhoneme, TextFrontend, TextFrontendError};

use self::disambiguate::disambiguate;
use self::normalize::normalize_window;
pub use self::pronounce::{G2pCache, WordByteAnchor};
use self::pronounce::{PronouncedItem, assemble_phonemes_tracked, pronounce_items};

/// Hard cap on input bytes processed per window to bound worst-case latency and memory.
const MAX_WINDOW_BYTES: usize = 2_048;
/// Hard cap on total input bytes accepted by a single `phonemize` call.
const MAX_INPUT_BYTES: usize = 65_536;
/// Hard cap on emitted phoneme bytes per window.
const MAX_WINDOW_PHONES: usize = 8_192;
/// Hard cap on total emitted phoneme bytes per call.
const MAX_TOTAL_PHONES: usize = 65_536;

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputKind {
    Original,
    Prestripped,
    Fragment,
}

/// How to interpret slash dates when both leading fields could be the month.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SlashDateOrder {
    /// Read `03/04/2026` as March fourth.
    #[default]
    MonthFirst,
    /// Read `03/04/2026` as April third.
    DayFirst,
}

/// Owns all English text-frontend resources from arbitrary UTF-8 text through acoustic phone IDs.
///
/// Retains no cross-request G2P cache state; callers that span multiple phrases within a single
/// synthesis request can pass a request-scoped [`G2pCache`] via
/// [`EnglishFrontend::phonemize_with_cache`].
pub struct EnglishFrontend {
    text: TextFrontend,
    g2p: GraphemeToPhoneme,
    slash_date_order: SlashDateOrder,
}

impl EnglishFrontend {
    /// Loads a standalone `GOSLEX2\0` pronunciation dictionary and neural G2P fallback archive.
    ///
    /// # Errors
    ///
    /// Returns an error when either binary asset is invalid.
    pub fn from_lexicon_bytes(lexicon: &[u8], g2p: &[u8]) -> Result<Self, EnglishFrontendError> {
        Ok(Self {
            text: TextFrontend::from_lexicon_bytes(lexicon)
                .map_err(EnglishFrontendError::from_error)?,
            g2p: GraphemeToPhoneme::from_bytes(g2p).map_err(EnglishFrontendError::from_error)?,
            slash_date_order: SlashDateOrder::default(),
        })
    }

    /// Sequentially loads the owned lexicon and G2P archive so the lexicon is moved without
    /// cloning and the raw G2P buffer is dropped immediately after unpacking.
    ///
    /// # Errors
    ///
    /// Returns loader errors or rejects malformed lexicon or G2P assets.
    pub fn from_loaders<E: Error>(
        load_lexicon: impl FnOnce() -> Result<Vec<u8>, E>,
        load_g2p: impl FnOnce() -> Result<Vec<u8>, E>,
    ) -> Result<Self, EnglishFrontendError> {
        let text = {
            let lexicon = load_lexicon().map_err(EnglishFrontendError::from_error)?;
            TextFrontend::from_owned_lexicon_bytes(lexicon)
                .map_err(EnglishFrontendError::from_error)?
        };
        let g2p = {
            let g2p_bytes = load_g2p().map_err(EnglishFrontendError::from_error)?;
            GraphemeToPhoneme::from_bytes(&g2p_bytes).map_err(EnglishFrontendError::from_error)?
        };
        Ok(Self {
            text,
            g2p,
            slash_date_order: SlashDateOrder::default(),
        })
    }

    /// Sets the preference for ambiguous slash dates. Unambiguous dates keep their meaning.
    pub const fn set_slash_date_order(&mut self, order: SlashDateOrder) {
        self.slash_date_order = order;
    }

    #[cfg(test)]
    pub(crate) fn g2p_invocations(&self) -> usize {
        self.g2p.invocations()
    }

    /// Converts arbitrary UTF-8 English text to acoustic-model IPA phoneme characters using a
    /// fresh request-local [`G2pCache`] that is dropped before returning.
    ///
    /// # Errors
    ///
    /// Returns an error when the input exceeds hard safety limits or neural G2P fails fatally.
    pub fn phonemize(&mut self, text: &str) -> Result<String, EnglishFrontendError> {
        let mut g2p_cache = G2pCache::new();
        self.phonemize_with_cache(text, &mut g2p_cache)
    }

    /// Converts arbitrary UTF-8 English text to acoustic-model IPA phoneme characters while
    /// reusing a caller-owned, request-scoped [`G2pCache`] across multiple phrases of the same
    /// synthesis request.
    ///
    /// # Errors
    ///
    /// Returns an error when the input exceeds hard safety limits or neural G2P fails fatally.
    pub fn phonemize_with_cache(
        &mut self,
        text: &str,
        g2p_cache: &mut G2pCache,
    ) -> Result<String, EnglishFrontendError> {
        Ok(self
            .run_windowed(text, false, false, InputKind::Original, None, g2p_cache)?
            .0)
    }

    /// Converts English text using a caller-owned request-scoped [`G2pCache`], also reporting
    /// whether any per-call safety budget (chunk length, spoken-item cap, G2P call budget, or
    /// phoneme byte cap) was reached so streaming callers can fall back to smaller spans.
    ///
    /// # Errors
    ///
    /// Returns an error when input bounds are exceeded or neural G2P fails.
    pub fn phonemize_checked_with_cache(
        &mut self,
        text: &str,
        g2p_cache: &mut G2pCache,
    ) -> Result<EnglishPhonemization, EnglishFrontendError> {
        let (phonemes, _, _, hit_limit) =
            self.run_windowed(text, false, false, InputKind::Original, None, g2p_cache)?;
        Ok(EnglishPhonemization {
            phonemes,
            hit_limit,
        })
    }

    /// Converts English text whose bounded markdown links have already been stripped once by
    /// [`crate::strip_markdown_links`], avoiding a second markdown-link pass that could alter
    /// adjacent literal brackets such as `[version][](https://example.org)(draft)`.
    ///
    /// # Errors
    ///
    /// Returns an error when input bounds are exceeded or neural G2P fails.
    pub fn phonemize_checked_prestripped_with_cache(
        &mut self,
        text: &str,
        g2p_cache: &mut G2pCache,
    ) -> Result<EnglishPhonemization, EnglishFrontendError> {
        let (phonemes, _, _, hit_limit) =
            self.run_windowed(text, false, false, InputKind::Prestripped, None, g2p_cache)?;
        Ok(EnglishPhonemization {
            phonemes,
            hit_limit,
        })
    }

    /// Converts prestripped English text using a request-scoped [`G2pCache`], returning the
    /// exact same phonemes and `hit_limit` flag as [`Self::phonemize_checked_prestripped_with_cache`]
    /// alongside monotone [`WordByteAnchor`]s mapping spoken token onsets back to byte ranges in
    /// the original source text (when `outer_link_map` is `Some((map, stripped_offset))`, each
    /// scalar is projected through `map` before tokenization so Markdown seams stay visible).
    ///
    /// # Errors
    ///
    /// Returns an error when input bounds are exceeded or neural G2P fails.
    pub fn phonemize_checked_aligned_prestripped_with_cache(
        &mut self,
        text: &str,
        g2p_cache: &mut G2pCache,
        outer_link_map: Option<(&crate::phrase_split::MarkdownLinkMap, usize)>,
    ) -> Result<AlignedPhonemization, EnglishFrontendError> {
        self.phonemize_aligned_piece(text, g2p_cache, outer_link_map, true)
    }

    /// As [`Self::phonemize_checked_aligned_prestripped_with_cache`], with utterance-level
    /// pronunciation rules disabled when the input is only part of a streaming request.
    ///
    /// # Errors
    ///
    /// Returns an error when input bounds are exceeded or neural G2P fails.
    pub fn phonemize_aligned_piece(
        &mut self,
        text: &str,
        g2p_cache: &mut G2pCache,
        outer_link_map: Option<(&crate::phrase_split::MarkdownLinkMap, usize)>,
        whole_utterance: bool,
    ) -> Result<AlignedPhonemization, EnglishFrontendError> {
        let kind = if whole_utterance {
            InputKind::Prestripped
        } else {
            InputKind::Fragment
        };
        let (phonemes, _, anchors, hit_limit) =
            self.run_windowed(text, false, true, kind, outer_link_map, g2p_cache)?;
        Ok(AlignedPhonemization {
            phonemes,
            hit_limit,
            anchors,
        })
    }

    /// Converts text and reports every source token resolved by neural G2P fallback.
    ///
    /// # Errors
    ///
    /// Returns an error when input bounds are exceeded or neural G2P fails.
    pub fn phonemize_with_trace(
        &mut self,
        text: &str,
    ) -> Result<EnglishPhonemizationTrace, EnglishFrontendError> {
        let trace = self.phonemize_with_token_trace(text)?;
        let fallbacks = trace
            .tokens
            .into_iter()
            .filter(|t| t.used_g2p_fallback)
            .map(|t| EnglishG2pFallback {
                text: t.text,
                tag_id: t.tag_id,
                phonemes: t.phonemes,
            })
            .collect();
        Ok(EnglishPhonemizationTrace {
            phonemes: trace.phonemes,
            fallbacks,
        })
    }

    /// Converts text and reports every resolved source-chunk boundary using a fresh request-local
    /// [`G2pCache`] that is dropped before returning.
    ///
    /// # Errors
    ///
    /// Returns an error when input bounds are exceeded or neural G2P fails.
    pub fn phonemize_with_token_trace(
        &mut self,
        text: &str,
    ) -> Result<EnglishTokenTrace, EnglishFrontendError> {
        let mut g2p_cache = G2pCache::new();
        let (phonemes, tokens, _, _) =
            self.run_windowed(text, true, false, InputKind::Original, None, &mut g2p_cache)?;
        Ok(EnglishTokenTrace { phonemes, tokens })
    }

    /// Converts arbitrary text directly to unpadded acoustic-model phone IDs.
    ///
    /// # Errors
    ///
    /// Returns an error when native phonemization fails.
    pub fn encode_phone_ids(&mut self, text: &str) -> Result<Vec<i64>, EnglishFrontendError> {
        let phonemes = self.phonemize(text)?;
        Ok(self.text.encode_phone_ids(&phonemes))
    }

    /// Converts arbitrary text into a reusable unpadded phone-ID buffer.
    ///
    /// # Errors
    ///
    /// Returns an error when native phonemization fails.
    pub fn encode_phone_ids_into(
        &mut self,
        text: &str,
        phone_ids: &mut Vec<i64>,
    ) -> Result<(), EnglishFrontendError> {
        phone_ids.clear();
        let phonemes = self.phonemize(text)?;
        self.text.encode_phone_ids_into(&phonemes, phone_ids);
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn run_windowed(
        &mut self,
        text: &str,
        collect_tokens: bool,
        collect_anchors: bool,
        kind: InputKind,
        outer_link_map: Option<(&crate::phrase_split::MarkdownLinkMap, usize)>,
        g2p_cache: &mut G2pCache,
    ) -> Result<(String, Vec<EnglishResolvedToken>, Vec<WordByteAnchor>, bool), EnglishFrontendError>
    {
        if text.len() > MAX_INPUT_BYTES {
            return Err(EnglishFrontendError::new(format!(
                "input length {} exceeds maximum {MAX_INPUT_BYTES} bytes",
                text.len()
            )));
        }
        let mut full_phonemes = String::new();
        let mut all_tokens: Vec<EnglishResolvedToken> = Vec::new();
        let mut all_anchors: Vec<WordByteAnchor> = Vec::new();
        let mut hit_limit = false;
        let mut offset = 0;

        while offset < text.len() && full_phonemes.len() < MAX_TOTAL_PHONES {
            let window_start = offset;
            let end = next_window_end(text, offset);
            let slice = &text[window_start..end];
            offset = end;

            let mut plan = normalize_window(
                slice,
                self.text.lexicon(),
                self.slash_date_order,
                kind == InputKind::Original,
                outer_link_map.map(|(map, base)| (map, base + window_start)),
            );
            hit_limit |= plan.hit_limit;
            if plan.items.is_empty() {
                continue;
            }
            disambiguate(&mut plan.items, self.text.lexicon());
            let whole = kind != InputKind::Fragment && slice.len() == text.len() && !plan.hit_limit;
            if whole {
                disambiguate::label_roles(&mut plan.items);
            }
            let (mut pronounced, hit_g2p_limit) =
                pronounce_items(&plan.items, self.text.lexicon(), &mut self.g2p, g2p_cache);
            if whole {
                pronounce::stress_isolated_word(&mut pronounced);
            }
            hit_limit |= hit_g2p_limit;
            let needs_space = !full_phonemes.is_empty() && !full_phonemes.ends_with(' ');
            let remaining = MAX_TOTAL_PHONES
                .saturating_sub(full_phonemes.len())
                .saturating_sub(usize::from(needs_space));
            if remaining == 0 {
                hit_limit = true;
                break;
            }
            let (window_phones, per_chunk, window_anchors, truncated) = assemble_phonemes_tracked(
                &pronounced,
                MAX_WINDOW_PHONES.min(remaining),
                collect_tokens.then_some(plan.chunks.len()),
                collect_anchors.then_some(plan.chunks.as_slice()),
            );
            hit_limit |= truncated;
            if !window_phones.is_empty() {
                if needs_space {
                    full_phonemes.push(' ');
                    if collect_tokens
                        && let Some(prev_tok) =
                            all_tokens.iter_mut().rev().find(|t| !t.phonemes.is_empty())
                    {
                        prev_tok.whitespace.push(' ');
                    }
                }
                let phone_base = full_phonemes.len();
                full_phonemes.push_str(&window_phones);
                if collect_anchors {
                    let anchor_base = if outer_link_map.is_some() {
                        0
                    } else {
                        window_start
                    };
                    for a in window_anchors {
                        all_anchors.push(WordByteAnchor {
                            phoneme_byte: phone_base + a.phoneme_byte,
                            byte_start: anchor_base + a.byte_start,
                            byte_end: anchor_base + a.byte_end,
                        });
                    }
                }
            }
            if collect_tokens {
                append_chunk_traces(&plan.chunks, &pronounced, per_chunk, &mut all_tokens);
            }
        }
        if offset < text.len() {
            hit_limit = true;
        }

        Ok((full_phonemes, all_tokens, all_anchors, hit_limit))
    }
}

fn next_window_end(text: &str, start: usize) -> usize {
    if text.len() - start <= MAX_WINDOW_BYTES {
        return text.len();
    }
    let hard = text.floor_char_boundary(start + MAX_WINDOW_BYTES);
    let window = &text[start..hard];
    // Prefer a newline or sentence-ending punctuation followed by whitespace outside markdown
    // links (never split mid-URL on a domain dot or inside `[label](url)`).
    let mut best_sent: Option<usize> = None;
    let mut best_ws: Option<usize> = None;
    let is_space = |ch: char| ch.is_whitespace() || ch == '\u{200B}';
    let mut link_protected_until = 0_usize;
    for (idx, ch) in window.char_indices() {
        let next_idx = idx + ch.len_utf8();
        if idx >= link_protected_until
            && ch == '['
            && let Some(link_end) = crate::phrase_split::find_markdown_link_end(text, start + idx)
        {
            link_protected_until = link_end.saturating_sub(start);
        }
        if idx < link_protected_until {
            continue;
        }
        if idx > 0 && is_space(ch) {
            best_ws = Some(next_idx);
        }
        if idx <= MAX_WINDOW_BYTES / 4 {
            continue;
        }
        if ch == '\n'
            || (matches!(ch, '.' | '!' | '?')
                && text[start + next_idx..]
                    .chars()
                    .next()
                    .is_some_and(is_space))
        {
            best_sent = Some(next_idx);
        }
    }
    if let Some(pos) = best_sent {
        return start + pos;
    }
    if let Some(pos) = best_ws {
        return start + pos;
    }
    hard
}

fn append_chunk_traces(
    chunks: &[normalize::SourceChunk],
    pronounced: &[PronouncedItem],
    per_chunk: Vec<(String, String)>,
    out: &mut Vec<EnglishResolvedToken>,
) {
    let mut meta: Vec<(Option<u8>, bool)> = vec![(None, false); chunks.len()];
    for item in pronounced {
        if let Some(slot) = meta.get_mut(item.src_idx) {
            if slot.0.is_none() {
                slot.0 = Some(item.tag_id);
            }
            if item.rating == 1 {
                slot.1 = true;
            }
        }
    }
    for ((chunk, (tag_id, used_g2p)), (phonemes, whitespace)) in
        chunks.iter().zip(meta).zip(per_chunk)
    {
        out.push(EnglishResolvedToken {
            text: chunk.text.clone(),
            tag_id: tag_id.unwrap_or(22),
            phonemes,
            whitespace,
            used_g2p_fallback: used_g2p,
        });
    }
}

/// Phonemization output accompanied by whether any per-call frontend safety cap was reached.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EnglishPhonemization {
    /// Complete acoustic-model phoneme string.
    pub phonemes: String,
    /// `true` when chunk truncation, spoken-item capping, neural G2P budget exhaustion, or
    /// phoneme byte capping triggered during this call.
    pub hit_limit: bool,
}

/// Phonemization output accompanied by budget-limit status and monotone source-range anchors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AlignedPhonemization {
    /// Complete acoustic-model phoneme string.
    pub phonemes: String,
    /// `true` when chunk truncation, spoken-item capping, neural G2P budget exhaustion, or
    /// phoneme byte capping triggered during this call.
    pub hit_limit: bool,
    /// Monotone word/token anchors mapping phoneme byte offsets back to input byte spans.
    pub anchors: Vec<WordByteAnchor>,
}

/// Owns one complete phonemization and its neural fallback trace.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EnglishPhonemizationTrace {
    phonemes: String,
    fallbacks: Vec<EnglishG2pFallback>,
}

impl EnglishPhonemizationTrace {
    /// Returns the complete acoustic-model phoneme string.
    #[must_use]
    pub fn phonemes(&self) -> &str {
        &self.phonemes
    }

    /// Returns tokens that required neural G2P fallback.
    #[must_use]
    pub fn fallbacks(&self) -> &[EnglishG2pFallback] {
        &self.fallbacks
    }
}

/// Owns one complete phonemization and its resolved source-token boundaries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EnglishTokenTrace {
    phonemes: String,
    tokens: Vec<EnglishResolvedToken>,
}

impl EnglishTokenTrace {
    /// Returns the complete acoustic-model phoneme string.
    #[must_use]
    pub fn phonemes(&self) -> &str {
        &self.phonemes
    }

    /// Returns every resolved source token in emission order.
    #[must_use]
    pub fn tokens(&self) -> &[EnglishResolvedToken] {
        &self.tokens
    }
}

/// Describes one resolved source token and its emitted phoneme span.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EnglishResolvedToken {
    text: String,
    tag_id: u8,
    phonemes: String,
    whitespace: String,
    used_g2p_fallback: bool,
}

impl EnglishResolvedToken {
    /// Returns the source text represented by this resolved token.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the stable part-of-speech label.
    #[must_use]
    pub fn tag(&self) -> &'static str {
        POS_OUTCOMES
            .get(usize::from(self.tag_id))
            .copied()
            .unwrap_or("X")
    }

    /// Returns the emitted acoustic-model phonemes without following whitespace.
    #[must_use]
    pub fn phonemes(&self) -> &str {
        &self.phonemes
    }

    /// Returns whitespace emitted after this token.
    #[must_use]
    pub fn whitespace(&self) -> &str {
        &self.whitespace
    }

    /// Reports whether neural G2P supplied this token's pronunciation.
    #[must_use]
    pub const fn used_g2p_fallback(&self) -> bool {
        self.used_g2p_fallback
    }
}

/// Describes one token resolved through the neural G2P model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EnglishG2pFallback {
    text: String,
    tag_id: u8,
    phonemes: String,
}

impl EnglishG2pFallback {
    /// Returns the source token text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the stable part-of-speech label.
    #[must_use]
    pub fn tag(&self) -> &'static str {
        POS_OUTCOMES
            .get(usize::from(self.tag_id))
            .copied()
            .unwrap_or("X")
    }

    /// Returns the fallback phoneme string after runtime symbol normalization.
    #[must_use]
    pub fn phonemes(&self) -> &str {
        &self.phonemes
    }
}

/// Reports invalid English frontend resources or execution errors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EnglishFrontendError(String);

impl EnglishFrontendError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    fn from_error(error: impl Display) -> Self {
        Self(error.to_string())
    }
}

impl Display for EnglishFrontendError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for EnglishFrontendError {}

impl From<TextFrontendError> for EnglishFrontendError {
    fn from(error: TextFrontendError) -> Self {
        Self::from_error(error)
    }
}

impl From<G2pError> for EnglishFrontendError {
    fn from(error: G2pError) -> Self {
        Self::from_error(error)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use runevox_model::text_frontend::{
        DEFAULT_LEXICON_BLOCK_SIZE, LexiconEntryInput, LexiconValueInput, PHONE_SYMBOLS,
        PackedLexicon, encode_lexicon_v2,
    };

    use super::disambiguate::{HomographRole, disambiguate};
    use super::normalize::normalize_and_verbalize;
    use super::pronounce::{G2pCache, assemble_phonemes, is_valid_phone_char, pronounce_items};
    use super::tables::owned_ipa;
    use super::{EnglishFrontend, MAX_INPUT_BYTES, MAX_TOTAL_PHONES, SlashDateOrder};
    use crate::g2p::GraphemeToPhoneme;
    use crate::g2p::tests::{v2_blank_fixture, v2_fixture};

    #[allow(clippy::too_many_lines)]
    fn minimal_lexicon() -> PackedLexicon {
        let mut entries: Vec<(&str, &str)> = vec![
            ("A", "ˈA"),
            ("B", "bˈi"),
            ("C", "sˈi"),
            ("D", "dˈi"),
            ("E", "ˈi"),
            ("F", "ˈɛf"),
            ("G", "ʤˈi"),
            ("H", "ˈAʧ"),
            ("I", "ˈI"),
            ("J", "ʤˈA"),
            ("K", "kˈA"),
            ("L", "ˈɛl"),
            ("M", "ˈɛm"),
            ("N", "ˈɛn"),
            ("O", "ˈO"),
            ("P", "pˈi"),
            ("Q", "kjˈu"),
            ("R", "ˈɑɹ"),
            ("S", "ˈɛs"),
            ("T", "tˈi"),
            ("U", "jˈu"),
            ("V", "vˈi"),
            ("W", "dˈʌbᵊlju"),
            ("X", "ˈɛks"),
            ("Y", "wˈI"),
            ("Z", "zˈi"),
            ("November", "nOvˈɛmbəɹ"),
            ("got", "ɡɑt"),
            ("us", "ʌs"),
            ("it", "ɪt"),
            ("mac", "mˈæk"),
            ("and", "ænd"),
            ("at", "æt"),
            ("app", "ˈæp"),
            ("button", "bˈʌʔn"),
            ("capital", "kˈæpəTᵊl"),
            ("closed", "klˈOzd"),
            ("country", "kˈʌntɹi"),
            ("cut", "kˈʌt"),
            ("deleted", "dəlˈiTᵻd"),
            ("file", "fˈIl"),
            ("frightening", "fɹˈIʔnɪŋ"),
            ("is", "ɪz"),
            ("make", "mˈAk"),
            ("my", "mI"),
            ("needs", "nˈidz"),
            ("replaced", "ɹəplˈAst"),
            ("store", "stˈɔɹ"),
            ("battery", "bˈæɾəɹi"),
            ("bit", "bˈɪt"),
            ("by", "bˈI"),
            ("cent", "sˈɛnt"),
            ("cents", "sˈɛnts"),
            ("colon", "kˈOlən"),
            ("dash", "dˈæʃ"),
            ("date", "dˈAt"),
            ("degree", "dəɡɹˈi"),
            ("dollar", "dˈɑləɹ"),
            ("dollars", "dˈɑləɹz"),
            ("dot", "dˈɑt"),
            ("eight", "ˈAt"),
            ("eighty", "ˈATi"),
            ("example", "ɪɡzˈæmpəl"),
            ("feed", "fˈid"),
            ("fifteen", "fˌɪftˈin"),
            ("fifty", "fˈɪfti"),
            ("first", "fˈɜɹst"),
            ("five", "fˈIv"),
            ("flag", "flˈæɡ"),
            ("forty", "fˈɔɹTi"),
            ("four", "fˈɔɹ"),
            ("fourth", "fˈɔɹθ"),
            ("gigabyte", "ɡˈɪɡəbˌIt"),
            ("gigabytes", "ɡˈɪɡəbˌIts"),
            ("graphene", "ɡɹˈæfˌin"),
            ("help", "hˈɛlp"),
            ("hertz", "hˈɜɹts"),
            ("hundred", "hˈʌndɹəd"),
            ("install", "ɪnstˈɔl"),
            ("list", "lˈɪst"),
            ("low", "lˈO"),
            ("match", "mˈæʧ"),
            ("megabyte", "mˈɛɡəbˌIt"),
            ("minus", "mˈInəs"),
            ("mobile", "mˈObᵊl"),
            ("near", "nˈɪɹ"),
            ("network", "nˈɛtwɜɹk"),
            ("nine", "nˈIn"),
            ("o'clock", "əklˈɑk"),
            ("oh", "ˈO"),
            ("one", "wˈʌn"),
            ("per", "pɜɹ"),
            ("percent", "pəɹsˈɛnt"),
            ("pin", "pˈɪn"),
            ("pixel", "pˈɪksᵊl"),
            ("point", "pˈYnt"),
            ("profile", "pɹˈOfˌIl"),
            ("release", "ɹᵻlˈis"),
            ("second", "sˈɛkənd"),
            ("seven", "sˈɛvən"),
            ("seventy", "sˈɛvənti"),
            ("six", "sˈɪks"),
            ("sixteen", "sˌɪkstˈin"),
            ("sixty", "sˈɪksti"),
            ("slash", "slˈæʃ"),
            ("specific", "spəsˈɪfɪk"),
            ("support", "səpˈɔɹt"),
            ("supported", "səpˈɔɹTᵻd"),
            ("ten", "tˈɛn"),
            ("third", "θˈɜɹd"),
            ("thirty", "θˈɜɹTi"),
            ("thousand", "θˈWzᵊnd"),
            ("three", "θɹˈi"),
            ("times", "tˈImz"),
            ("to", "tu"),
            ("twenty", "twˈɛnti"),
            ("two", "tˈu"),
            ("version", "vˈɜɹʒən"),
            ("warning", "wˈɔɹnɪŋ"),
            ("web", "wˈɛb"),
            ("year", "jˈɪɹ"),
            ("zero", "zˈɪɹO"),
        ];
        entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        let inputs: Vec<LexiconEntryInput<'_>> = entries
            .iter()
            .map(|(k, v)| LexiconEntryInput {
                key: k,
                value: LexiconValueInput::String(v),
            })
            .collect();
        let buf = encode_lexicon_v2(&inputs, DEFAULT_LEXICON_BLOCK_SIZE)
            .expect("fixture lexicon must encode");
        PackedLexicon::new(buf).expect("fixture lexicon must validate")
    }

    fn verbalized_words(text: &str) -> Vec<String> {
        let lex = minimal_lexicon();
        let plan = normalize_and_verbalize(text, &lex);
        plan.items.into_iter().map(|it| it.text).collect()
    }

    #[test]
    fn underscore_delimits_filename_fields_without_reinterpreting_numbers() {
        assert_eq!(verbalized_words("track_01"), ["track", "zero", "one"]);
        assert_eq!(
            verbalized_words("Screenshot_2026-"),
            ["screenshot", "two", "zero", "two", "six"]
        );
        assert_eq!(
            verbalized_words("Screenshot_20260115-143022.png"),
            [
                "screenshot",
                "two",
                "zero",
                "two",
                "six",
                "zero",
                "one",
                "one",
                "five",
                "one",
                "four",
                "three",
                "zero",
                "two",
                "two",
                "dot",
                "PNG"
            ]
        );
        assert_eq!(
            verbalized_words("my_file_v2_final.txt"),
            ["my", "file", "V", "two", "final", "dot", "TXT"]
        );
        assert_eq!(verbalized_words("snake__case"), ["snake", "case"]);
        for text in [
            "_",
            "_foo",
            "foo_",
            "user_name@example.com",
            "@a_b",
            "a _ b",
        ] {
            assert!(
                verbalized_words(text)
                    .iter()
                    .any(|word| word == "underscore"),
                "{text}"
            );
        }
    }

    #[test]
    fn edge_underscores_preserve_filename_digits_and_stay_spoken() {
        for (text, expected) in [
            ("track_1_.mp3", "track one underscore dot MP three"),
            ("track_01_.mp3", "track zero one underscore dot MP three"),
            (
                "track_001_.mp3",
                "track zero zero one underscore dot MP three",
            ),
            ("_01_track.mp3", "underscore zero one track dot MP three"),
            ("file_2026_.txt", "file two zero two six underscore dot TXT"),
            (
                "_my_file_01_.txt",
                "underscore my file zero one underscore dot TXT",
            ),
            ("my_file_v2_.txt", "my file V two underscore dot TXT"),
            ("v2_01_.txt", "V two zero one underscore dot TXT"),
            ("track_01_", "track zero one underscore"),
            ("_01_track", "underscore zero one track"),
            ("_01", "underscore zero one"),
            ("01_.mp3", "zero one underscore dot MP three"),
            ("track_12_.mp3", "track twelve underscore dot MP three"),
        ] {
            assert_eq!(verbalized_words(text).join(" "), expected, "{text}");
        }

        let lex = minimal_lexicon();
        let mut fe =
            EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture()).unwrap();
        let input = "_01 001_";
        let aligned = fe
            .phonemize_checked_aligned_prestripped_with_cache(input, &mut G2pCache::new(), None)
            .unwrap();
        assert_eq!(
            aligned
                .anchors
                .iter()
                .map(|a| &input[a.byte_start..a.byte_end])
                .collect::<Vec<_>>(),
            ["_", "01", "001", "_"]
        );
    }

    #[test]
    fn label_pronunciations_preserve_connected_speech_and_fragments() {
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())
            .expect("load fixture");
        for (text, expected) in [
            ("underscore", "ˈʌndəɹskɔɹ"),
            ("_", "ˈʌndəɹskɔɹ"),
            ("moto", "mˈOtO"),
            ("Motos", "mˈOtOz"),
            ("button", "bˈʌtᵊn"),
            ("frightening", "fɹˈItᵊnɪŋ"),
            ("I", "ˈI"),
            ("the", "ðˈi"),
            ("to", "tˈu"),
            ("I got to the store", "ˌI ɡɑt tə ðə stˈɔɹ"),
            ("a deleted", "ˈA dəlˈiTᵻd"),
            ("A deleted.", "ˈA dəlˈiTᵻd."),
            ("capital A deleted", "kˈæpəTᵊl ˈA dəlˈiTᵻd"),
            ("a deleted file", "ɐ dəlˈiTᵻd fˈIl"),
            ("Make a cut.", "mˈAk ɐ kˈʌt."),
            ("the capital a country needs", "ðə kˈæpəTᵊl ɐ kˈʌntɹi nˈidz"),
            ("A replaced B", "ˈA ɹəplˈAst bˈi"),
            ("i replaced a", "ˈI ɹəplˈAst ˈA"),
            ("App Store", "ˈæp stˌɔɹ"),
            ("Store", "stˈɔɹ"),
            ("the store is closed", "ðə stˈɔɹ ɪz klˈOzd"),
        ] {
            assert_eq!(fe.phonemize(text).unwrap(), expected, "{text}");
        }
        assert_eq!(super::pronounce::normalize_phonemes("ʔɾʔnʔ"), "tTtᵊnt");

        for (text, expected) in [
            ("I", "ˌI"),
            ("to", "tu"),
            ("A deleted", "ɐ dəlˈiTᵻd"),
            ("App Store", "ˈæp stˈɔɹ"),
        ] {
            let piece = fe
                .phonemize_aligned_piece(text, &mut G2pCache::new(), None, false)
                .unwrap();
            assert_eq!(piece.phonemes, expected, "{text}");
        }
    }

    #[test]
    fn slash_date_order_only_resolves_ambiguous_months_and_days() {
        use SlashDateOrder::{DayFirst, MonthFirst};

        let lex = minimal_lexicon();
        let words = |text: &str, order| {
            super::normalize_window(text, &lex, order, true, None)
                .items
                .into_iter()
                .map(|item| item.text)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            words("3/4/26.", MonthFirst),
            ["March", "fourth", ",", "twenty", "six", "."]
        );
        assert_eq!(
            words("3/4/26.", DayFirst),
            ["April", "third", ",", "twenty", "six", "."]
        );

        for order in [MonthFirst, DayFirst] {
            for (date, iso) in [
                ("24/11/2026", "2026-11-24"),
                ("11/24/2026", "2026-11-24"),
                ("2/29/2024", "2024-02-29"),
                ("29/2/2000", "2000-02-29"),
            ] {
                assert_eq!(words(date, order), verbalized_words(iso), "{date}");
            }
            for literal in [
                "29/02/1900",
                "02/29/23",
                "31/04/2026",
                "0/4/26",
                "13/14/26",
                "3//26",
                "3/4/6",
                "3/4/2026/5",
                "2026/03/04",
            ] {
                assert!(
                    words(literal, order).iter().any(|w| w == "slash"),
                    "{literal}"
                );
            }
        }
        for fixed in [
            "2026-03-04T09:42:00+05:30",
            "2026-04-03",
            "1/2",
            "/03/04/2026",
        ] {
            assert_eq!(words(fixed, DayFirst), words(fixed, MonthFirst), "{fixed}");
        }
    }

    #[test]
    fn slash_dates_preserve_original_markdown_ranges() -> Result<(), super::EnglishFrontendError> {
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())?;
        let original = "📅 [03/04/2026](https://example.org)";
        let (stripped, map) = crate::strip_markdown_links_mapped(original);
        let offset = "📅 ".len();
        let date = &stripped[offset..];
        let march = fe.phonemize("2026-03-04")?;
        let april = fe.phonemize("2026-04-03")?;
        assert_ne!(march, april);
        assert_eq!(fe.phonemize(date)?, march);
        for (order, expected) in [
            (SlashDateOrder::DayFirst, april),
            (SlashDateOrder::MonthFirst, march),
        ] {
            fe.set_slash_date_order(order);
            assert_eq!(fe.phonemize(date)?, expected);
            let aligned = fe.phonemize_checked_aligned_prestripped_with_cache(
                date,
                &mut G2pCache::new(),
                Some((&map, offset)),
            )?;
            assert_eq!(aligned.phonemes, expected);
            assert_eq!(aligned.anchors.len(), 1);
            let anchor = &aligned.anchors[0];
            assert_eq!(&original[anchor.byte_start..anchor.byte_end], date);
        }
        Ok(())
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn normalizes_all_reported_talkback_and_semiotic_cases() {
        assert_eq!(
            verbalized_words("WARNING: LOW BATTERY."),
            ["warning", ":", "low", "battery", "."]
        );
        assert_eq!(
            verbalized_words("2026-11-24"),
            [
                "November", "twenty", "fourth", ",", "twenty", "twenty", "six"
            ]
        );
        assert_eq!(
            verbalized_words("2026-02-30"),
            [
                "two", "zero", "two", "six", "dash", "zero", "two", "dash", "three", "zero"
            ]
        );
        assert_eq!(verbalized_words("9:42 AM"), ["nine", "forty", "two", "AM"]);
        assert_eq!(verbalized_words("3:30"), ["three", "thirty"]);
        assert_eq!(verbalized_words("3:05"), ["three", "oh", "five"]);
        assert_eq!(verbalized_words("3:00"), ["three", "o'clock"]);
        assert_eq!(verbalized_words("3:00 PM"), ["three", "PM"]);
        assert_eq!(
            verbalized_words("Version 16.0.4"),
            ["Version", "sixteen", "point", "zero", "point", "four"]
        );
        assert_eq!(
            verbalized_words("https://grapheneos.org/install/web"),
            [
                "HTTPS", "graphene", "OS", "dot", "org", "slash", "install", "slash", "web"
            ]
        );
        assert_eq!(
            verbalized_words("support@example.org"),
            ["support", "at", "example", "dot", "org"]
        );
        assert_eq!(verbalized_words("2FA"), ["two", "FA"]);
        assert_eq!(verbalized_words("Pixel 8a"), ["Pixel", "eight", "A"]);
        assert_eq!(verbalized_words("87%"), ["eighty", "seven", "percent"]);
        assert_eq!(verbalized_words("USB-C"), ["USB", "C"]);
        assert_eq!(verbalized_words("25 GB"), ["twenty", "five", "gigabytes"]);
        assert_eq!(
            verbalized_words("$1.5"),
            ["one", "dollar", "and", "fifty", "cents"]
        );
        assert_eq!(
            verbalized_words("PIN 482910"),
            ["pin", "four", "eight", "two", "nine", "one", "zero"]
        );
        assert_eq!(
            verbalized_words("192.168.1.1"),
            [
                "one", "nine", "two", "dot", "one", "six", "eight", "dot", "one", "dot", "one"
            ]
        );
        assert_eq!(verbalized_words("⚠️ 🇺🇸"), ["warning", "flag", "US"]);
        assert_eq!(verbalized_words("⚠️⚠️⚠️"), ["warning"]);
        assert_eq!(
            verbalized_words("[GrapheneOS](https://grapheneos.org)"),
            ["graphene", "OS"]
        );
        assert_eq!(
            verbalized_words("Open [Help](https://example.org/a(b)c)."),
            ["Open", "Help", "."]
        );
        assert_eq!(
            verbalized_words("2026-11-24T09:42:00+01:00"),
            [
                "November", "twenty", "fourth", ",", "twenty", "twenty", "six", "at", "nine",
                "forty", "two", "and", "zero", "seconds", "UTC", "plus", "one"
            ]
        );
        assert_eq!(verbalized_words("14:00"), ["fourteen", "hundred"]);
        assert_eq!(
            verbalized_words("1½ cups"),
            ["one", "and", "a", "half", "cups"]
        );
        assert_eq!(verbalized_words("song.mp3"), ["song", "dot", "MP", "three"]);
        assert_eq!(
            verbalized_words("video.mp4"),
            ["video", "dot", "MP", "four"]
        );
        assert_eq!(
            verbalized_words("11/24/2026"),
            [
                "November", "twenty", "fourth", ",", "twenty", "twenty", "six"
            ]
        );
        assert_eq!(
            verbalized_words("(202) 555-0100"),
            [
                "two", "zero", "two", ",", "five", "five", "five", ",", "zero", "one", "zero",
                "zero"
            ]
        );
        assert_eq!(verbalized_words("::"), ["double", "colon"]);
        assert_eq!(
            verbalized_words("2001:db8::"),
            [
                "two", "zero", "zero", "one", "colon", "D", "B", "eight", "double", "colon"
            ]
        );
        assert_eq!(
            verbalized_words("Click ✓ to save."),
            ["Click", "check", "mark", "to", "save", "."]
        );
        // Malformed UTF-8 ISO offset must not panic.
        assert_ne!(
            verbalized_words("2026-11-24T09:42+1☃"),
            Vec::<String>::new()
        );
        // Quoted parenthesized phone, IPv4-mapped IPv6, bracketed IPv6 URL with port,
        // superscript powers, and `No. A ...` sentence boundary.
        assert_eq!(
            verbalized_words("\"(202) 555-0100\""),
            [
                "two", "zero", "two", ",", "five", "five", "five", ",", "zero", "one", "zero",
                "zero"
            ]
        );
        assert_eq!(
            verbalized_words("::ffff:1.23.4.5"),
            [
                "double", "colon", "F", "F", "F", "F", "colon", "one", "dot", "two", "three",
                "dot", "four", "dot", "five"
            ]
        );
        assert_eq!(
            verbalized_words("http://[::1]:8080/guide"),
            [
                "HTTP", "double", "colon", "one", "colon", "eight", "zero", "eight", "zero",
                "slash", "guide"
            ]
        );
        assert_eq!(verbalized_words("10³"), ["ten", "cubed"]);
        assert_eq!(
            verbalized_words("10⁻³"),
            ["ten", "to", "the", "minus", "three"]
        );
        assert_eq!(verbalized_words("−½ cup"), ["minus", "one", "half", "cup"]);
        assert_eq!(
            verbalized_words("http://[::1]"),
            ["HTTP", "double", "colon", "one"]
        );
        assert_eq!(
            verbalized_words("They march 10 miles"),
            ["They", "march", "ten", "miles"]
        );
        assert_eq!(
            verbalized_words("No. A second attempt."),
            ["no", ".", "A", "second", "attempt", "."]
        );
        assert_eq!(
            verbalized_words("No. 2FA is required."),
            ["no", ".", "two", "FA", "is", "required", "."]
        );
    }

    #[test]
    fn homograph_scoping_and_imperative_controls() {
        let lex = minimal_lexicon();
        for text in [
            "Close app",
            "Close",
            "Please close.",
            "We will close on Tuesday",
        ] {
            let mut plan = normalize_and_verbalize(text, &lex);
            disambiguate(&mut plan.items, &lex);
            let close_item = plan
                .items
                .iter()
                .find(|it| it.text.eq_ignore_ascii_case("close"))
                .expect("close item present");
            assert_eq!(
                close_item.role,
                Some(HomographRole::Verb),
                "failed on {text}"
            );
        }
        for text in ["Very close!", "Too close."] {
            let mut plan = normalize_and_verbalize(text, &lex);
            disambiguate(&mut plan.items, &lex);
            let close_item = plan
                .items
                .iter()
                .find(|it| it.text.eq_ignore_ascii_case("close"))
                .expect("close item present");
            assert_eq!(
                close_item.role,
                Some(HomographRole::Adjective),
                "failed on {text}"
            );
        }

        let mut plan2 = normalize_and_verbalize("I read daily. He arrived yesterday.", &lex);
        disambiguate(&mut plan2.items, &lex);
        assert_eq!(plan2.items[1].role, Some(HomographRole::PresentVerb));
    }

    #[test]
    fn windowing_handles_multibyte_whitespace_and_token_trace_alignment() {
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())
            .expect("load fixture");

        // Multibyte whitespace (`\u{00A0}`, `\u{3000}`) right around MAX_WINDOW_BYTES must never panic.
        let nbsp_long = format!(
            "{}\u{00A0}{}\u{3000}battery",
            "a".repeat(2040),
            "b".repeat(2040)
        );
        let out = fe
            .phonemize(&nbsp_long)
            .expect("multibyte whitespace windowing must not panic");
        assert!(out.len() <= MAX_TOTAL_PHONES);

        // Token trace reconstructs exact emitted phonemes for `Hello , world`, `Hello   world.`,
        // spaced `9:42 AM`, and capped windows.
        for sample in ["Hello   world.", "Hello , world", "9:42 AM"] {
            let trace = fe.phonemize_with_token_trace(sample).expect("trace");
            let mut reconstructed = String::new();
            for t in trace.tokens() {
                reconstructed.push_str(t.phonemes());
                reconstructed.push_str(t.whitespace());
            }
            assert_eq!(
                reconstructed,
                trace.phonemes(),
                "trace diverged on {sample}"
            );
        }
        let time_trace = fe
            .phonemize_with_token_trace("9:42 AM")
            .expect("time trace");
        assert_eq!(time_trace.tokens().len(), 2);
        assert_eq!(time_trace.tokens()[0].text(), "9:42");
        assert_eq!(time_trace.tokens()[1].text(), "AM");
        assert_ne!(time_trace.tokens()[1].phonemes(), "");

        // Capped window trace must not report phones after the cap drops them.
        let capped_input = format!("{} end", "≤ ".repeat(370));
        let capped_trace = fe
            .phonemize_with_token_trace(&capped_input)
            .expect("capped trace");
        let mut capped_reconstructed = String::new();
        for t in capped_trace.tokens() {
            capped_reconstructed.push_str(t.phonemes());
            capped_reconstructed.push_str(t.whitespace());
        }
        assert_eq!(capped_reconstructed, capped_trace.phonemes());
    }

    #[test]
    fn zero_width_space_separates_words_and_preserves_source_ranges() {
        assert_eq!(verbalized_words("\u{200B} \u{200B}"), Vec::<String>::new());
        assert_eq!(verbalized_words("\u{200B}Turn left"), ["Turn", "left"]);
        assert_eq!(
            verbalized_words("We are now\u{200B}here."),
            ["We", "are", "now", "here", "."]
        );
        assert_eq!(verbalized_words("now\u{200C}here"), ["nowhere"]);

        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())
            .expect("load fixture");
        let input = "\u{200B}one\u{200B}two [help](url)\u{200B}[battery](url)";
        let (stripped, map) = crate::strip_markdown_links_mapped(input);
        let aligned = fe
            .phonemize_checked_aligned_prestripped_with_cache(
                &stripped,
                &mut G2pCache::new(),
                Some((&map, 0)),
            )
            .expect("aligned words");
        assert_eq!(
            aligned
                .anchors
                .iter()
                .map(|a| &input[a.byte_start..a.byte_end])
                .collect::<Vec<_>>(),
            ["one", "two", "help", "battery"]
        );
        assert_eq!(
            aligned.phonemes,
            fe.phonemize("one two help battery").unwrap()
        );

        // The 2 KiB window would cut through the link without a break at U+200B.
        let pad = "one\u{200B}".repeat(341);
        let trace = fe
            .phonemize_with_token_trace(&format!("{pad}[battery](https://example.org)"))
            .expect("windowed trace");
        assert_eq!(trace.tokens().len(), 342);
        assert_eq!(trace.tokens().last().unwrap().text(), "battery");
    }

    #[test]
    fn currency_keeps_large_amounts_and_minor_units() {
        for digits in ["9223372036854775808", "18446744073709551616"] {
            let mut expected = verbalized_words(digits);
            assert_eq!(expected.len(), digits.len());
            expected.extend(["dollars", "and", "one", "cent"].map(String::from));
            assert_eq!(verbalized_words(&format!("${digits}.01")), expected);
            expected.insert(0, "minus".into());
            assert_eq!(verbalized_words(&format!("$-{digits}.01")), expected);
        }
        let mut capped = vec!["nine"; 32];
        capped.extend(["dollars", "and", "one", "cent"]);
        assert_eq!(verbalized_words(&format!("${}.01", "9".repeat(40))), capped);
        assert_eq!(verbalized_words("$0000000000000000001"), ["one", "dollar"]);
        assert_eq!(
            verbalized_words("$0001.05"),
            ["one", "dollar", "and", "five", "cents"]
        );
        assert_eq!(verbalized_words("$0.00"), ["zero", "dollars"]);
        assert_eq!(verbalized_words("$.01"), ["one", "cent"]);
        assert_eq!(
            verbalized_words("$1.5"),
            ["one", "dollar", "and", "fifty", "cents"]
        );
        assert_eq!(verbalized_words("¥1.2"), ["one", "point", "two", "yen"]);
    }

    #[test]
    fn grouped_ordinals_validate_suffixes_and_spell_large_values() {
        assert_eq!(
            verbalized_words("Take NE 1,000th St East"),
            ["Take", "northeast", "one", "thousandth", "street", "East"]
        );
        assert_eq!(verbalized_words("0000000000000000001st"), ["first"]);
        assert_eq!(verbalized_words("1,012TH"), ["one", "thousand", "twelfth"]);
        assert_eq!(
            verbalized_words("1,023rd"),
            ["one", "thousand", "twenty", "third"]
        );
        for malformed in ["1,01st", "1,011st", "1,012nd", "1,013rd"] {
            assert!(verbalized_words(malformed).iter().any(|w| w == ","));
        }
        for (input, digits, suffix) in [
            ("1,000,000,000,000,000,001st", "1000000000000000001", "st"),
            ("18446744073709551616th", "18446744073709551616", "th"),
        ] {
            let mut expected = verbalized_words(digits);
            expected.push(suffix.into());
            assert_eq!(verbalized_words(input), expected);
        }
        let mut capped = vec!["nine"; 32];
        capped.push("th");
        assert_eq!(verbalized_words(&format!("{}th", "9".repeat(40))), capped);
    }

    #[test]
    fn distinguishes_it_departments_from_shouted_pronouns_and_mac_addresses() {
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())
            .expect("load fixture");
        let letters = super::pronounce::spell_letters("IT", &lex);
        assert!(fe.phonemize("IT admin").unwrap().starts_with(&letters));
        assert!(fe.phonemize("IT department").unwrap().starts_with(&letters));
        assert!(fe.phonemize("Contact IT").unwrap().ends_with(&letters));
        assert_eq!(fe.phonemize("GOT IT!").unwrap(), "ɡɑt ɪt!");
        assert_eq!(fe.phonemize("GOT IT.").unwrap(), "ɡɑt ɪt.");
        assert!(fe.phonemize("IT was dusk.").unwrap().starts_with("ɪt "));
        for sentence in ["Turn IT on", "WILL IT HELP?", "DOES IT SUPPORT ANDROID?"] {
            assert!(fe.phonemize(sentence).unwrap().contains(" ɪt "), "{sentence}");
        }
        let us = super::pronounce::spell_letters("US", &lex);
        assert!(fe.phonemize("Use a US SIM.").unwrap().contains(&us));
        assert!(fe.phonemize("MAC address").unwrap().starts_with("mˈæk "));
    }

    #[test]
    fn spells_mobile_initialisms_alone_and_in_network_lists() {
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())
            .expect("load fixture");
        for label in [
            "WCDMA",
            "TDSCDMA",
            "HSDPA",
            "HSUPA",
            "HSPAP",
            "ICCID",
            "MSISDN",
            "AVRCP",
            "EvDo",
            "GSM/WCDMA",
            "LTE/TDSCDMA/CDMA/EvDo/GSM/WCDMA",
        ] {
            let expected = label
                .split('/')
                .map(|s| super::pronounce::spell_letters(s, &lex))
                .collect::<Vec<_>>()
                .join(" slˈæʃ ");
            assert_eq!(fe.phonemize(label).unwrap(), expected, "{label}");
        }
    }

    #[test]
    fn owned_ipa_table_contains_only_valid_phone_symbols() {
        for key in [
            "carlos",
            "caslon",
            "darius",
            "hystaspes",
            "ings",
            "messrs",
            "moto",
            "motos",
            "underscore",
            "short-lived",
            "wi-fi",
            "celsius",
            "fahrenheit",
            "gov",
            "org",
            "com",
            "dev",
            "emoji",
            "kibibyte",
            "milliamp",
            "oled",
            "json",
            "covid",
            "now-a-days",
            "half-a-dozen",
        ] {
            let ipa = owned_ipa(key).expect("key must exist");
            assert!(
                ipa.chars().all(is_valid_phone_char),
                "owned IPA for {key} contains invalid phone symbol: {ipa}"
            );
        }
    }

    #[test]
    fn adversarial_inputs_stay_fast_bounded_and_valid() {
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())
            .expect("load fixture");

        // Oversized input rejected cleanly.
        let too_big = "a".repeat(MAX_INPUT_BYTES + 1);
        assert!(fe.phonemize(&too_big).is_err());

        // Pathological 16-64 KiB patterns must finish fast with strictly valid PHONE_SYMBOLS.
        let zalgo = format!("a{}", "\u{0301}".repeat(5000));
        let zwj_flood = "😀\u{200D}".repeat(2000);
        let inputs = [
            "a.".repeat(10_000),
            "-".repeat(20_000),
            "(".repeat(10_000),
            "9".repeat(10_000),
            format!("https://{}", "sub.".repeat(500)),
            zalgo,
            zwj_flood,
        ];
        for inp in &inputs {
            let t0 = Instant::now();
            let out = fe.phonemize(inp).expect("adversarial input must not fail");
            assert!(
                t0.elapsed().as_millis() < 500,
                "adversarial input took {:?}",
                t0.elapsed()
            );
            assert!(
                out.chars().all(|c| PHONE_SYMBOLS.contains(c)),
                "emitted char outside PHONE_SYMBOLS"
            );
        }
    }

    #[test]
    fn normalizes_real_world_technical_and_grapheneos_audit_cases() {
        // 1. Hyphenated brand / acronym compounds bypass lowercase JoinMode::Bound.
        assert_eq!(
            verbalized_words("GrapheneOS-supported"),
            ["graphene", "OS", "supported"]
        );
        assert_eq!(verbalized_words("GOS-specific"), ["GOS", "specific"]);

        // 2. Dotted Android build IDs read segments separated by "dot" and digit-by-digit runs.
        assert_eq!(
            verbalized_words("SQ3A.220605.009.A1.2022060701"),
            [
                "SQ", "three", "A", "dot", "two", "two", "zero", "six", "zero", "five", "dot",
                "zero", "zero", "nine", "dot", "A", "one", "dot", "two", "zero", "two", "two",
                "zero", "six", "zero", "seven", "zero", "one"
            ]
        );

        // 3. Domain label with leading digit + vowelless acronym + dictionary word.
        assert_eq!(
            verbalized_words("3gppnetwork.org"),
            ["three", "GPP", "network", "dot", "org"]
        );

        // 4. Mixed-case tech acronyms & lowercase CLI/tech acronyms.
        assert_eq!(verbalized_words("SoC"), ["SOC"]);
        assert_eq!(verbalized_words("SoCs"), ["SOC"]);
        assert_eq!(verbalized_words("DoH"), ["DOH"]);
        assert_eq!(verbalized_words("DoT"), ["DOT"]);
        assert_eq!(verbalized_words("VoLTE"), ["Vo", "LTE"]);
        assert_eq!(verbalized_words("VoWiFi"), ["Vo", "Wi-Fi"]);
        assert_eq!(verbalized_words("VoWi-Fi"), ["Vo", "Wi-Fi"]);
        assert_eq!(verbalized_words("VoNR"), ["Vo", "NR"]);
        assert_eq!(
            verbalized_words("adb ssh tls tts aosp"),
            ["ADB", "SSH", "TLS", "TTS", "AOSP"]
        );

        // 5. All-consonant 2-4 letter unknown words / CamelCase pieces.
        assert_eq!(
            verbalized_words("ctsProfileMatch"),
            ["CTS", "Profile", "Match"]
        );
        assert_eq!(verbalized_words("GmsCompat"), ["GMS", "Compat"]);

        // 6. Consonant-only unknown file extensions.
        assert_eq!(verbalized_words("list.ctfb"), ["list", "dot", "CTFB"]);

        // 7. 2-4 letter ALL-CAPS unknown URL path segments.
        assert_eq!(
            verbalized_words("g.co/ABH"),
            ["g", "dot", "CO", "slash", "ABH"]
        );

        // 8. `<ACRONYM>v<DIGITS>` splits trailing `v` cleanly.
        assert_eq!(verbalized_words("IKEv2"), ["IKE", "V", "two"]);
        assert_eq!(verbalized_words("IPv6"), ["IP", "V", "six"]);
        assert_eq!(verbalized_words("TLSv1"), ["TLS", "V", "one"]);

        // 9. Hyphenated numeric + dictionary word (`128-bit`, `256-bit`, `100-year`).
        assert_eq!(
            verbalized_words("128-bit"),
            ["one", "hundred", "twenty", "eight", "bit"]
        );
        assert_eq!(
            verbalized_words("256-bit"),
            ["two", "hundred", "fifty", "six", "bit"]
        );
        assert_eq!(verbalized_words("100-year"), ["one", "hundred", "year"]);

        // 10. Numeric range + attached or spaced unit (`8-32GB`, `60-120Hz`).
        assert_eq!(
            verbalized_words("8-32GB"),
            ["eight", "to", "thirty", "two", "gigabytes"]
        );
        assert_eq!(
            verbalized_words("60-120Hz"),
            ["sixty", "to", "one", "hundred", "twenty", "hertz"]
        );
        assert_eq!(
            verbalized_words("8-32 GB"),
            ["eight", "to", "thirty", "two", "gigabytes"]
        );

        // 11. `T-Mobile` uses lowercase `mobile` (`mˈObᵊl`), not city-name `Mobile` (`mObˈil`).
        assert_eq!(verbalized_words("T-Mobile"), ["T", "mobile"]);

        // 12. Signed ASCII ranges (`-5--1°C`, `-5--1 °C`, `-10--5`), dotted filename stems
        //     (`file.v2.apk`), and dotted initialism + year (`D.C.2026`).
        assert_eq!(
            verbalized_words("-5--1°C"),
            ["minus", "five", "to", "minus", "one", "degrees", "Celsius"]
        );
        assert_eq!(
            verbalized_words("-5--1 °C"),
            ["minus", "five", "to", "minus", "one", "degrees", "Celsius"]
        );
        assert_eq!(
            verbalized_words("-10--5"),
            ["minus", "ten", "to", "minus", "five"]
        );
        assert_eq!(
            verbalized_words("file.v2.apk"),
            ["file", "dot", "V", "two", "dot", "APK"]
        );
        assert_ne!(
            verbalized_words("D.C.2026"),
            ["D", "dot", "C", "dot", "two", "zero", "two", "six"]
        );
    }

    #[test]
    fn direct_pronunciation_emits_spaces_between_joined_semiotics() {
        let lex = minimal_lexicon();
        let mut g2p = GraphemeToPhoneme::from_bytes(&v2_blank_fixture()).expect("load g2p");
        let mut cache = G2pCache::default();
        let mut plan = normalize_and_verbalize("87% USB-C 2FA", &lex);
        disambiguate(&mut plan.items, &lex);
        let (pronounced, _) = pronounce_items(&plan.items, &lex, &mut g2p, &mut cache);
        let ipa = assemble_phonemes(&pronounced, 1024);
        assert_eq!(ipa, "ˈATi sˈɛvən pəɹsˈɛnt jˌuˌɛsbˈi sˈi tˈu ˌɛfˈA");
    }

    #[test]
    fn prefixed_oov_words_decompose_cleanly_without_g2p() {
        let lex = minimal_lexicon();
        let mut g2p = GraphemeToPhoneme::from_bytes(&v2_blank_fixture()).expect("load g2p");
        let mut cache = G2pCache::default();
        // `warning` (`wˈɔɹnɪŋ`) and 4-letter `zero` (`zˈɪɹO`) are in minimal_lexicon; both long
        // prefixed forms and 6-letter 2+4 forms (`rezero`) must resolve with zero G2P calls.
        for (word, expected_stem) in [
            ("rewarning", "wˈɔɹnɪŋ"),
            ("overwarning", "wˈɔɹnɪŋ"),
            ("unwarnings", "wˈɔɹnɪŋ"),
            ("rezero", "zˈɪɹO"),
        ] {
            let mut plan = normalize_and_verbalize(word, &lex);
            disambiguate(&mut plan.items, &lex);
            let (pronounced, _) = pronounce_items(&plan.items, &lex, &mut g2p, &mut cache);
            let ipa = assemble_phonemes(&pronounced, 256);
            assert!(
                ipa.contains(expected_stem),
                "expected prefixed stem {expected_stem:?} in {word:?}, got {ipa:?}"
            );
            assert!(
                ipa.chars().all(|c| PHONE_SYMBOLS.contains(c)),
                "invalid phone symbol in {ipa:?}"
            );
        }
    }

    #[test]
    fn v2_g2p_resolves_long_oov_words_up_to_64_chars_in_single_pass() {
        let lex = minimal_lexicon();
        // Token 42 in V2_TARGET_TOKENS is `"ˈA"` (valid primary-stressed vowel in PHONE_SYMBOLS).
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_fixture(42))
            .expect("load v2 frontend");
        let trace = fe
            .phonemize_with_trace("pseudohypoparathyroidism")
            .expect("24-char OOV must succeed via G2P v2");
        assert_eq!(trace.fallbacks().len(), 1);
        assert_eq!(trace.fallbacks()[0].text(), "pseudohypoparathyroidism");
        assert_ne!(trace.phonemes(), "");
        assert!(trace.phonemes().chars().all(|c| PHONE_SYMBOLS.contains(c)));
    }

    #[test]
    fn request_scoped_g2p_cache_hits_within_request_and_never_persists_across_requests() {
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_fixture(42))
            .expect("load v2 frontend");
        let oov = "zylophoneq";

        // 1. Repeated OOV word inside one standalone `phonemize` call (including across 2 KB
        //    windows) invokes neural G2P only once via its request-local cache.
        let filler = "warning ".repeat(300); // 2,400 bytes -> forces multiple 2 KB windows
        let multi_window = format!("{oov} {oov}. {filler} {oov}.");
        let out_first = fe.phonemize(&multi_window).expect("first phonemize");
        assert_eq!(
            fe.g2p_invocations(),
            1,
            "repeated OOV word within a single phonemize call should hit the local cache"
        );

        // 2. Subsequent standalone calls must start with a fresh empty cache (no cross-request
        //    timing side channel or retained OOV state).
        let out_second = fe.phonemize(oov).expect("second phonemize");
        assert_eq!(
            fe.g2p_invocations(),
            2,
            "separate phonemize calls must not retain cached OOV entries"
        );
        assert!(out_first.contains(&out_second));

        let _ = fe.phonemize_with_trace(oov).expect("trace phonemize");
        assert_eq!(
            fe.g2p_invocations(),
            3,
            "phonemize_with_trace must not reuse cache from prior calls"
        );
        let _ = fe
            .phonemize_with_token_trace(oov)
            .expect("token trace phonemize");
        assert_eq!(
            fe.g2p_invocations(),
            4,
            "phonemize_with_token_trace must not reuse cache from prior calls"
        );

        // 3. Multi-phrase synthesis request sharing one request-scoped `G2pCache` across
        //    `mini_phrases` hits cache across phrases, then drops all state once the request ends.
        let phrase_pad = "warning battery ".repeat(12);
        let doc = format!("{oov} {phrase_pad}. {oov} warning.");
        let phrases = crate::mini_phrases(&doc);
        assert!(
            phrases.len() >= 2,
            "expected at least 2 mini_phrases, got {}",
            phrases.len()
        );
        {
            let mut req_cache = G2pCache::new();
            for phrase in &phrases {
                let _ = fe
                    .phonemize_with_cache(phrase, &mut req_cache)
                    .expect("request phrase phonemize");
            }
            assert_eq!(
                fe.g2p_invocations(),
                5,
                "shared request-scoped G2pCache should avoid re-running G2P across mini_phrases"
            );
            assert_eq!(req_cache.len(), 1);
            assert!(req_cache.contains(oov));
            let dbg = format!("{req_cache:?}");
            assert!(
                !dbg.contains(oov),
                "G2pCache Debug output must redact cached OOV words: {dbg}"
            );
        }

        // After the request cache drops, the next request starts completely clean.
        let mut next_req_cache = G2pCache::new();
        let _ = fe
            .phonemize_with_cache(oov, &mut next_req_cache)
            .expect("next request phonemize");
        assert_eq!(
            fe.g2p_invocations(),
            6,
            "new request cache must invoke G2P fresh after previous request dropped"
        );
        assert_eq!(next_req_cache.len(), 1);
    }

    #[test]
    fn prng_adversarial_utf8_fuzz_never_panics_and_obeys_invariants() {
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())
            .expect("load fixture");
        let alphabet: &[&str] = &[
            "a",
            "Z",
            "0",
            "9",
            " ",
            "\t",
            "\n",
            "\u{00A0}",
            "\u{3000}",
            "\u{200D}",
            "\u{0301}",
            ".",
            ",",
            ":",
            ";",
            "!",
            "?",
            "-",
            "—",
            "/",
            "\\",
            "@",
            "#",
            "$",
            "%",
            "°",
            "²",
            "⁻",
            "½",
            "−",
            "[",
            "]",
            "(",
            ")",
            "\"",
            "'",
            "’",
            "https://",
            "http://[::1]:8080/",
            "2026-11-24T09:42+01:00",
            "192.168.1.1/24",
            "⚠️",
            "🇺🇸",
            "✓",
            "☃",
            "é",
            "日",
            "WARNING ",
            "Close ",
            "No. ",
            "2FA ",
            "USB-C ",
        ];
        let mut state: u64 = 0x5EED_CAFE_BABE_1337;
        let mut next_u64 = || -> u64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        let mut buf = String::with_capacity(512);
        let alphabet_len = u64::try_from(alphabet.len()).expect("alphabet fits u64");
        for case in 0..400_usize {
            buf.clear();
            let pieces = usize::try_from(next_u64() % 24).expect("fits usize") + 1;
            for _ in 0..pieces {
                let idx = usize::try_from(next_u64() % alphabet_len).expect("fits usize");
                buf.push_str(alphabet[idx]);
            }
            for phrase in crate::mini_phrases(&buf) {
                assert!(
                    phrase.encode_utf16().count() <= 150,
                    "case {case} exceeded 150 UTF-16 units: {phrase:?}"
                );
                let out = fe
                    .phonemize(phrase)
                    .expect("bounded adversarial phrase must not fail");
                assert!(
                    out.chars().all(|c| PHONE_SYMBOLS.contains(c)),
                    "case {case} emitted char outside PHONE_SYMBOLS: {out:?}"
                );
            }
        }
    }

    #[test]
    fn dotted_initialism_and_leading_or_repeated_dot_filenames_stay_distinct() {
        let usc_words = verbalized_words("U.S.C.1983a");
        assert!(
            !usc_words.iter().any(|w| w == "dot"),
            "U.S.C.1983a should not trigger dotted build-ID path: {usc_words:?}"
        );
        let f_plain = verbalized_words("file.v2.apk");
        let f_lead = verbalized_words(".file.v2.apk");
        let f_double = verbalized_words("file..v2.apk");
        assert_eq!(f_plain, ["file", "dot", "V", "two", "dot", "APK"]);
        assert_eq!(f_lead, ["dot", "file", "dot", "V", "two", "dot", "APK"]);
        assert_eq!(f_double, ["file", "dot", "dot", "V", "two", "dot", "APK"]);
    }

    #[test]
    fn android_real_world_semver_and_ip_normalization() {
        // SemVer pre-release & code-run punctuation safety (never emit UNKNOWN_PHONEMES)
        assert_eq!(
            verbalized_words("v8.5.2-rc1"),
            ["version", "eight", "point", "five", "point", "two", "RC", "one"]
        );
        assert_eq!(
            verbalized_words("1.2.3-beta.1"),
            ["one", "point", "two", "point", "three", "beta", "one"]
        );
        assert_eq!(
            verbalized_words("1.5-2.0"),
            ["one", "point", "five", "to", "two", "point", "zero"]
        );
        assert_eq!(
            verbalized_words("1.2.3-1"),
            ["one", "point", "two", "point", "three", "one"]
        );
        assert_eq!(
            verbalized_words("1.2.3-alpha.1+build.4"),
            [
                "one", "point", "two", "point", "three", "alpha", "one", "plus", "build", "four"
            ]
        );
        assert_eq!(
            verbalized_words("v1.2.3-release.apk"),
            ["V", "one", "dot", "two", "dot", "three", "release", "dot", "APK"]
        );
        assert_eq!(
            verbalized_words("v1.2.3-rc1..."),
            ["version", "one", "point", "two", "point", "three", "RC", "one", ".", ".", "."]
        );
        assert_eq!(
            verbalized_words("v1.2.3-rc1…"),
            ["version", "one", "point", "two", "point", "three", "RC", "one", ".", ".", "."]
        );
        assert_eq!(
            verbalized_words("ABC1.2-X3"),
            ["ABC", "one", "dot", "two", "X", "three"]
        );
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())
            .expect("load fixture");
        let weird_ipa = fe
            .phonemize("v8.5.2-rc1 foo.bar-12b ABC1.2-X3")
            .expect("phonemize");
        assert!(
            !weird_ipa.contains(super::pronounce::UNKNOWN_PHONEMES),
            "dotted codes must never emit UNKNOWN_PHONEMES: {weird_ipa:?}"
        );

        // IPv4 + port (including parenthesized + trailing period and port bounds)
        assert_eq!(
            verbalized_words("192.168.1.1:8080"),
            [
                "one", "nine", "two", "dot", "one", "six", "eight", "dot", "one", "dot", "one",
                "colon", "eight", "zero", "eight", "zero",
            ]
        );
        assert_eq!(
            verbalized_words("(192.168.1.1:8080)."),
            [
                "one", "nine", "two", "dot", "one", "six", "eight", "dot", "one", "dot", "one",
                "colon", "eight", "zero", "eight", "zero", ".",
            ]
        );
        assert_eq!(
            verbalized_words("10.0.0.1:65535"),
            [
                "ten", "dot", "zero", "dot", "zero", "dot", "one", "colon", "six", "five", "five",
                "three", "five",
            ]
        );
        assert!(
            !verbalized_words("10.0.0.1:65536").contains(&"colon".to_string()),
            "out-of-range port 65536 must not match IPv4:port"
        );
    }

    #[test]
    fn compact_international_phones_keep_digits_in_contact_labels() {
        for text in [
            "Call +16505550123.",
            "SIM 1: +16505550123",
            "1) +16505550123",
            "SIM 2 - +16505550123",
            "SIM 2 / +16505550123",
            "Mobile 2 - +16505550123",
            "Work 1 / +16505550123",
            "Ext. 5 - +16505550123",
            "Mobile: 2 - +16505550123",
            "📱 2 - +16505550123",
            "SIM card 2 - +16505550123",
            "+16505550123 / 2 missed calls",
            "Mobile - +16505550123",
            "Mobile / +16505550123",
            "+16505550123 / Mobile",
            "+16505550123 / +442079460018",
            "+16505550123 - 2 missed calls",
            "+16505550123 - 3 minutes ago",
            "+16505550123 - 1 minute ago",
            "+16505550123 - 5 messages",
            "+16505550123 - 2 hrs ago",
            "+16505550123 - Mobile",
            "+16505550123 3 minutes ago",
            "+16505550123 2 missed calls",
            "Save 10.5% - +16505550123",
            "+16505550123 - 80% battery",
            "+16505550123 / 10% off",
            "url?id=foo / +16505550123",
            "url?id=123 / +16505550123",
            "10/12 / +16505550123",
            "Page 2 +16505550123",
            "+16505550123 +16505550123",
        ] {
            assert_eq!(
                verbalized_words(text),
                verbalized_words(&text.replace("+16505550123", "+1-650-555-0123")),
                "{text}"
            );
        }
        assert_eq!(
            verbalized_words("+442079460018"),
            [
                "plus", "four", "four", "two", "zero", "seven", "nine", "four", "six", "zero",
                "zero", "one", "eight"
            ]
        );
        for digits in ["3312345678", "442079460018", "491234567890123"] {
            let mut words = verbalized_words(digits);
            words.insert(0, "plus".to_owned());
            assert_eq!(verbalized_words(&format!("+{digits}")), words);
        }
    }

    #[test]
    fn signed_quantities_and_equations_stay_numeric() {
        // Compare against the equivalent negative expression so these stay
        // numeric even if the rules for reading cardinals or units change.
        for quantity in [
            "+5",
            "+100",
            "+1,234",
            "+10.5",
            "+5°C",
            "+5%",
            "+5 to +10",
            "+123456789",
            "+01234567890",
            "+1234567890123456",
            "+16505550123.4",
            "+16505550123 GB",
            "+16505550123%",
            "+16505550123 items",
            "5 - +16505550123",
            "+16505550123 - 5",
            "x = +16505550123",
            "+16505550123 * 2",
            "+16505550123 / 1000",
            "+16505550123 %",
            "+16505550123 / 1000.",
            "(+16505550123 / 1000)",
            "+16505550123 / +1000",
            "+16505550123 / 1000 = 16505550.123",
            "x = 5 * +16505550123",
            "+16505550123 %.",
            "+16505550123 USD",
            "USD +16505550123",
            "(+16505550123 / -5).",
            "x = 5 - +16505550123",
            "+16505550123 - 15 = 16505550108",
            "+16505550123 * +16505550123",
            "x = +16505550123 / +442079460018",
            "+16505550123 * 10%",
            "x = 5% * +16505550123",
            "+16505550123 * 20% = 3301110024.6",
            "+16505550123 / 1000=16505550.123",
            "x=5 - +16505550123",
            "x=5% * +16505550123",
            "+16505550123 - 10%",
            "+16505550123 * $5",
            "+16505550123 / 1000*2",
            "5/1 * +16505550123",
            "+16505550123 / 1000 * 12",
            "10 * 5 - +16505550123",
            "+16505550123 - 3 * 4",
            "+16505550123 / -5 now",
            "The result is +16505550123 / 1000. Done.",
            "It was (+16505550123 / 1000). Next",
        ] {
            let negative = verbalized_words(&quantity.replace('+', "-"));
            let positive = verbalized_words(quantity);
            assert_eq!(
                positive
                    .iter()
                    .map(|w| if w == "plus" { "minus" } else { w })
                    .collect::<Vec<_>>(),
                negative,
                "{quantity}"
            );
        }
    }

    #[test]
    fn compact_phone_matches_formatted_speech_with_one_source_marker()
    -> Result<(), super::EnglishFrontendError> {
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())?;
        let number = "+16505550123";
        let aligned = fe.phonemize_checked_aligned_prestripped_with_cache(
            number,
            &mut G2pCache::new(),
            None,
        )?;
        assert!(!aligned.hit_limit);
        assert_ne!(aligned.phonemes, "");
        assert_eq!(aligned.phonemes, fe.phonemize("+1-650-555-0123")?);
        assert_eq!(aligned.anchors.len(), 1);
        let marker = &aligned.anchors[0];
        assert_eq!(&number[marker.byte_start..marker.byte_end], number);
        Ok(())
    }

    #[test]
    fn android_real_world_signed_units_and_otp_normalization() {
        // Signed + numbers, currency, percentages, temperatures, and approximate ~ / ≈ prefixes
        assert_eq!(
            verbalized_words("+12.5%"),
            ["plus", "twelve", "point", "five", "percent"]
        );
        assert_eq!(
            verbalized_words("-3.2%"),
            ["minus", "three", "point", "two", "percent"]
        );
        assert_eq!(
            verbalized_words("$+12.50"),
            ["plus", "twelve", "dollars", "and", "fifty", "cents"]
        );
        assert_eq!(
            verbalized_words("+$12.50"),
            ["plus", "twelve", "dollars", "and", "fifty", "cents"]
        );
        assert_eq!(
            verbalized_words("$+1.5M"),
            ["plus", "one", "point", "five", "million", "dollars"]
        );
        assert_eq!(
            verbalized_words("+5°C"),
            ["plus", "five", "degrees", "Celsius"]
        );
        assert_eq!(
            verbalized_words("~12 ms"),
            ["about", "twelve", "milliseconds"]
        );
        assert_eq!(
            verbalized_words("~50%"),
            ["about", "fifty", "percent"]
        );
        assert_eq!(verbalized_words("a ~ b"), ["a", "tilde", "b"]);
        assert_eq!(
            verbalized_words("≈3.5"),
            ["approximately", "three", "point", "five"]
        );
        assert_eq!(
            verbalized_words("~/notes.txt"),
            ["tilde", "slash", "notes", "dot", "TXT"]
        );
        assert_eq!(
            verbalized_words("/can't2"),
            ["slash", "can't", "two"]
        );

        // Undotted vs, cooking fraction units, microseconds vs pronoun `us`, Unix /etc path, OTP & 911
        assert_eq!(verbalized_words("Rust vs C"), ["Rust", "versus", "C"]);
        assert_eq!(verbalized_words("1/2 tsp"), ["one", "half", "teaspoon"]);
        assert_eq!(
            verbalized_words("1 1/2 tbsp"),
            ["one", "and", "a", "half", "tablespoons"]
        );
        assert_eq!(
            verbalized_words("The split is 1/2 us, 1/2 them"),
            ["The", "split", "is", "one", "half", "us", ",", "one", "half", "them"]
        );
        assert_eq!(verbalized_words("12 us"), ["twelve", "microseconds"]);
        assert_eq!(
            verbalized_words("/etc/hosts"),
            ["slash", "ETC", "slash", "hosts"]
        );
        assert_eq!(
            verbalized_words("Your 2FA code is 482917"),
            ["Your", "two", "FA", "code", "is", "four", "eight", "two", "nine", "one", "seven"]
        );
        assert_eq!(
            verbalized_words("Code : 482917"),
            ["Code", ":", "four", "eight", "two", "nine", "one", "seven"]
        );
        assert_eq!(
            verbalized_words("They shipped the code. Is 2026 a leap year?"),
            ["They", "shipped", "the", "code", ".", "Is", "twenty", "twenty", "six", "a", "leap", "year", "?"]
        );
        assert_eq!(
            verbalized_words("Call 911 now"),
            ["Call", "nine", "one", "one", "now"]
        );
        assert_eq!(
            verbalized_words("The call lasted 911 seconds"),
            ["The", "call", "lasted", "nine", "hundred", "eleven", "seconds"]
        );
        assert_eq!(
            verbalized_words("The phone costs 911 dollars"),
            ["The", "phone", "costs", "nine", "hundred", "eleven", "dollars"]
        );
        assert_eq!(
            verbalized_words("911m"),
            ["nine", "hundred", "eleven", "meters"]
        );
        assert_eq!(
            verbalized_words("911 meters"),
            ["nine", "hundred", "eleven", "meters"]
        );
    }

    #[test]
    fn android_real_world_navigation_and_address_normalization() {
        assert_eq!(
            verbalized_words("NE 42nd Ave"),
            ["northeast", "forty", "second", "avenue"]
        );
        assert_eq!(
            verbalized_words("I-95 N toward Exit 12B"),
            ["I", "ninety", "five", "north", "toward", "Exit", "twelve", "B"]
        );
        assert_eq!(
            verbalized_words("I-95 N."),
            ["I", "ninety", "five", "north", "."]
        );
        assert_eq!(
            verbalized_words("Hwy 101 E"),
            ["highway", "one", "hundred", "one", "east"]
        );
        assert_eq!(
            verbalized_words("Hwy. 101 E"),
            ["highway", "one", "hundred", "one", "east"]
        );
        assert_eq!(
            verbalized_words("St. Martin's Blvd"),
            ["saint", "Martin's", "boulevard"]
        );
        assert_eq!(
            verbalized_words("Dr. MLK Jr. Pkwy"),
            ["doctor", "MLK", "junior", "parkway"]
        );
        assert_eq!(verbalized_words("Main Rd"), ["Main", "road"]);
        assert_eq!(verbalized_words("Apt 4B"), ["apartment", "four", "B"]);
        assert_eq!(verbalized_words("Apt. 4B"), ["apartment", "four", "B"]);
        assert_eq!(verbalized_words("Ste. 200"), ["suite", "two", "hundred"]);
        assert_eq!(
            verbalized_words("Turn into the right lane 100m before the exit"),
            ["Turn", "into", "the", "right", "lane", "one", "hundred", "meters", "before", "the", "exit"]
        );
        // Negative guards: Ave Maria, Sault Ste. Marie, state postal codes + ZIP, and 512B byte size stay intact
        assert_eq!(verbalized_words("Ave Maria"), ["Ave", "Maria"]);
        assert_eq!(verbalized_words("Sing Ave Maria"), ["Sing", "Ave", "Maria"]);
        assert_eq!(verbalized_words("Sault Ste. Marie"), ["Sault", "Ste", ".", "Marie"]);
        assert_eq!(verbalized_words("Omaha, NE"), ["Omaha", ",", "NE"]);
        assert_eq!(
            verbalized_words("Omaha, NE 68102"),
            ["Omaha", ",", "NE", "sixty", "eight", "thousand", "one", "hundred", "two"]
        );
        assert_eq!(verbalized_words("Hartford, CT."), ["Hartford", ",", "CT", "."]);
        assert_eq!(
            verbalized_words("512B"),
            ["five", "hundred", "twelve", "bytes"]
        );
    }

    #[test]
    fn android_real_world_round2_edge_cases() {
        // Wrapper-stripping IPv6 URLs and symbol-bearing filenames must never emit UNKNOWN_PHONEMES.
        assert_eq!(
            verbalized_words("(http://[::1])."),
            ["HTTP", "double", "colon", "one", "."]
        );
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())
            .expect("load fixture");
        for sample in ["(http://[::1]).", "app.$.apk...", &"]...".repeat(2000)] {
            let t0 = Instant::now();
            let ipa = fe.phonemize(sample).expect("phonemize");
            assert!(
                t0.elapsed().as_millis() < 200,
                "slow phonemize on len {}",
                sample.len()
            );
            assert!(
                !ipa.contains(super::pronounce::UNKNOWN_PHONEMES),
                "unexpected UNKNOWN_PHONEMES on {sample:?}: {ipa:?}"
            );
        }

        // Address prose & proper-name guards plus undotted `Main St`.
        assert_eq!(
            verbalized_words("That was apt. She nodded."),
            ["That", "was", "apt", ".", "She", "nodded", "."]
        );
        assert_eq!(
            verbalized_words("I love Ave Maria's melody."),
            ["I", "love", "Ave", "Maria's", "melody", "."]
        );
        assert_eq!(verbalized_words("Main St"), ["Main", "street"]);
        assert_eq!(
            verbalized_words("Main St, Seattle"),
            ["Main", "street", ",", "Seattle"]
        );
        assert_eq!(verbalized_words("Visit St John"), ["Visit", "saint", "John"]);

        // OTP cues must never cross ellipses or closing quotes after sentence punctuation.
        assert_eq!(
            verbalized_words("They shipped the code… 2026 was different."),
            ["They", "shipped", "the", "code", ".", ".", ".", "twenty", "twenty", "six", "was", "different", "."]
        );
        assert_eq!(
            verbalized_words("They shipped the code.” Is 2026 a leap year?"),
            ["They", "shipped", "the", "code", ".", "Is", "twenty", "twenty", "six", "a", "leap", "year", "?"]
        );

        // Emergency 911 lookback must not rewrite counts like `The emergency room treated 911 patients.`
        assert_eq!(
            verbalized_words("The emergency room treated 911 patients."),
            ["The", "emergency", "room", "treated", "nine", "hundred", "eleven", "patients", "."]
        );
        assert_eq!(
            verbalized_words("911 emergency"),
            ["nine", "one", "one", "emergency"]
        );

        // Full SemVer 2.0 forms & invalid double-plus rejection.
        assert_eq!(
            verbalized_words("1.2.3-1+build.4"),
            ["one", "point", "two", "point", "three", "one", "plus", "build", "four"]
        );
        assert_eq!(
            verbalized_words("1.2.3+build.4"),
            ["one", "point", "two", "point", "three", "plus", "build", "four"]
        );
        let bad_semver = verbalized_words("1.2.3-rc1++foo");
        assert!(
            !bad_semver.iter().any(|w| w == "point"),
            "invalid double `+` SemVer must be rejected by SemVer parser: {bad_semver:?}"
        );

        // Memory block byte size, attached vulgar fraction units, and signed percent ranges.
        assert_eq!(
            verbalized_words("Allocate a memory block 512B long."),
            ["Allocate", "a", "memory", "block", "five", "hundred", "twelve", "bytes", "long", "."]
        );
        assert_eq!(verbalized_words("½tsp"), ["one", "half", "teaspoon"]);
        assert_eq!(
            verbalized_words("1½tsp"),
            ["one", "and", "a", "half", "teaspoons"]
        );
        assert_eq!(
            verbalized_words("-5--1%"),
            ["minus", "five", "to", "minus", "one", "percent"]
        );
    }

    #[test]
    fn android_real_world_round3_edge_cases() {
        // Malformed bracketed IPv6 URL must never panic; bracketed IPv6 URL with port preserves port.
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())
            .expect("load fixture");
        let malformed = fe.phonemize("[http://[.").expect("malformed URL must not panic");
        assert!(malformed.chars().all(|c| PHONE_SYMBOLS.contains(c)));
        assert_eq!(
            verbalized_words("[http://[::1]:8080]"),
            [
                "HTTP", "double", "colon", "one", "colon", "eight", "zero", "eight", "zero"
            ]
        );

        // Prose `apt. A ...`, address `123 Main St Seattle WA 98101`, and `ACME CO. LTD.`.
        assert_eq!(
            verbalized_words("That was apt. A few people agreed."),
            ["That", "was", "apt", ".", "A", "few", "people", "agreed", "."]
        );
        assert_eq!(
            verbalized_words("123 Main St Seattle"),
            ["one", "hundred", "twenty", "three", "Main", "street", "Seattle"]
        );
        assert_eq!(
            verbalized_words("ACME CO. LTD."),
            ["ACME", "company", "limited"]
        );
        assert_eq!(verbalized_words("Denver, CO."), ["Denver", ",", "CO", "."]);

        // OTP cue must not override count nouns; 911 past-tense & comma boundary.
        assert_eq!(
            verbalized_words("The code is 1024 lines long."),
            ["The", "code", "is", "one", "thousand", "twenty", "four", "lines", "long", "."]
        );
        assert_eq!(
            verbalized_words("I called 911 for help"),
            ["I", "called", "nine", "one", "one", "for", "help"]
        );
        assert_eq!(
            verbalized_words("During the emergency, 911 residents evacuated"),
            ["During", "the", "emergency", ",", "nine", "hundred", "eleven", "residents", "evacuated"]
        );

        // SemVer 2.0.0 dot-separated numeric prerelease, signed singular unit, and attached slash fraction unit.
        assert_eq!(
            verbalized_words("1.0.0-0.3.7"),
            ["one", "point", "zero", "point", "zero", "zero", "three", "seven"]
        );
        assert_eq!(
            verbalized_words("+1°C"),
            ["plus", "one", "degree", "Celsius"]
        );
        assert_eq!(verbalized_words("1/2tsp"), ["one", "half", "teaspoon"]);
        assert_eq!(
            verbalized_words("1 1/2tsp"),
            ["one", "and", "a", "half", "teaspoons"]
        );
    }

    #[test]
    fn android_real_world_round4_edge_cases() {
        // Wrapped punctuation must never emit UNKNOWN_PHONEMES.
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())
            .expect("load fixture");
        let wrapped = fe.phonemize("('-').").expect("wrapped punct must not fail");
        assert!(
            !wrapped.contains(super::pronounce::UNKNOWN_PHONEMES),
            "wrapped punctuation emitted UNKNOWN_PHONEMES: {wrapped:?}"
        );

        // Prose `apt. 2 ...`, parenthesized `Apt. (4B).`, `Hartford CT.`, `Ave Verum Corpus`, `123 Main St. Seattle`.
        assert_eq!(
            verbalized_words("That was apt. 2 more people agreed."),
            ["That", "was", "apt", ".", "two", "more", "people", "agreed", "."]
        );
        assert_eq!(
            verbalized_words("Visit Apt. (4B)."),
            ["Visit", "apartment", "four", "B", "."]
        );
        assert_eq!(
            verbalized_words("Send this to Hartford CT."),
            ["Send", "this", "to", "Hartford", "CT", "."]
        );
        assert_eq!(
            verbalized_words("Play Ave Verum Corpus."),
            ["Play", "Ave", "Verum", "Corpus", "."]
        );
        assert_eq!(
            verbalized_words("123 Main St. Seattle"),
            ["one", "hundred", "twenty", "three", "Main", "street", "Seattle"]
        );

        // Plural count nouns block OTP/911 digit-by-digit; `Call us at 911.` reads `nine one one`; `table 512B` reads `bytes`.
        assert_eq!(
            verbalized_words("The code is 1024 characters long."),
            ["The", "code", "is", "one", "thousand", "twenty", "four", "characters", "long", "."]
        );
        assert_eq!(
            verbalized_words("He called 911 residents to warn them."),
            ["He", "called", "nine", "hundred", "eleven", "residents", "to", "warn", "them", "."]
        );
        assert_eq!(
            verbalized_words("Call us at 911."),
            ["Call", "us", "at", "nine", "one", "one", "."]
        );
        assert_eq!(
            verbalized_words("The log contains a table 512B long."),
            ["The", "log", "contains", "a", "table", "five", "hundred", "twelve", "bytes", "long", "."]
        );

        // SemVer consecutive hyphens and signed attached slash fraction.
        assert_eq!(
            verbalized_words("1.2.3-rc--1"),
            ["one", "point", "two", "point", "three", "RC", "one"]
        );
        assert_eq!(
            verbalized_words("+1/2tsp"),
            ["plus", "one", "half", "teaspoon"]
        );
        // Round 5 refinements: `Exit 7 toward St. Louis.`, `qexa4829`, `unlocks`, `allocation unit 512B`.
        assert_eq!(
            verbalized_words("Take Exit 7 toward St. Louis."),
            ["Take", "Exit", "seven", "toward", "saint", "Louis", "."]
        );
        assert_eq!(
            verbalized_words("Your verification code is qexa4829."),
            ["Your", "verification", "code", "is", "QEXA", "four", "eight", "two", "nine", "."]
        );
        assert_eq!(
            verbalized_words("Your code 482917 unlocks the door."),
            ["Your", "code", "four", "eight", "two", "nine", "one", "seven", "unlocks", "the", "door", "."]
        );
        assert_eq!(
            verbalized_words("The allocation unit 512B is too small."),
            ["The", "allocation", "unit", "five", "hundred", "twelve", "bytes", "is", "too", "small", "."]
        );
        assert_eq!(
            verbalized_words("Call 911; patients can wait here"),
            ["Call", "nine", "one", "one", ";", "patients", "can", "wait", "here"]
        );
        assert_eq!(
            verbalized_words("Visit Apt. “B”."),
            ["Visit", "apartment", "B", "."]
        );
    }

    #[test]
    fn greek_prose_is_skipped_while_math_and_science_symbols_stay_spoken() {
        // Bilingual Greek + English emergency alert: Greek prose words (including apostrophes and
        // hyphenated Greek-English joins) must be skipped cleanly instead of spelling letter names.
        let gr_alert = "Πολιτική Προστασία 29-11-2026 22:25. Λόγω έντονων καιρικών φαινομένων \
            καθ'όλη τη διάρκεια της Δευτέρας. Ακολουθείτε τις οδηγίες των Αρχών. \
            Civil Protection. Due to severe weather conditions, limit your movements. \
            Οδηγίες αυτοπροστασίας-Protective action guidelines: https://civilprotection.gov.gr/112";
        let words = verbalized_words(gr_alert);
        for forbidden in ["pi", "omicron", "lambda", "iota", "tau", "kappa", "alpha", "sigma"] {
            assert!(
                !words.iter().any(|w| w.eq_ignore_ascii_case(forbidden)),
                "Greek prose leaked letter name {forbidden:?} in {words:?}"
            );
        }
        assert!(words.contains(&"Civil".to_owned()), "missing English body: {words:?}");
        assert!(
            words.contains(&"Protective".to_owned()),
            "missing hyphen-joined English word: {words:?}"
        );
        assert!(
            words.contains(&"guidelines".to_owned()),
            "missing guidelines word: {words:?}"
        );

        // Greek-only prose, elisions, internal/standalone punctuation, and hyphenated Greek+digits skip cleanly.
        assert_eq!(verbalized_words("Πολιτική Προστασία."), Vec::<String>::new());
        assert_eq!(verbalized_words("ο καιρός ή η θάλασσα"), Vec::<String>::new());
        assert_eq!(verbalized_words("η\u{0301}"), Vec::<String>::new());
        assert_eq!(verbalized_words("Ναι,ναι."), Vec::<String>::new());
        assert_eq!(verbalized_words("Ναι,η θάλασσα."), Vec::<String>::new());
        assert_eq!(verbalized_words("Ναι—η θάλασσα."), Vec::<String>::new());
        assert_eq!(verbalized_words("Δρ. Γεωργίου."), Vec::<String>::new());
        assert_eq!(verbalized_words("ΔΕ ΘΑ ΒΡΕΞΕΙ."), Vec::<String>::new());
        assert_eq!(verbalized_words("αρχεία/αναφορά"), Vec::<String>::new());
        assert_eq!(verbalized_words("Ναι/Όχι/Ίσως"), Vec::<String>::new());
        assert_eq!(verbalized_words("Ναι / Όχι / Ίσως"), Vec::<String>::new());
        assert_eq!(verbalized_words("Ναι — ναι."), Vec::<String>::new());
        assert_eq!(verbalized_words("Ναι !"), Vec::<String>::new());
        assert_eq!(verbalized_words("Ναι !!!"), Vec::<String>::new());
        assert_eq!(
            verbalized_words("Βροχή και +5°C."),
            ["plus", "five", "degrees", "Celsius", "."]
        );
        assert_eq!(
            verbalized_words("Wait, (Ελληνικά). Stay inside."),
            ["Wait", ",", ".", "Stay", "inside", "."]
        );
        assert_eq!(
            verbalized_words("Ready, (Ελληνικά)?"),
            ["Ready", ",", "?"]
        );
        assert_eq!(
            verbalized_words("Are you ready — (Ελληνικά)?"),
            ["Are", "you", "ready", "—", "?"]
        );
        assert_eq!(verbalized_words("— Wait."), ["—", "Wait", "."]);
        assert_eq!(verbalized_words("—Wait."), ["—", "Wait", "."]);
        assert_eq!(verbalized_words("— Wait. Ελληνικά."), ["—", "Wait", "."]);
        assert_eq!(
            verbalized_words("All clear! ΚΙΝΔΥΝΟΣ! Stay inside."),
            ["All", "clear", "!", "Stay", "inside", "."]
        );
        assert_eq!(verbalized_words("σ’αγαπώ."), Vec::<String>::new());
        assert_eq!(verbalized_words("σ’ αγαπώ."), Vec::<String>::new());
        assert_eq!(verbalized_words("μ’ αρέσει."), Vec::<String>::new());
        assert_eq!(
            verbalized_words("ο-καιρός-2026"),
            ["two", "zero", "two", "six"]
        );

        // Consecutive punctuation and sentence-final dots after skipped parentheticals stay intact.
        assert_eq!(
            verbalized_words("Wait…what?"),
            ["Wait", ".", ".", ".", "what", "?"]
        );
        assert_eq!(
            verbalized_words("Leave now (立即撤离). Stay inside."),
            ["Leave", "now", ".", "Stay", "inside", "."]
        );
        assert_eq!(
            verbalized_words("Leave now, (立即撤离). Stay inside."),
            ["Leave", "now", ",", ".", "Stay", "inside", "."]
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn greek_math_paths_and_hyphenated_spans_stay_intact() {
        // Standalone Greek math/science symbols remain spoken even near Greek prose or with math accents.
        assert_eq!(
            verbalized_words("Κείμενο.\nΔx = 5"),
            ["delta", "x", "equals", "five"]
        );
        assert_eq!(
            verbalized_words("Κείμενο—Δx = 5"),
            ["delta", "x", "equals", "five"]
        );
        assert_eq!(
            verbalized_words("Κείμενο\u{037E} Η = 1"),
            ["eta", "equals", "one"]
        );
        assert_eq!(
            verbalized_words("Κείμενο\u{00B7} Η = 1"),
            ["eta", "equals", "one"]
        );
        assert_eq!(
            verbalized_words("Κείμενο—Δx-USB = 5"),
            ["delta", "x", "USB", "equals", "five"]
        );
        assert_eq!(
            verbalized_words("ΝΑΙ—Δx = 5"),
            ["delta", "x", "equals", "five"]
        );
        assert_eq!(
            verbalized_words("10 Ω Ελληνικά."),
            ["ten", "omega", "."]
        );
        assert_eq!(
            verbalized_words("ΔΔG = 5"),
            ["delta", "delta", "G", "equals", "five"]
        );
        assert_eq!(
            verbalized_words("Δθ = 1"),
            ["delta", "theta", "equals", "one"]
        );
        assert_eq!(
            verbalized_words("Δε = 0.002"),
            ["delta", "epsilon", "equals", "zero", "point", "zero", "zero", "two"]
        );
        assert_eq!(
            verbalized_words("Δρ = 5"),
            ["delta", "rho", "equals", "five"]
        );
        assert_eq!(
            verbalized_words("αβ = γ"),
            ["alpha", "beta", "equals", "gamma"]
        );
        assert_eq!(
            verbalized_words("αβ =γ"),
            ["alpha", "beta", "equals", "gamma"]
        );
        assert_eq!(
            verbalized_words("αβ≈γ"),
            ["alpha", "beta", "approximately", "gamma"]
        );
        assert_eq!(
            verbalized_words("αβ−γδ = 1"),
            ["alpha", "beta", "gamma", "delta", "equals", "one"]
        );
        assert_eq!(
            verbalized_words("αβ−γδ=1"),
            ["alpha", "beta", "gamma", "delta", "equals", "one"]
        );
        assert_eq!(
            verbalized_words("αβ−2 = γδ"),
            ["alpha", "beta", "two", "equals", "gamma", "delta"]
        );
        assert_eq!(
            verbalized_words("αβ + γδ = 1"),
            ["alpha", "beta", "plus", "gamma", "delta", "equals", "one"]
        );
        assert_eq!(
            verbalized_words("αβγδ=1"),
            ["alpha", "beta", "gamma", "delta", "equals", "one"]
        );
        assert_eq!(
            verbalized_words("10 μΩ"),
            ["ten", "mu", "omega"]
        );
        assert_eq!(
            verbalized_words("AB-001X®"),
            ["AB", "zero", "zero", "one", "X", "registered"]
        );
        assert_eq!(
            verbalized_words("αβ/γδ/δε2"),
            [
                "alpha", "beta", "slash", "gamma", "delta", "slash", "delta", "epsilon", "two"
            ]
        );
        assert_eq!(
            verbalized_words("η αβ = 1"),
            ["eta", "alpha", "beta", "equals", "one"]
        );
        assert_eq!(
            verbalized_words("α′β′ = 1"),
            ["alpha", "beta", "equals", "one"]
        );
        assert_eq!(
            verbalized_words("α′Δθ"),
            ["alpha", "delta", "theta"]
        );
        assert_eq!(verbalized_words("θ\u{20D7} = 1"), ["theta", "equals", "one"]);
        assert_eq!(verbalized_words("θ\u{0308} = 1"), ["theta", "equals", "one"]);
        assert_eq!(
            verbalized_words("https://example.org/αβ/112"),
            [
                "HTTPS", "example", "dot", "org", "slash", "alpha", "beta", "slash", "one", "one",
                "two"
            ]
        );
        assert_eq!(
            verbalized_words("https://example.org/αβ007x"),
            [
                "HTTPS", "example", "dot", "org", "slash", "alpha", "beta", "zero", "zero",
                "seven", "X"
            ]
        );
        assert_eq!(
            verbalized_words("αβ.gr/γδ"),
            ["alpha", "beta", "dot", "GR", "slash", "gamma", "delta"]
        );
        assert_eq!(
            verbalized_words("αβ.txt"),
            ["alpha", "beta", "dot", "TXT"]
        );
        assert_eq!(
            verbalized_words("αβ/γδ/112"),
            [
                "alpha", "beta", "slash", "gamma", "delta", "slash", "one", "one", "two"
            ]
        );
        assert_eq!(
            verbalized_words("αβ2x/γδ/112"),
            [
                "alpha", "beta", "two", "X", "slash", "gamma", "delta", "slash", "one", "one",
                "two"
            ]
        );
        assert_eq!(
            verbalized_words("π ≈ 3.14"),
            ["pi", "approximately", "three", "point", "one", "four"]
        );
        assert_eq!(
            verbalized_words("α + β = γ"),
            ["alpha", "plus", "beta", "equals", "gamma"]
        );
        assert_eq!(verbalized_words("Δx"), ["delta", "x"]);
        assert_eq!(verbalized_words("10 Ω"), ["ten", "omega"]);
        assert_eq!(verbalized_words("5 μm"), ["five", "mu", "m"]);
        assert_eq!(verbalized_words("5 µs"), ["five", "microseconds"]);
        assert_eq!(verbalized_words("γ-ray"), ["gamma", "ray"]);

        // Hyphenated Greek-English joins and codes keep anchors strictly on the spoken parts.
        let lex = minimal_lexicon();
        let mut fe = EnglishFrontend::from_lexicon_bytes(lex.encoded(), &v2_blank_fixture())
            .expect("load fixture");
        let mut g2p_cache = G2pCache::default();
        let joined = "Γεια-Protective";
        let aligned = fe
            .phonemize_checked_aligned_prestripped_with_cache(joined, &mut g2p_cache, None)
            .expect("aligned");
        assert_eq!(aligned.anchors.len(), 1);
        assert_eq!(
            &joined[aligned.anchors[0].byte_start..aligned.anchors[0].byte_end],
            "Protective"
        );
        let code_usb = "Γεια-USB";
        let aligned_usb = fe
            .phonemize_checked_aligned_prestripped_with_cache(code_usb, &mut g2p_cache, None)
            .expect("aligned usb");
        assert_eq!(aligned_usb.anchors.len(), 1);
        assert_eq!(
            &code_usb[aligned_usb.anchors[0].byte_start..aligned_usb.anchors[0].byte_end],
            "USB"
        );
        let code_plus = "Ναι-USB+2";
        let aligned_plus = fe
            .phonemize_checked_aligned_prestripped_with_cache(code_plus, &mut g2p_cache, None)
            .expect("aligned plus");
        assert_eq!(aligned_plus.anchors.len(), 1);
        assert_eq!(
            &code_plus[aligned_plus.anchors[0].byte_start..aligned_plus.anchors[0].byte_end],
            "USB+2"
        );
        let code_eq = "Ναι-USB=2";
        let aligned_eq = fe
            .phonemize_checked_aligned_prestripped_with_cache(code_eq, &mut g2p_cache, None)
            .expect("aligned eq");
        assert_eq!(aligned_eq.anchors.len(), 1);
        assert_eq!(
            &code_eq[aligned_eq.anchors[0].byte_start..aligned_eq.anchors[0].byte_end],
            "USB=2"
        );
        let code_multi = "Γεια-Protective-2026";
        let aligned_multi = fe
            .phonemize_checked_aligned_prestripped_with_cache(code_multi, &mut g2p_cache, None)
            .expect("aligned multi");
        assert_eq!(
            aligned_multi
                .anchors
                .iter()
                .map(|a| &code_multi[a.byte_start..a.byte_end])
                .collect::<Vec<_>>(),
            ["Protective", "2026"]
        );
    }
}
