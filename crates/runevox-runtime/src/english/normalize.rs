//! Stage 1: Linear zero-regex Unicode normalization, semiotic scanning, and word-level verbalization.

use std::net::Ipv6Addr;
use std::str::FromStr;

use runevox_model::text_frontend::PackedLexicon;

use super::SlashDateOrder;
use super::chars::{
    MAX_COMBINING_PER_BASE, emoji_name, fold_fullwidth, fold_latin_to_ascii, greek_letter_name,
    is_combining_mark, is_emoji_base, is_greek_letter, is_greek_prose_combining_mark,
    is_invisible_control, is_skin_tone_modifier, regional_indicator_letter, subscript_digit,
    superscript_digit, unicode_decimal_digit, vulgar_fraction,
};
use super::disambiguate::{HomographRole, TAG_NOUN, TAG_NUM, TAG_PROPN, TAG_PUNCT};
use super::pronounce::{JoinMode, PronounceMode, SpokenItem};
use super::tables::{
    MONTH_NAMES, abbreviation_expansion, brand_split, currency_info, file_extension_spell_mode,
    is_designator_cue, is_digit_code_cue, is_lowercase_spelled_acronym, is_short_english_word,
    is_silent_period_abbreviation, is_spelled_acronym, is_version_cue, is_vowelless_interjection,
    is_word_acronym, mixed_case_tech_acronym, month_expansion, owned_ipa, standalone_symbol_name,
    tld_spell_mode, unit_words,
};
use crate::english_numbers::{NumberStyle, number_to_words};

/// Hard cap on spoken items emitted per raw chunk to guard against adversarial amplification.
pub(crate) const MAX_SPOKEN_PER_CHUNK: usize = 64;
/// Hard cap on raw chunk length before opaque splitting.
pub(crate) const MAX_CHUNK_BYTES: usize = 128;
/// Hard cap on URL/path segments verbalized per token.
pub(crate) const MAX_URL_SEGMENTS: usize = 16;
/// Largest integer length covered by the English number scales (through quadrillions).
const MAX_NUMBER_DIGITS: usize = 18;

/// One whitespace-delimited source chunk retained for token-trace and range attribution.
#[derive(Clone, Debug)]
pub(crate) struct SourceChunk {
    pub(crate) text: String,
    pub(crate) orig_start: usize,
    pub(crate) orig_end: usize,
    pub(crate) char_spans: Vec<(usize, usize)>,
}

/// Output of Stage 1: ordered spoken items plus source-chunk metadata for tracing.
pub(crate) struct NormalizedPlan {
    pub(crate) items: Vec<SpokenItem>,
    pub(crate) chunks: Vec<SourceChunk>,
    pub(crate) hit_limit: bool,
}

#[cfg(test)]
pub(super) fn normalize_and_verbalize(text: &str, lexicon: &PackedLexicon) -> NormalizedPlan {
    normalize_window(text, lexicon, SlashDateOrder::default(), true, None)
}

/// Runs Stage 1 over one bounded window, optionally projecting prestripped text through
/// the caller's Markdown link map at the window's starting byte offset.
pub(super) fn normalize_window(
    text: &str,
    lexicon: &PackedLexicon,
    slash_date_order: SlashDateOrder,
    strip_links: bool,
    outer_link_map: Option<(&crate::phrase_split::MarkdownLinkMap, usize)>,
) -> NormalizedPlan {
    let (cleaned, char_spans) =
        preprocess_unicode_and_links_mapped(text, strip_links, outer_link_map);
    let chunks = split_whitespace_chunks(&cleaned, &char_spans);
    let phrase_shouts = compute_phrase_shout_flags(&chunks);

    let mut ctx = EmitCtx {
        items: Vec::with_capacity(chunks.len() * 2),
        lexicon,
        slash_date_order,
        next_compound_id: 1,
        hit_limit: false,
        chunk_skipped_greek: false,
        last_chunk_skipped_greek: false,
    };

    let mut i = 0;
    let mut group_id = 1_u32;
    while i < chunks.len() {
        let shout = phrase_shouts[i];
        let prev_lower = i
            .checked_sub(1)
            .map(|p| strip_wrappers(&chunks[p].text).1.to_ascii_lowercase());
        let next_chunk = chunks.get(i + 1).map(|c| c.text.as_str());
        let following_chunk = chunks.get(i + 2).map(|c| c.text.as_str());

        let items_before = ctx.items.len();
        ctx.chunk_skipped_greek = false;
        let consumed = verbalize_at(
            &mut ctx,
            &chunks,
            i,
            shout,
            prev_lower.as_deref(),
            next_chunk,
            following_chunk,
        )
        .max(1);
        let last_chunk_idx = (i + consumed - 1).min(chunks.len() - 1);
        let group_span = (chunks[i].orig_start, chunks[last_chunk_idx].orig_end);
        for item in &mut ctx.items[items_before..] {
            item.group_id = group_id;
            item.group_span = group_span;
        }
        if ctx.chunk_skipped_greek || ctx.last_chunk_skipped_greek {
            let chunk_emitted_spoken = ctx.items[items_before..]
                .iter()
                .any(|item| !matches!(item.mode, PronounceMode::Prosody(_)));
            if chunk_emitted_spoken {
                ctx.last_chunk_skipped_greek = false;
            } else if ctx.chunk_skipped_greek {
                ctx.last_chunk_skipped_greek = true;
            }
        }
        group_id = group_id.wrapping_add(1).max(1);
        i += consumed;
    }

    NormalizedPlan {
        items: ctx.items,
        chunks,
        hit_limit: ctx.hit_limit,
    }
}

struct EmitCtx<'a> {
    items: Vec<SpokenItem>,
    lexicon: &'a PackedLexicon,
    slash_date_order: SlashDateOrder,
    next_compound_id: u32,
    hit_limit: bool,
    chunk_skipped_greek: bool,
    last_chunk_skipped_greek: bool,
}

impl EmitCtx<'_> {
    fn has_spoken(&self) -> bool {
        self.items
            .iter()
            .any(|item| !matches!(item.mode, PronounceMode::Prosody(_)))
    }

    fn alloc_compound_id(&mut self) -> u32 {
        let id = self.next_compound_id;
        self.next_compound_id = self.next_compound_id.wrapping_add(1).max(1);
        id
    }

    fn push_word(&mut self, text: impl Into<String>, src_idx: usize, join: JoinMode) {
        let s = text.into();
        if s.is_empty() {
            return;
        }
        self.items.push(SpokenItem {
            text: s,
            case_stress: None,
            mode: PronounceMode::Lexical,
            join,
            src_idx,
            group_id: 0,
            group_span: (0, 0),
            sub_span: None,
            tag_id: TAG_NOUN,
            role: None,
            spell_plural: false,
            compound_group: None,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn push_word_with_tag(
        &mut self,
        text: impl Into<String>,
        src_idx: usize,
        join: JoinMode,
        tag_id: u8,
        case_stress: Option<f64>,
        role: Option<HomographRole>,
        compound_group: Option<u32>,
    ) {
        let s = text.into();
        if s.is_empty() {
            return;
        }
        self.items.push(SpokenItem {
            text: s,
            case_stress,
            mode: PronounceMode::Lexical,
            join,
            src_idx,
            group_id: 0,
            group_span: (0, 0),
            sub_span: None,
            tag_id,
            role,
            spell_plural: false,
            compound_group,
        });
    }

    fn push_words_phrase(&mut self, phrase: &str, src_idx: usize, tag_id: u8) {
        for part in phrase.split_whitespace() {
            if let Some((left, right)) = part.split_once('-') {
                // Keep compound number hyphenation clean with separate spoken words for natural prosody.
                self.push_word_with_tag(left, src_idx, JoinMode::Space, tag_id, None, None, None);
                self.push_word_with_tag(right, src_idx, JoinMode::Space, tag_id, None, None, None);
            } else {
                self.push_word_with_tag(part, src_idx, JoinMode::Space, tag_id, None, None, None);
            }
        }
    }

    fn push_spell(&mut self, letters: impl Into<String>, src_idx: usize, plural: bool) {
        let s = letters.into();
        if s.is_empty() {
            return;
        }
        self.items.push(SpokenItem {
            text: s,
            case_stress: None,
            mode: PronounceMode::Spell,
            join: JoinMode::Space,
            src_idx,
            group_id: 0,
            group_span: (0, 0),
            sub_span: None,
            tag_id: TAG_PROPN,
            role: None,
            spell_plural: plural,
            compound_group: None,
        });
    }

    fn push_owned(&mut self, ipa: &'static str, orig: impl Into<String>, src_idx: usize) {
        self.items.push(SpokenItem {
            text: orig.into(),
            case_stress: None,
            mode: PronounceMode::Owned(ipa),
            join: JoinMode::Space,
            src_idx,
            group_id: 0,
            group_span: (0, 0),
            sub_span: None,
            tag_id: TAG_NOUN,
            role: None,
            spell_plural: false,
            compound_group: None,
        });
    }

    fn push_prosody(&mut self, ch: char, src_idx: usize) {
        self.items.push(SpokenItem {
            text: ch.to_string(),
            case_stress: None,
            mode: PronounceMode::Prosody(ch),
            join: JoinMode::Space,
            src_idx,
            group_id: 0,
            group_span: (0, 0),
            sub_span: None,
            tag_id: TAG_PUNCT,
            role: None,
            spell_plural: false,
            compound_group: None,
        });
    }
}

/// Stage 0: Linear UTF-8 cleanup — strips controls/bidi/Zalgo, folds fullwidth & Unicode digits,
/// unifies quotes/dashes, and strips markdown `[label](url)` links without regex, recording each
/// cleaned scalar's originating byte span `(orig_start, orig_end)` in `input`.
#[allow(clippy::too_many_lines)]
fn preprocess_unicode_and_links_mapped(
    input: &str,
    strip_links: bool,
    outer_link_map: Option<(&crate::phrase_split::MarkdownLinkMap, usize)>,
) -> (String, Vec<(usize, usize)>) {
    let (stripped_links, owned_link_map) = if strip_links {
        crate::phrase_split::strip_markdown_links_mapped(input)
    } else {
        (
            std::borrow::Cow::Borrowed(input),
            crate::phrase_split::MarkdownLinkMap::default(),
        )
    };
    let (link_map, base_offset) = match outer_link_map {
        Some((map, off)) if !strip_links => (map, off),
        _ => (&owned_link_map, 0),
    };
    let mut out = String::with_capacity(stripped_links.len());
    let mut char_spans: Vec<(usize, usize)> = Vec::with_capacity(stripped_links.len());
    let mut combining_run = 0_usize;
    let mut last_non_ws_idx: Option<usize> = None;

    let push_ch = |out: &mut String,
                   spans: &mut Vec<(usize, usize)>,
                   last_non_ws: &mut Option<usize>,
                   c: char,
                   span: (usize, usize)| {
        out.push(c);
        spans.push(span);
        *last_non_ws = if c.is_whitespace() {
            None
        } else {
            Some(spans.len() - 1)
        };
    };
    let push_str = |out: &mut String,
                    spans: &mut Vec<(usize, usize)>,
                    last_non_ws: &mut Option<usize>,
                    s: &str,
                    span: (usize, usize)| {
        for c in s.chars() {
            push_ch(out, spans, last_non_ws, c, span);
        }
    };

    for (byte_idx, ch) in stripped_links.char_indices() {
        let span = link_map.map_byte_range(
            base_offset + byte_idx,
            base_offset + byte_idx + ch.len_utf8(),
        );
        if is_invisible_control(ch) || is_skin_tone_modifier(ch) {
            if let Some(last) = last_non_ws_idx
                && span.0 <= char_spans[last].1
            {
                char_spans[last].1 = char_spans[last].1.max(span.1);
            }
            continue;
        }
        if is_combining_mark(ch) {
            if let Some(last) = last_non_ws_idx
                && span.0 <= char_spans[last].1
            {
                char_spans[last].1 = char_spans[last].1.max(span.1);
            }
            if combining_run < MAX_COMBINING_PER_BASE {
                combining_run += 1;
                // Drop combining marks on ASCII Latin bases so `cafe\u{0301}` becomes `cafe`.
                if !out.ends_with(|c: char| c.is_ascii_alphabetic()) {
                    push_ch(&mut out, &mut char_spans, &mut last_non_ws_idx, ch, span);
                }
            }
            continue;
        }
        combining_run = 0;

        if ch.is_control() {
            if matches!(ch, '\n' | '\r' | '\t') {
                push_ch(&mut out, &mut char_spans, &mut last_non_ws_idx, ' ', span);
            }
            continue;
        }
        if let Some(fw) = fold_fullwidth(ch) {
            push_ch(&mut out, &mut char_spans, &mut last_non_ws_idx, fw, span);
            continue;
        }
        if let Some(d) = unicode_decimal_digit(ch) {
            push_ch(
                &mut out,
                &mut char_spans,
                &mut last_non_ws_idx,
                char::from(b'0' + d),
                span,
            );
            continue;
        }
        if let Some(sd) = subscript_digit(ch) {
            push_ch(&mut out, &mut char_spans, &mut last_non_ws_idx, sd, span);
            continue;
        }
        match ch {
            '‘' | '’' | 'ʼ' | '′' => {
                push_ch(&mut out, &mut char_spans, &mut last_non_ws_idx, '\'', span);
            }
            '“' | '”' | '„' => {
                push_ch(&mut out, &mut char_spans, &mut last_non_ws_idx, '"', span);
            }
            '‐' | '‑' | '‒' | '−' => {
                push_ch(&mut out, &mut char_spans, &mut last_non_ws_idx, '-', span);
            }
            '…' => push_str(&mut out, &mut char_spans, &mut last_non_ws_idx, "...", span),
            '\u{00A0}' | '\u{2000}'..='\u{200B}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => {
                push_ch(&mut out, &mut char_spans, &mut last_non_ws_idx, ' ', span);
            }
            _ => {
                if let Some(folded) = fold_latin_to_ascii(ch) {
                    push_str(
                        &mut out,
                        &mut char_spans,
                        &mut last_non_ws_idx,
                        folded,
                        span,
                    );
                } else {
                    push_ch(&mut out, &mut char_spans, &mut last_non_ws_idx, ch, span);
                }
            }
        }
    }
    (out, char_spans)
}

fn has_span_discontinuity(spans: &[(usize, usize)]) -> bool {
    spans.windows(2).any(|w| w[1].0 > w[0].1)
}

fn contiguous_span(spans: &[(usize, usize)]) -> (usize, usize) {
    let Some(&first) = spans.first() else {
        return (0, 0);
    };
    let mut best = first;
    let mut cur = first;
    for &(start, end) in &spans[1..] {
        if start <= cur.1 {
            cur.1 = cur.1.max(end);
        } else {
            if cur.1.saturating_sub(cur.0) > best.1.saturating_sub(best.0) {
                best = cur;
            }
            cur = (start, end);
        }
    }
    if cur.1.saturating_sub(cur.0) > best.1.saturating_sub(best.0) {
        best = cur;
    }
    best
}

fn split_whitespace_chunks(text: &str, char_spans: &[(usize, usize)]) -> Vec<SourceChunk> {
    let mut chunks = Vec::new();
    let mut iter = text
        .char_indices()
        .zip(char_spans.iter().copied())
        .peekable();
    while let Some(&((start, ch), first_span)) = iter.peek() {
        if ch.is_whitespace() {
            iter.next();
            continue;
        }
        let mut end = start + ch.len_utf8();
        let mut chunk_spans = vec![first_span];
        iter.next();
        while let Some(&((idx, c), span)) = iter.peek() {
            if c.is_whitespace() {
                break;
            }
            end = idx + c.len_utf8();
            chunk_spans.push(span);
            iter.next();
        }
        let (orig_start, orig_end) = contiguous_span(&chunk_spans);
        chunks.push(SourceChunk {
            text: text[start..end].to_owned(),
            orig_start,
            orig_end,
            char_spans: chunk_spans,
        });
    }
    chunks
}

/// Computes phrase-level shout mode (`>= 2` ALL-CAPS words and at least half of alphabetic words
/// in the prosodic phrase are ALL-CAPS), so `WARNING: LOW BATTERY.` speaks as ordinary English.
fn compute_phrase_shout_flags(chunks: &[SourceChunk]) -> Vec<bool> {
    let mut flags = vec![false; chunks.len()];
    let mut start = 0;
    while start < chunks.len() {
        let mut end = start;
        while end < chunks.len() {
            let t = chunks[end].text.as_str();
            end += 1;
            if t == "•" || t.ends_with(['.', '!', '?', ';']) {
                break;
            }
        }
        let mut alpha_multi = 0_usize;
        let mut upper_multi = 0_usize;
        for c in &chunks[start..end] {
            let (_, core, _) = strip_wrappers(&c.text);
            if core.len() >= 2 && core.bytes().all(|b| b.is_ascii_alphabetic()) {
                alpha_multi += 1;
                if core.bytes().all(|b| b.is_ascii_uppercase()) {
                    upper_multi += 1;
                }
            }
        }
        let is_shout = upper_multi >= 2 && upper_multi * 2 >= alpha_multi;
        for f in &mut flags[start..end] {
            *f = is_shout;
        }
        start = end;
    }
    flags
}

/// Strips leading/trailing wrapper & sentence punctuation from a raw chunk, returning
/// `(leading_punct, core, trailing_punct)`.
fn strip_wrappers(raw: &str) -> (&str, &str, &str) {
    let mut start = 0;
    let mut end = raw.len();
    while start < end {
        let Some(ch) = raw[start..end].chars().next() else {
            break;
        };
        if matches!(ch, '(' | '[' | '{' | '"' | '«') {
            start += ch.len_utf8();
        } else {
            break;
        }
    }
    let mut ipv6_host_close: Option<Option<usize>> = None;
    while end > start {
        let Some(ch) = raw[start..end].chars().next_back() else {
            break;
        };
        if ch == ']' {
            let close_pos = *ipv6_host_close.get_or_insert_with(|| {
                let slice = &raw[start..end];
                let pos = slice.find("://[")?;
                let after_start = start + pos + 4;
                let rel_close = raw[after_start..end].find(']')?;
                (rel_close > 0).then_some(after_start + rel_close)
            });
            if close_pos == Some(end - 1) {
                // Preserve closing bracket of a bare bracketed-IPv6 URL (`http://[::1]`),
                // while still stripping outer wrappers on `[http://[::1]:8080]`.
                break;
            }
        }
        if matches!(
            ch,
            ')' | ']' | '}' | '"' | '»' | ',' | ';' | ':' | '!' | '?'
        ) {
            end -= ch.len_utf8();
        } else if ch == '.' && raw[start..end].ends_with("...") {
            // Peel trailing ellipses (`...` / normalized `…`) into `trail` so semiotic matchers
            // see the inner token cleanly and `emit_trailing_punct` preserves the ellipsis pause.
            while end > start && raw.as_bytes()[end - 1] == b'.' {
                end -= 1;
            }
        } else if ch == '.' {
            // Keep a single trailing `.` temporarily if core might be an abbreviation/initialism;
            // we strip sentence-final `.` cleanly below when not claimed.
            break;
        } else {
            break;
        }
    }
    (&raw[..start], &raw[start..end], &raw[end..])
}

/// Emits prosody marks from a peeled punctuation suffix (collapsing `!!!`, `....`, etc.).
fn emit_trailing_punct(ctx: &mut EmitCtx<'_>, punct: &str, src_idx: usize) {
    let mut last_emitted: Option<char> = None;
    let mut dot_run = 0_usize;
    for ch in punct.chars() {
        if ch == '.' {
            dot_run += 1;
            continue;
        }
        if dot_run > 0 {
            if dot_run >= 3 {
                ctx.push_prosody('.', src_idx);
                ctx.push_prosody('.', src_idx);
                ctx.push_prosody('.', src_idx);
            } else {
                ctx.push_prosody('.', src_idx);
            }
            dot_run = 0;
            last_emitted = Some('.');
        }
        match ch {
            ',' | ';' | ':' | '!' | '?' => {
                if last_emitted != Some(ch) {
                    ctx.push_prosody(ch, src_idx);
                    last_emitted = Some(ch);
                }
            }
            '—' | '–' if last_emitted != Some('—') => {
                ctx.push_prosody('—', src_idx);
                last_emitted = Some('—');
            }
            _ => {}
        }
    }
    if dot_run > 0 {
        if dot_run >= 3 {
            ctx.push_prosody('.', src_idx);
            ctx.push_prosody('.', src_idx);
            ctx.push_prosody('.', src_idx);
        } else {
            ctx.push_prosody('.', src_idx);
        }
    }
}

/// Verbalizes the chunk at `idx` (consuming 1, 2, or 3 chunks for multi-chunk patterns like
/// `9:42 AM`, `25 GB`, `Nov 24, 2026`, `1 1/2`, `Route No. 77`) and enforces `MAX_SPOKEN_PER_CHUNK`
/// uniformly across all handlers. Returns chunk count consumed.
fn verbalize_at(
    ctx: &mut EmitCtx<'_>,
    chunks: &[SourceChunk],
    idx: usize,
    shout: bool,
    prev_lower: Option<&str>,
    next_chunk: Option<&str>,
    following_chunk: Option<&str>,
) -> usize {
    let start_items = ctx.items.len();
    let consumed = verbalize_at_inner(
        ctx,
        chunks,
        idx,
        shout,
        prev_lower,
        next_chunk,
        following_chunk,
    );
    enforce_chunk_cap(ctx, start_items);
    // If any consumed chunk spans a stripped Markdown link seam (e.g. `[OK](url)!!!` or
    // `9:42 [AM](url)!!!`), anchor its un-attributed spoken items to that chunk's non-wrapper core
    // rather than letting longer trailing punctuation win the longest-contiguous-run tie-breaker.
    let end_chunk = (idx + consumed).min(chunks.len());
    for (c_idx, chunk) in chunks[idx..end_chunk].iter().enumerate() {
        let src_chunk_idx = idx + c_idx;
        if !has_span_discontinuity(&chunk.char_spans) {
            continue;
        }
        let (lead, core_with_dot, _trail) = strip_wrappers(&chunk.text);
        if core_with_dot.is_empty() {
            continue;
        }
        let (core_no_dot, _) = strip_single_trailing_dot(core_with_dot);
        let lead_chars = lead.chars().count();
        let core_chars = core_no_dot.chars().count();
        let Some(spans) = chunk.char_spans.get(lead_chars..lead_chars + core_chars) else {
            continue;
        };
        if spans.is_empty() {
            continue;
        }
        let span = contiguous_span(spans);
        if span.0 >= span.1 {
            continue;
        }
        for item in &mut ctx.items[start_items..] {
            if item.src_idx == src_chunk_idx
                && !matches!(item.mode, PronounceMode::Prosody(_))
                && item.sub_span.is_none()
            {
                item.sub_span = Some(span);
            }
        }
    }
    consumed
}

#[allow(clippy::too_many_lines)]
fn verbalize_at_inner(
    ctx: &mut EmitCtx<'_>,
    chunks: &[SourceChunk],
    idx: usize,
    shout: bool,
    prev_lower: Option<&str>,
    next_chunk: Option<&str>,
    following_chunk: Option<&str>,
) -> usize {
    let raw = chunks[idx].text.as_str();

    // Separate list items without a leading pause or speaking a masked field.
    if raw == "•" {
        if next_chunk.is_some()
            && ctx.items.last().is_some_and(|item| !matches!(item.mode, PronounceMode::Prosody(_)))
        {
            ctx.push_prosody('—', idx);
        }
        return 1;
    }

    // Standalone prose dash (`-`, `--`, `—`, `–`)
    if raw == "-" || raw == "—" || raw == "–" || (raw.len() >= 2 && raw.bytes().all(|b| b == b'-'))
    {
        // `--` in `visit -- hostile` is silent when >=2 hyphens without spaces? No: pinned
        // `visit -- hostile` -> `vˈɪzət hˈɑstᵊl` (silent break) while `word - word` -> `wˈɜɹd — wˈɜɹd`!
        if (raw == "-" || raw == "—" || raw == "–") && !ctx.last_chunk_skipped_greek {
            ctx.push_prosody('—', idx);
        }
        return 1;
    }

    // Pure repeated decorative ASCII/punctuation symbols (`=====`, `*****`, `_____`),
    // excluding emoji so `⚠️⚠️⚠️` or `🔔🔔🔔` collapses to one spoken alert name.
    if raw.chars().count() >= 3
        && let Some(first) = raw.chars().next()
        && !first.is_alphanumeric()
        && !is_emoji_base(first)
        && emoji_name(first).is_none()
        && raw.chars().all(|c| c == first)
    {
        if !ctx.last_chunk_skipped_greek {
            if matches!(first, '.' | '!' | '?') {
                emit_trailing_punct(ctx, raw, idx);
            } else {
                ctx.push_prosody(',', idx);
            }
        }
        return 1;
    }

    // Bound adversarial giant chunks before parsing.
    if raw.len() > MAX_CHUNK_BYTES {
        ctx.hit_limit = true;
        verbalize_opaque_chunk(ctx, &raw[..raw.floor_char_boundary(MAX_CHUNK_BYTES)], idx);
        return 1;
    }

    if raw == "/"
        && ctx.last_chunk_skipped_greek
        && idx + 1 < chunks.len()
        && has_greek_prose_word_at(chunks, idx + 1)
    {
        return 1;
    }

    // 0. IPv6 before `strip_wrappers` strips trailing `:` (handles `::`, `2001:db8::`, `[::1]`).
    if let Some((ipv6_core, ipv6_trail)) = extract_ipv6_candidate(raw) {
        verbalize_ipv6(ctx, ipv6_core, idx);
        emit_trailing_punct(ctx, ipv6_trail, idx);
        return 1;
    }

    let (lead, core_with_dot, trail) = strip_wrappers(raw);
    if core_with_dot.is_empty() {
        if !ctx.last_chunk_skipped_greek {
            emit_trailing_punct(ctx, raw, idx);
        }
        return 1;
    }

    // Check URL first (before stripping trailing dot, except sentence-final dot).
    let (core_no_dot_raw, had_dot) = strip_single_trailing_dot(core_with_dot);
    // If a sentence-final dot followed a closing wrapper (`(192.168.1.1:8080).`, `(http://[::1]).`),
    // peel only closing wrappers matched by `lead` while preserving bracketed IPv6 hosts.
    let core_no_dot = if had_dot && !lead.is_empty() {
        strip_matched_closing_wrappers(lead, core_no_dot_raw)
    } else {
        core_no_dot_raw
    };

    // 1. URLs (`https://...`, `http://...`, `ftp://...`, `www....`, `example.org/path`, `example.org`)
    if is_url_candidate(core_no_dot) {
        verbalize_url(ctx, core_no_dot, idx);
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    // 2. Emails (`support@example.org`)
    if is_email_candidate(core_no_dot) {
        verbalize_email(ctx, core_no_dot, idx);
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    // 3. ISO Date (`2026-11-24`) & ISO DateTime (`2026-11-24T09:42[:00][Z|+01:00]`)
    if let Some(ok) = try_verbalize_iso_date(ctx, core_no_dot, idx)
        && ok
    {
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    // 4. Slash Dates (`11/24/2026`, `24/11/2026`, `11/24/26`) BEFORE generic file-path matching.
    if try_verbalize_slash_date(ctx, core_no_dot, idx) {
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    // 5. File paths (`/etc/hosts`, `~/notes.txt`, `C:\dir\file.apk`)
    if is_path_candidate(core_no_dot) {
        verbalize_path(ctx, core_no_dot, idx);
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    // 6. Written Month + Day [, Year] (`Nov 24`, `November 24, 2026`)
    if trail.is_empty()
        && let Some(consumed) =
            try_verbalize_month_day(ctx, core_with_dot, next_chunk, following_chunk, idx)
    {
        return consumed;
    }

    // 7. Phone numbers (`+1 (202) 555-0100`, `(202) 555-0100`, `555-123-4567`)
    if let Some(consumed) = try_verbalize_phone(
        ctx,
        raw,
        core_no_dot,
        had_dot,
        trail,
        next_chunk,
        following_chunk,
        idx,
    ) {
        return consumed;
    }

    // 8. Times (`9:42`, `9:42 AM`, `3:30`, `14:05:09`, `9am-5pm`, `9 AM`)
    if let Some(consumed) = try_verbalize_time(ctx, core_no_dot, had_dot, trail, next_chunk, idx) {
        return consumed;
    }

    // 9. Dotted Versions (`16.0.4`, `v2.1`) & IPv4 (`192.168.1.1`)
    if try_verbalize_version_or_ipv4(ctx, core_no_dot, prev_lower, idx) {
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    // 10. Dotted alphanumeric build/release IDs (`SQ3A.220605.009.A1.2022060701`)
    if try_verbalize_dotted_code(ctx, core_no_dot, idx) {
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    // 11. Currency (`$1,249.50`, `$1.5`, `$1.5M`, `-$5`, `£20`, `€9.99`)
    if let Some(consumed) =
        try_verbalize_currency(ctx, core_no_dot, had_dot, trail, next_chunk, idx)
    {
        return consumed;
    }

    // 11b. Approximate numeric prefix (`~12 ms`, `~100ms`, `~12.5%`, `≈3.5`, `~50`).
    if let Some((approx_word, rest)) = strip_approx_numeric_prefix(core_no_dot) {
        let mark = ctx.items.len();
        ctx.push_word(approx_word, idx, JoinMode::Space);
        if try_verbalize_percent(ctx, rest, idx) {
            if had_dot {
                ctx.push_prosody('.', idx);
            }
            emit_trailing_punct(ctx, trail, idx);
            return 1;
        }
        if let Some(consumed) =
            try_verbalize_quantity_unit(ctx, rest, had_dot, trail, prev_lower, next_chunk, idx)
        {
            return consumed;
        }
        if is_valid_number_str(rest) {
            verbalize_number_or_decimal(ctx, rest, idx);
            if had_dot {
                ctx.push_prosody('.', idx);
            }
            emit_trailing_punct(ctx, trail, idx);
            return 1;
        }
        ctx.items.truncate(mark);
    }

    // 12. Percentages (`87%`, `15.5%`, `+12.5%`, `10-20%`)
    if try_verbalize_percent(ctx, core_no_dot, idx) {
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    // 13. Dimensions (`1920x1080`, `1920×1080`) & Multipliers (`2x`, `10×`) & Resolutions (`1080p`)
    if try_verbalize_dimension_or_resolution(ctx, core_no_dot, idx) {
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    // 14. Number + attached or spaced Unit (`25 GB`, `100ms`, `50 MB/s`, `72°F`, `22°C`)
    if let Some(consumed) = try_verbalize_quantity_unit(
        ctx,
        core_no_dot,
        had_dot,
        trail,
        prev_lower,
        next_chunk,
        idx,
    ) {
        return consumed;
    }

    // 15. Mixed number `1 1/2` or Fractions (`3/4`, `1/2 tsp`, `24/7`, `½`)
    if let Some(consumed) = try_verbalize_fraction(
        ctx,
        core_no_dot,
        had_dot,
        trail,
        next_chunk,
        following_chunk,
        idx,
    ) {
        return consumed;
    }

    // 16. Numeric ranges (`10-20`, `10–20`)
    if try_verbalize_numeric_range(ctx, core_no_dot, idx) {
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    // 17. Ordinals (`1st`, `2nd`, `3rd`, `21st`), Decades (`1990s`, `'90s`), Cardinals, Decimals, Years
    if try_verbalize_number(ctx, core_no_dot, chunks, prev_lower, next_chunk, idx) {
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    // 18. Abbreviations, Road/Direction Tokens & Initials (`Mrs.`, `Ave`, `Blvd`, `Hwy`, `Pkwy`, `vs`, `I-95 N`, `p.m.`)
    if try_verbalize_abbreviation_or_initial(
        ctx,
        core_with_dot,
        trail,
        chunks,
        prev_lower,
        next_chunk,
        idx,
    ) {
        return 1;
    }

    // 19. Hashtags (`#1` -> `number one`, `#GrapheneOS` -> `hashtag graphene O S`) & Mentions (`@alex`)
    if let Some(rest) = core_no_dot.strip_prefix('#')
        && !rest.is_empty()
    {
        if rest.bytes().all(|b| b.is_ascii_digit()) {
            ctx.push_word("number", idx, JoinMode::Space);
            verbalize_cardinal_digits(ctx, rest, false, idx);
        } else {
            ctx.push_word("hashtag", idx, JoinMode::Space);
            verbalize_label(ctx, rest, idx);
        }
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }
    if let Some(rest) = core_no_dot.strip_prefix('@')
        && !rest.is_empty()
    {
        ctx.push_word("at", idx, JoinMode::Space);
        verbalize_label(ctx, rest, idx);
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    let lead_chars = lead.chars().count();
    let core_chars = core_no_dot.chars().count();
    let core_spans = chunks[idx]
        .char_spans
        .get(lead_chars..lead_chars + core_chars);

    // 20. File names with extensions or underscore-separated fields.
    if try_verbalize_filename(ctx, core_no_dot, idx)
        || verbalize_underscored_label(ctx, core_no_dot, idx, core_spans)
    {
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    let eq_ctx = if core_no_dot.is_ascii() {
        EquationContext::default()
    } else {
        equation_context(chunks, idx)
    };

    // 21. Owned IPA / Brand split / Digit-letter codes (`2FA`, `8a`, `USB-C`, `Wi-Fi`, `GrapheneOS`, `H2O`, `MP3`)
    if try_verbalize_brand_or_code(ctx, core_no_dot, idx, core_spans, eq_ctx) {
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    // 22. Hyphenated words (`well-merited`, `hiding-place`, `twenty-two`, `Mannlicher-Carcano`)
    if core_no_dot.contains('-') && core_no_dot.len() > 1 {
        let items_before = ctx.items.len();
        verbalize_hyphenated(ctx, core_no_dot, shout, idx, core_spans, eq_ctx);
        emit_post_word_punct(ctx, items_before, had_dot, trail, idx);
        return 1;
    }

    // 23. Ordinary word, CamelCase, ALL-CAPS / Acronym, Emoji, Greek, or fallback symbol runs
    if core_no_dot.is_ascii()
        && core_no_dot
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || b == b'\'')
        && core_no_dot.bytes().any(|b| b.is_ascii_alphabetic())
    {
        // An emphatic pronoun ("turn IT on") is much more common in prose
        // than the initialism. Require an organizational or technology cue.
        if core_no_dot == "IT"
            && !prev_lower.is_some_and(super::disambiguate::is_modal_or_do)
            && (matches!(prev_lower, Some("your" | "our" | "my" | "the" | "contact" | "ask"))
                || (!had_dot && trail.is_empty() && next_chunk.is_some_and(|chunk| {
                    let word = strip_wrappers(chunk).1.trim_end_matches('.');
                    matches!(word.to_ascii_lowercase().as_str(),
                        "admin" | "admins" | "administrator" | "administrators" | "department"
                        | "team" | "support" | "policy" | "help" | "services" | "systems"
                        | "staff" | "manager" | "security" | "infrastructure")
                })))
        {
            ctx.push_spell(core_no_dot, idx, false);
        } else {
            verbalize_alpha_word(ctx, core_no_dot, shout, idx, core_spans);
        }
        if had_dot {
            ctx.push_prosody('.', idx);
        }
        emit_trailing_punct(ctx, trail, idx);
        return 1;
    }

    let (suppress_leading_singleton, suppress_trailing_singleton) = if core_no_dot.is_ascii() {
        (false, false)
    } else {
        let tail_part = core_no_dot
            .rsplit(|c: char| !is_greek_letter(c) && c != '\'')
            .next()
            .unwrap_or(core_no_dot);
        let is_article = is_greek_single_letter_article(tail_part);
        let is_elision = !is_article && is_greek_single_letter_elision(tail_part);
        if is_article || is_elision {
            let next_same_clause_greek = !had_dot
                && !ends_sentence_or_clause(trail)
                && idx + 1 < chunks.len()
                && has_greek_prose_word_at(chunks, idx + 1);
            let prev_same_clause_greek = is_article
                && tail_part.len() == core_no_dot.len()
                && idx > 0
                && !ends_sentence_or_clause(&chunks[idx - 1].text)
                && has_greek_prose_word_at(chunks, idx - 1);
            (prev_same_clause_greek, next_same_clause_greek)
        } else {
            (false, false)
        }
    };

    let items_before = ctx.items.len();
    verbalize_word_or_symbols(
        ctx,
        core_no_dot,
        shout,
        idx,
        core_spans,
        GreekHandling::SkipProse {
            suppress_leading_singleton,
            suppress_trailing_singleton,
            eq_ctx,
        },
    );
    emit_post_word_punct(ctx, items_before, had_dot, trail, idx);
    1
}

fn enforce_chunk_cap(ctx: &mut EmitCtx<'_>, start_items: usize) {
    if ctx.items.len() - start_items > MAX_SPOKEN_PER_CHUNK {
        ctx.hit_limit = true;
        ctx.items.truncate(start_items + MAX_SPOKEN_PER_CHUNK);
    }
}

fn strip_single_trailing_dot(s: &str) -> (&str, bool) {
    if let Some(stripped) = s.strip_suffix('.')
        && !stripped.ends_with('.')
        && !stripped.is_empty()
    {
        (stripped, true)
    } else {
        (s, false)
    }
}

fn ends_with_ipv6_host_bracket(s: &str) -> bool {
    let Some(pos) = s.find("://[") else {
        return false;
    };
    let after = &s[pos + 4..];
    after.len() >= 2 && after.find(']') == after.len().checked_sub(1)
}

fn strip_matched_closing_wrappers<'a>(lead: &str, mut core: &'a str) -> &'a str {
    for open in lead.chars() {
        let close = match open {
            '(' => ')',
            '[' => ']',
            '{' => '}',
            '"' => '"',
            '«' => '»',
            _ => break,
        };
        if close == ']' && ends_with_ipv6_host_bracket(core) {
            break;
        }
        if let Some(stripped) = core.strip_suffix(close) {
            core = stripped;
        } else {
            break;
        }
    }
    core
}

// ---------- URLs, Emails, Paths ----------

fn is_url_candidate(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("https://")
        || lower.starts_with("http://")
        || lower.starts_with("ftp://")
        || lower.starts_with("www.")
    {
        return s.len() > 4;
    }
    if s.contains('@') || !s.contains('.') || s.starts_with('.') || s.ends_with('.') {
        return false;
    }
    let host = s.split('/').next().unwrap_or("");
    let host_no_port = host.split(':').next().unwrap_or("");
    let parts: Vec<&str> = host_no_port.split('.').collect();
    if parts.len() < 2 {
        return false;
    }
    // Reject single-letter initialisms like `U.S` or `e.g` or pure numeric strings.
    if parts.iter().any(|p| p.is_empty())
        || !parts
            .iter()
            .any(|p| p.bytes().any(|b| b.is_ascii_alphabetic()))
    {
        return false;
    }
    if parts.len() == 2 && parts[0].len() == 1 && !s.contains('/') {
        return false;
    }
    let tld = parts[parts.len() - 1].to_ascii_lowercase();
    if tld_spell_mode(&tld).is_none() {
        return false;
    }
    // If there is no slash and the suffix is a file extension (e.g. `app.so`, `a.sh`), prefer filename unless it's a clear web TLD.
    if !s.contains('/')
        && file_extension_spell_mode(&tld).is_some()
        && !matches!(
            tld.as_str(),
            "com" | "org" | "net" | "gov" | "edu" | "io" | "dev" | "app"
        )
    {
        return false;
    }
    parts
        .iter()
        .all(|p| p.chars().all(|c| c.is_alphanumeric() || is_combining_mark(c) || c == '-'))
}

fn verbalize_url(ctx: &mut EmitCtx<'_>, s: &str, src_idx: usize) {
    let mut rest = s;
    if let Some((scheme, after)) = s.split_once("://") {
        let sl = scheme.to_ascii_lowercase();
        if matches!(sl.as_str(), "http" | "https" | "ftp" | "ssh") {
            ctx.push_spell(sl.to_ascii_uppercase(), src_idx, false);
        } else {
            ctx.push_word(sl, src_idx, JoinMode::Space);
        }
        rest = after;
    }
    rest = rest.trim_end_matches('/');

    let (host_port, path_query) = match rest.find(['/', '?', '#']) {
        Some(pos) => (&rest[..pos], &rest[pos..]),
        None => (rest, ""),
    };
    let (host, port, is_ipv6_host) = if let Some(after_open) = host_port.strip_prefix('[')
        && let Some((v6, after_close)) = after_open.split_once(']')
        && Ipv6Addr::from_str(v6).is_ok()
    {
        let port = after_close
            .strip_prefix(':')
            .filter(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()));
        (v6, port, true)
    } else {
        match host_port.split_once(':') {
            Some((h, p)) if !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) => {
                (h, Some(p), false)
            }
            _ => (host_port, None, false),
        }
    };

    let mut seg_count = 0_usize;
    if is_ipv6_host {
        verbalize_ipv6(ctx, host, src_idx);
        seg_count += 1;
    } else {
        let labels: Vec<&str> = host.split('.').collect();
        for (i, label) in labels.iter().enumerate() {
            if seg_count >= MAX_URL_SEGMENTS {
                break;
            }
            if i > 0 {
                ctx.push_word("dot", src_idx, JoinMode::Space);
            }
            let ll = label.to_ascii_lowercase();
            if i == 0 && ll == "www" {
                ctx.push_spell("WWW", src_idx, false);
            } else if i + 1 == labels.len()
                && let Some(spell) = tld_spell_mode(&ll)
            {
                if spell {
                    ctx.push_spell(ll.to_ascii_uppercase(), src_idx, false);
                } else {
                    ctx.push_word(ll, src_idx, JoinMode::Space);
                }
            } else {
                verbalize_label(ctx, label, src_idx);
            }
            seg_count += 1;
        }
    }
    if let Some(p) = port {
        ctx.push_word("colon", src_idx, JoinMode::Space);
        verbalize_digits_individually(ctx, p, src_idx);
    }

    if !path_query.is_empty() {
        verbalize_url_tail(ctx, path_query, src_idx, &mut seg_count);
    }
}

fn verbalize_url_tail(ctx: &mut EmitCtx<'_>, tail: &str, src_idx: usize, seg_count: &mut usize) {
    let mut cur = tail;
    while !cur.is_empty() && *seg_count < MAX_URL_SEGMENTS {
        let Some(ch) = cur.chars().next() else {
            break;
        };
        match ch {
            '/' => {
                ctx.push_word("slash", src_idx, JoinMode::Space);
                cur = &cur[1..];
                *seg_count += 1;
            }
            '?' => {
                ctx.push_word("question", src_idx, JoinMode::Space);
                ctx.push_word("mark", src_idx, JoinMode::Space);
                cur = &cur[1..];
                *seg_count += 1;
            }
            '=' => {
                ctx.push_word("equals", src_idx, JoinMode::Space);
                cur = &cur[1..];
            }
            '&' => {
                ctx.push_word("and", src_idx, JoinMode::Space);
                cur = &cur[1..];
            }
            '#' => {
                ctx.push_word("hash", src_idx, JoinMode::Space);
                cur = &cur[1..];
            }
            '.' => {
                ctx.push_word("dot", src_idx, JoinMode::Space);
                cur = &cur[1..];
            }
            '-' | '_' => {
                // In URL paths, `-`/`_` act as clean word boundaries.
                cur = &cur[1..];
            }
            _ => {
                let end = cur
                    .find(['/', '?', '=', '&', '#', '.', '-', '_'])
                    .unwrap_or(cur.len());
                let piece = &cur[..end];
                if !piece.is_empty() {
                    if let Some(spell) = file_extension_spell_mode(&piece.to_ascii_lowercase())
                        && tail.contains('.')
                    {
                        verbalize_file_extension(ctx, piece, spell, src_idx);
                    } else {
                        verbalize_label(ctx, piece, src_idx);
                    }
                    *seg_count += 1;
                }
                cur = &cur[end..];
            }
        }
    }
}

fn is_email_candidate(s: &str) -> bool {
    let Some((local, domain)) = s.split_once('@') else {
        return false;
    };
    if local.is_empty() || domain.is_empty() || domain.contains('@') || !domain.contains('.') {
        return false;
    }
    local
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
        && domain
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
        && !domain.starts_with('.')
        && !domain.ends_with('.')
}

fn verbalize_email(ctx: &mut EmitCtx<'_>, s: &str, src_idx: usize) {
    let Some((local, domain)) = s.split_once('@') else {
        return;
    };
    let mut cur = local;
    while !cur.is_empty() {
        let Some(ch) = cur.chars().next() else {
            break;
        };
        match ch {
            '.' => {
                ctx.push_word("dot", src_idx, JoinMode::Space);
                cur = &cur[1..];
            }
            '_' => {
                ctx.push_word("underscore", src_idx, JoinMode::Space);
                cur = &cur[1..];
            }
            '-' => {
                ctx.push_word("dash", src_idx, JoinMode::Space);
                cur = &cur[1..];
            }
            '+' => {
                ctx.push_word("plus", src_idx, JoinMode::Space);
                cur = &cur[1..];
            }
            _ => {
                let end = cur.find(['.', '_', '-', '+']).unwrap_or(cur.len());
                verbalize_label(ctx, &cur[..end], src_idx);
                cur = &cur[end..];
            }
        }
    }
    ctx.push_word("at", src_idx, JoinMode::Space);
    verbalize_url(ctx, domain, src_idx);
}

fn is_path_candidate(s: &str) -> bool {
    if s.starts_with('/') && s.len() > 1 {
        return true;
    }
    if s.starts_with("~/") || s.starts_with("./") || s.starts_with("../") {
        return s.len() > 2;
    }
    let bytes = s.as_bytes();
    if bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && bytes[2] == b'\\' {
        return true;
    }
    s.matches('/').count() >= 2
        && s.chars().all(|c| !c.is_whitespace() && !c.is_control())
        && (s.bytes().any(|b| b.is_ascii_alphanumeric())
            || !s
                .split('/')
                .filter(|seg| !seg.is_empty())
                .all(has_greek_prose_word))
}

fn verbalize_path(ctx: &mut EmitCtx<'_>, s: &str, src_idx: usize) {
    let mut cur = s;
    let mut segs = 0_usize;
    while !cur.is_empty() && segs < MAX_URL_SEGMENTS {
        let Some(ch) = cur.chars().next() else {
            break;
        };
        match ch {
            '/' => {
                ctx.push_word("slash", src_idx, JoinMode::Space);
                cur = &cur[1..];
                segs += 1;
            }
            '\\' => {
                ctx.push_word("backslash", src_idx, JoinMode::Space);
                cur = &cur[1..];
                segs += 1;
            }
            '~' => {
                ctx.push_word("tilde", src_idx, JoinMode::Space);
                cur = &cur[1..];
            }
            ':' => {
                ctx.push_word("colon", src_idx, JoinMode::Space);
                cur = &cur[1..];
            }
            '.' => {
                ctx.push_word("dot", src_idx, JoinMode::Space);
                cur = &cur[1..];
            }
            '-' | '_' => {
                cur = &cur[1..];
            }
            _ => {
                let end = cur
                    .find(['/', '\\', ':', '.', '-', '_'])
                    .unwrap_or(cur.len());
                let seg = &cur[..end];
                if let Some(spell) = file_extension_spell_mode(&seg.to_ascii_lowercase())
                    && cur.len() == end
                {
                    verbalize_file_extension(ctx, seg, spell, src_idx);
                } else if seg == "etc" {
                    // Prevent Unix `/etc/...` from expanding via the lexicon to "et cetera".
                    ctx.push_spell("ETC", src_idx, false);
                } else {
                    verbalize_label(ctx, seg, src_idx);
                }
                segs += 1;
                cur = &cur[end..];
            }
        }
    }
}

/// Reads a domain/email/path/hashtag label: owned brand split -> lexicon -> CamelCase ->
/// digit/alpha split -> bounded word-break DP over `PackedLexicon` -> word/G2P/spell.
fn verbalize_label(ctx: &mut EmitCtx<'_>, label: &str, src_idx: usize) {
    if label.is_empty() {
        return;
    }
    let lower = label.to_ascii_lowercase();
    if let Some(parts) = brand_split(&lower) {
        for &(text, spell) in parts {
            if spell {
                ctx.push_spell(text, src_idx, false);
            } else {
                ctx.push_word(text, src_idx, JoinMode::Space);
            }
        }
        return;
    }
    if label.bytes().all(|b| b.is_ascii_digit()) {
        if label.len() <= 2 && !label.starts_with('0') {
            verbalize_cardinal_digits(ctx, label, false, src_idx);
        } else {
            verbalize_digits_individually(ctx, label, src_idx);
        }
        return;
    }
    if emit_mixed_case_tech(ctx, label, src_idx) {
        return;
    }
    if label.bytes().all(|b| b.is_ascii_lowercase()) && is_lowercase_spelled_acronym(label) {
        ctx.push_spell(label.to_ascii_uppercase(), src_idx, false);
        return;
    }
    if is_spelled_acronym(label)
        || ((2..=4).contains(&label.len())
            && label.bytes().all(|b| b.is_ascii_uppercase())
            && !is_word_acronym(label)
            && !is_short_english_word(label)
            && !ctx.lexicon.contains_key(&lower))
    {
        ctx.push_spell(label, src_idx, false);
        return;
    }
    if owned_ipa(&lower).is_some() || ctx.lexicon.contains_key(&lower) {
        ctx.push_word(lower, src_idx, JoinMode::Space);
        return;
    }
    if has_mixed_alpha_digit(label) {
        verbalize_code_runs(ctx, label, src_idx);
        return;
    }
    if has_camel_boundary(label) {
        for part in split_camel_case(label) {
            verbalize_word_or_symbols(ctx, part, false, src_idx, None, GreekHandling::KeepSymbols);
        }
        return;
    }
    // Bounded word-break DP over `PackedLexicon` (length <= 24, parts >= 2)
    if lower.len() >= 4
        && lower.len() <= 24
        && lower.bytes().all(|b| b.is_ascii_lowercase())
        && let Some(pieces) = word_break_dp(&lower, ctx.lexicon)
    {
        for piece in pieces {
            if matches!(piece, "os" | "io" | "ai" | "ui" | "ux" | "id" | "tv" | "hq") {
                ctx.push_spell(piece.to_ascii_uppercase(), src_idx, false);
            } else {
                ctx.push_word(piece, src_idx, JoinMode::Space);
            }
        }
        return;
    }
    if (2..=4).contains(&label.len())
        && label.bytes().all(|b| b.is_ascii_alphabetic())
        && !has_english_vowel(&lower)
        && !is_vowelless_interjection(&lower)
    {
        ctx.push_spell(label.to_ascii_uppercase(), src_idx, false);
    } else if label.bytes().all(|b| b.is_ascii_alphabetic()) {
        ctx.push_word(lower, src_idx, JoinMode::Space);
    } else {
        verbalize_word_or_symbols(ctx, label, false, src_idx, None, GreekHandling::KeepSymbols);
    }
}

/// Bounded dynamic programming word splitter for lowercase domain/brand labels (O(n^2), n <= 24).
fn word_break_dp<'a>(s: &'a str, lexicon: &PackedLexicon) -> Option<Vec<&'a str>> {
    let n = s.len();
    let mut best: Vec<Option<(usize, usize)>> = vec![None; n + 1];
    best[0] = Some((0, 0));
    for end in 2..=n {
        for start in 0..=end.saturating_sub(2) {
            let Some((cost, _)) = best[start] else {
                continue;
            };
            let piece = &s[start..end];
            let valid = if piece.len() == 2 {
                matches!(
                    piece,
                    "os" | "io" | "ai" | "ui" | "ux" | "id" | "tv" | "hq" | "my" | "go"
                )
            } else {
                lexicon.contains_key(piece)
            };
            if !valid {
                continue;
            }
            let cand_cost = cost + 1;
            let replace = match best[end] {
                None => true,
                Some((prev_cost, prev_start)) => {
                    cand_cost < prev_cost || (cand_cost == prev_cost && start < prev_start)
                }
            };
            if replace {
                best[end] = Some((cand_cost, start));
            }
        }
    }
    best[n]?;
    let mut out = Vec::new();
    let mut cur = n;
    while cur > 0 {
        let (_, prev) = best[cur]?;
        out.push(&s[prev..cur]);
        cur = prev;
    }
    out.reverse();
    (out.len() >= 2).then_some(out)
}

// ---------- Dates & Times ----------

fn is_valid_gregorian(year: u32, month: u32, day: u32) -> bool {
    if !(1..=12).contains(&month) || day == 0 {
        return false;
    }
    let leap = (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if leap {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    day <= max_day
}

fn try_verbalize_iso_date(ctx: &mut EmitCtx<'_>, text: &str, src_idx: usize) -> Option<bool> {
    let (date_part, time_part) = match text.split_once('T') {
        Some((date, time)) if date.len() == 10 => (date, Some(time)),
        _ => (text, None),
    };
    let bytes = date_part.as_bytes();
    if !date_part.is_ascii() || bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    let year: u32 = date_part[0..4].parse().ok()?;
    let month: u32 = date_part[5..7].parse().ok()?;
    let day: u32 = date_part[8..10].parse().ok()?;
    if !(1000..=2999).contains(&year) {
        return None;
    }
    if !is_valid_gregorian(year, month, day) {
        // Invalid calendar date (e.g. `2026-02-30`): read literally with dashes, never invent a date!
        verbalize_digits_individually(ctx, &date_part[0..4], src_idx);
        ctx.push_word("dash", src_idx, JoinMode::Space);
        verbalize_digits_individually(ctx, &date_part[5..7], src_idx);
        ctx.push_word("dash", src_idx, JoinMode::Space);
        verbalize_digits_individually(ctx, &date_part[8..10], src_idx);
        return Some(true);
    }
    let month_name = MONTH_NAMES[usize::try_from(month - 1).ok()?];
    ctx.push_word(month_name, src_idx, JoinMode::Space);
    if let Some(ord) = number_to_words(&day.to_string(), NumberStyle::Ordinal) {
        ctx.push_words_phrase(&ord, src_idx, TAG_NUM);
    }
    ctx.push_prosody(',', src_idx);
    if let Some(yr) = number_to_words(&year.to_string(), NumberStyle::Year) {
        ctx.push_words_phrase(&yr, src_idx, TAG_NUM);
    }
    if let Some(tp) = time_part {
        let (t_core, tz) = split_iso_time_and_tz(tp);
        if parse_hms(t_core).is_some() {
            ctx.push_word("at", src_idx, JoinMode::Space);
            verbalize_parsed_time(ctx, t_core, None, src_idx, src_idx);
            match tz {
                Some(IsoTz::Utc) => ctx.push_spell("UTC", src_idx, false),
                Some(IsoTz::Offset { plus, hours, mins }) => {
                    ctx.push_spell("UTC", src_idx, false);
                    ctx.push_word(
                        if plus { "plus" } else { "minus" },
                        src_idx,
                        JoinMode::Space,
                    );
                    if let Some(hw) = number_to_words(&hours.to_string(), NumberStyle::Cardinal) {
                        ctx.push_words_phrase(&hw, src_idx, TAG_NUM);
                    }
                    if mins > 0 {
                        if mins < 10 {
                            ctx.push_word("oh", src_idx, JoinMode::Space);
                        }
                        if let Some(mw) = number_to_words(&mins.to_string(), NumberStyle::Cardinal)
                        {
                            ctx.push_words_phrase(&mw, src_idx, TAG_NUM);
                        }
                    }
                }
                None => {}
            }
        }
    }
    Some(true)
}

enum IsoTz {
    Utc,
    Offset { plus: bool, hours: u32, mins: u32 },
}

fn split_iso_time_and_tz(tp: &str) -> (&str, Option<IsoTz>) {
    if !tp.is_ascii() {
        return (tp, None);
    }
    let (without_tz, tz) = if let Some(core) = tp.strip_suffix('Z').or_else(|| tp.strip_suffix('z'))
    {
        (core, Some(IsoTz::Utc))
    } else if tp.len() >= 6
        && let Some(sign_byte) = tp.as_bytes().get(tp.len() - 6).copied()
        && matches!(sign_byte, b'+' | b'-')
        && tp.as_bytes()[tp.len() - 3] == b':'
        && let (Ok(hours), Ok(mins)) = (
            tp[tp.len() - 5..tp.len() - 3].parse::<u32>(),
            tp[tp.len() - 2..].parse::<u32>(),
        )
        && hours <= 23
        && mins <= 59
    {
        (
            &tp[..tp.len() - 6],
            Some(IsoTz::Offset {
                plus: sign_byte == b'+',
                hours,
                mins,
            }),
        )
    } else if tp.len() >= 5
        && let Some(sign_byte) = tp.as_bytes().get(tp.len() - 5).copied()
        && matches!(sign_byte, b'+' | b'-')
        && let (Ok(hours), Ok(mins)) = (
            tp[tp.len() - 4..tp.len() - 2].parse::<u32>(),
            tp[tp.len() - 2..].parse::<u32>(),
        )
        && hours <= 23
        && mins <= 59
    {
        (
            &tp[..tp.len() - 5],
            Some(IsoTz::Offset {
                plus: sign_byte == b'+',
                hours,
                mins,
            }),
        )
    } else {
        (tp, None)
    };
    // Strip optional fractional seconds (e.g. `09:42:00.123`).
    let time_only = match without_tz.split_once('.') {
        Some((hms, frac)) if !frac.is_empty() && frac.bytes().all(|b| b.is_ascii_digit()) => hms,
        _ => without_tz,
    };
    (time_only, tz)
}

fn try_verbalize_slash_date(ctx: &mut EmitCtx<'_>, text: &str, src_idx: usize) -> bool {
    let parts: Vec<&str> = text.split('/').collect();
    if parts.len() != 3
        || !parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    {
        return false;
    }
    if !(parts[2].len() == 4 || parts[2].len() == 2) || parts[0].len() > 2 || parts[1].len() > 2 {
        return false;
    }
    let Ok(first) = parts[0].parse::<u32>() else {
        return false;
    };
    let Ok(second) = parts[1].parse::<u32>() else {
        return false;
    };
    let Ok(y_raw) = parts[2].parse::<u32>() else {
        return false;
    };
    // A field above 12 can only be the day. The calendar check below rejects impossible dates.
    let day_first =
        first > 12 || (second <= 12 && ctx.slash_date_order == SlashDateOrder::DayFirst);
    let (month, day) = if day_first {
        (second, first)
    } else {
        (first, second)
    };
    let check_year = if parts[2].len() == 4 {
        y_raw
    } else {
        2000 + y_raw
    };
    if !is_valid_gregorian(check_year, month, day) {
        return false;
    }
    let Some(month_name) = MONTH_NAMES.get(usize::try_from(month - 1).unwrap_or(12)) else {
        return false;
    };
    ctx.push_word(*month_name, src_idx, JoinMode::Space);
    if let Some(ord) = number_to_words(&day.to_string(), NumberStyle::Ordinal) {
        ctx.push_words_phrase(&ord, src_idx, TAG_NUM);
    }
    ctx.push_prosody(',', src_idx);
    let style = if parts[2].len() == 4 {
        NumberStyle::Year
    } else {
        NumberStyle::Cardinal
    };
    if let Some(yr) = number_to_words(parts[2], style) {
        ctx.push_words_phrase(&yr, src_idx, TAG_NUM);
    }
    true
}

fn try_verbalize_month_day(
    ctx: &mut EmitCtx<'_>,
    core_with_dot: &str,
    next_chunk: Option<&str>,
    following_chunk: Option<&str>,
    src_idx: usize,
) -> Option<usize> {
    let next_raw = next_chunk?;
    let (_, next_core_dot, next_trail) = strip_wrappers(next_raw);
    let (next_core, next_had_dot) = strip_single_trailing_dot(next_core_dot);
    let day: u32 = next_core.parse().ok()?;
    if !(1..=31).contains(&day) {
        return None;
    }
    let month_full = month_expansion(core_with_dot, true)?;
    ctx.push_word(month_full, src_idx, JoinMode::Space);
    if let Some(ord) = number_to_words(&day.to_string(), NumberStyle::Ordinal) {
        ctx.push_words_phrase(&ord, src_idx + 1, TAG_NUM);
    }
    // Check optional `, YYYY`
    if next_trail == ","
        && !next_had_dot
        && let Some(y_raw) = following_chunk
    {
        let (_, y_core_dot, y_trail) = strip_wrappers(y_raw);
        let (y_core, y_had_dot) = strip_single_trailing_dot(y_core_dot);
        if y_core.len() == 4
            && let Ok(y) = y_core.parse::<u32>()
            && (1000..=2999).contains(&y)
        {
            ctx.push_prosody(',', src_idx + 1);
            if let Some(yr) = number_to_words(y_core, NumberStyle::Year) {
                ctx.push_words_phrase(&yr, src_idx + 2, TAG_NUM);
            }
            if y_had_dot {
                ctx.push_prosody('.', src_idx + 2);
            }
            emit_trailing_punct(ctx, y_trail, src_idx + 2);
            return Some(3);
        }
    }
    if next_had_dot {
        ctx.push_prosody('.', src_idx + 1);
    }
    emit_trailing_punct(ctx, next_trail, src_idx + 1);
    Some(2)
}

fn parse_meridiem(s: &str) -> Option<&'static str> {
    match s.to_ascii_lowercase().as_str() {
        "am" | "a.m" | "a.m." => Some("AM"),
        "pm" | "p.m" | "p.m." => Some("PM"),
        _ => None,
    }
}

fn parse_hms(s: &str) -> Option<(u32, u32, Option<u32>)> {
    let parts: Vec<&str> = s.split(':').collect();
    if parts.len() != 2 && parts.len() != 3 {
        return None;
    }
    if parts[0].is_empty() || parts[0].len() > 2 || parts[1].len() != 2 {
        return None;
    }
    let h: u32 = parts[0].parse().ok()?;
    let m: u32 = parts[1].parse().ok()?;
    if h > 23 || m > 59 {
        return None;
    }
    let sec = if parts.len() == 3 {
        if parts[2].len() != 2 {
            return None;
        }
        let sc: u32 = parts[2].parse().ok()?;
        if sc > 59 {
            return None;
        }
        Some(sc)
    } else {
        None
    };
    Some((h, m, sec))
}

fn verbalize_parsed_time(
    ctx: &mut EmitCtx<'_>,
    hms_str: &str,
    meridiem: Option<&'static str>,
    src_idx: usize,
    mer_src_idx: usize,
) {
    let Some((h, m, sec)) = parse_hms(hms_str) else {
        return;
    };
    if let Some(hw) = number_to_words(&h.to_string(), NumberStyle::Cardinal) {
        ctx.push_words_phrase(&hw, src_idx, TAG_NUM);
    }
    if m == 0 {
        if meridiem.is_none() && sec.is_none() {
            if (1..=12).contains(&h) {
                ctx.push_word("o'clock", src_idx, JoinMode::Space);
            } else {
                ctx.push_word("hundred", src_idx, JoinMode::Space);
            }
        } else if sec.is_some() {
            ctx.push_word("oh", src_idx, JoinMode::Space);
            ctx.push_word("zero", src_idx, JoinMode::Space);
        }
    } else if m < 10 {
        ctx.push_word("oh", src_idx, JoinMode::Space);
        if let Some(mw) = number_to_words(&m.to_string(), NumberStyle::Cardinal) {
            ctx.push_words_phrase(&mw, src_idx, TAG_NUM);
        }
    } else if let Some(mw) = number_to_words(&m.to_string(), NumberStyle::Cardinal) {
        ctx.push_words_phrase(&mw, src_idx, TAG_NUM);
    }
    if let Some(sc) = sec {
        ctx.push_word("and", src_idx, JoinMode::Space);
        if let Some(sw) = number_to_words(&sc.to_string(), NumberStyle::Cardinal) {
            ctx.push_words_phrase(&sw, src_idx, TAG_NUM);
        }
        ctx.push_word(
            if sc == 1 { "second" } else { "seconds" },
            src_idx,
            JoinMode::Space,
        );
    }
    if let Some(mer) = meridiem {
        ctx.push_spell(mer, mer_src_idx, false);
    }
}

fn try_verbalize_time(
    ctx: &mut EmitCtx<'_>,
    core: &str,
    had_dot: bool,
    trail: &str,
    next_chunk: Option<&str>,
    src_idx: usize,
) -> Option<usize> {
    // 1. Time range (`9am-5pm`, `9:00-17:00`, `9:00–17:00`)
    for sep in ['–', '-'] {
        if let Some((lhs, rhs)) = core.split_once(sep)
            && !lhs.is_empty()
            && !rhs.is_empty()
            && is_single_time_expr(lhs)
            && is_single_time_expr(rhs)
        {
            emit_single_time_expr(ctx, lhs, src_idx);
            ctx.push_word("to", src_idx, JoinMode::Space);
            emit_single_time_expr(ctx, rhs, src_idx);
            if had_dot {
                ctx.push_prosody('.', src_idx);
            }
            emit_trailing_punct(ctx, trail, src_idx);
            return Some(1);
        }
    }

    // 2. Attached meridiem (`9:42AM`, `9am`, `3:30pm`)
    let lower = core.to_ascii_lowercase();
    for (suf, mer) in [
        ("a.m.", "AM"),
        ("p.m.", "PM"),
        ("a.m", "AM"),
        ("p.m", "PM"),
        ("am", "AM"),
        ("pm", "PM"),
    ] {
        if let Some(prefix) = lower.strip_suffix(suf)
            && !prefix.is_empty()
        {
            if let Some((h, _, _)) = parse_hms(prefix)
                && (1..=12).contains(&h)
            {
                verbalize_parsed_time(ctx, prefix, Some(mer), src_idx, src_idx);
                if had_dot {
                    ctx.push_prosody('.', src_idx);
                }
                emit_trailing_punct(ctx, trail, src_idx);
                return Some(1);
            }
            if let Ok(h) = prefix.parse::<u32>()
                && (1..=12).contains(&h)
            {
                if let Some(hw) = number_to_words(&h.to_string(), NumberStyle::Cardinal) {
                    ctx.push_words_phrase(&hw, src_idx, TAG_NUM);
                }
                ctx.push_spell(mer, src_idx, false);
                if had_dot {
                    ctx.push_prosody('.', src_idx);
                }
                emit_trailing_punct(ctx, trail, src_idx);
                return Some(1);
            }
        }
    }

    // 3. `H:MM[:SS]` optionally followed by spaced `AM`/`PM`/`a.m.`/`p.m.`
    if let Some((h, _, _)) = parse_hms(core) {
        if !had_dot
            && trail.is_empty()
            && (1..=12).contains(&h)
            && let Some(nxt) = next_chunk
        {
            let (_, ncore_dot, ntrail) = strip_wrappers(nxt);
            if let Some(mer) = parse_meridiem(ncore_dot) {
                verbalize_parsed_time(ctx, core, Some(mer), src_idx, src_idx + 1);
                // Preserve trailing comma/punct (`9:42 AM,`).
                emit_trailing_punct(ctx, ntrail, src_idx + 1);
                return Some(2);
            }
        }
        verbalize_parsed_time(ctx, core, None, src_idx, src_idx);
        if had_dot {
            ctx.push_prosody('.', src_idx);
        }
        emit_trailing_punct(ctx, trail, src_idx);
        return Some(1);
    }

    // 4. Bare hour + spaced `AM`/`PM` (`9 AM`, `12 PM`)
    if !had_dot
        && trail.is_empty()
        && let Ok(h) = core.parse::<u32>()
        && (1..=12).contains(&h)
        && let Some(nxt) = next_chunk
    {
        let (_, ncore_dot, ntrail) = strip_wrappers(nxt);
        if let Some(mer) = parse_meridiem(ncore_dot) {
            if let Some(hw) = number_to_words(&h.to_string(), NumberStyle::Cardinal) {
                ctx.push_words_phrase(&hw, src_idx, TAG_NUM);
            }
            ctx.push_spell(mer, src_idx + 1, false);
            emit_trailing_punct(ctx, ntrail, src_idx + 1);
            return Some(2);
        }
    }

    None
}

fn is_single_time_expr(s: &str) -> bool {
    if parse_hms(s).is_some() {
        return true;
    }
    let lower = s.to_ascii_lowercase();
    for suf in ["am", "pm", "a.m.", "p.m."] {
        if let Some(p) = lower.strip_suffix(suf) {
            if parse_hms(p).is_some() {
                return true;
            }
            if let Ok(h) = p.parse::<u32>()
                && (1..=12).contains(&h)
            {
                return true;
            }
        }
    }
    false
}

fn emit_single_time_expr(ctx: &mut EmitCtx<'_>, s: &str, src_idx: usize) {
    let lower = s.to_ascii_lowercase();
    for (suf, mer) in [("a.m.", "AM"), ("p.m.", "PM"), ("am", "AM"), ("pm", "PM")] {
        if let Some(p) = lower.strip_suffix(suf) {
            if parse_hms(p).is_some() {
                verbalize_parsed_time(ctx, p, Some(mer), src_idx, src_idx);
                return;
            }
            if let Ok(h) = p.parse::<u32>() {
                if let Some(hw) = number_to_words(&h.to_string(), NumberStyle::Cardinal) {
                    ctx.push_words_phrase(&hw, src_idx, TAG_NUM);
                }
                ctx.push_spell(mer, src_idx, false);
                return;
            }
        }
    }
    verbalize_parsed_time(ctx, s, None, src_idx, src_idx);
}

// ---------- Versions, IPs, Phones ----------

fn verbalize_ipv4_octets(ctx: &mut EmitCtx<'_>, octets: &[&str], src_idx: usize) {
    for (i, p) in octets.iter().enumerate() {
        if i > 0 {
            ctx.push_word("dot", src_idx, JoinMode::Space);
        }
        if p.len() >= 3 || (p.len() > 1 && p.starts_with('0')) {
            verbalize_digits_individually(ctx, p, src_idx);
        } else {
            verbalize_cardinal_digits(ctx, p, false, src_idx);
        }
    }
}

fn try_verbalize_ipv4_with_port(ctx: &mut EmitCtx<'_>, core: &str, src_idx: usize) -> bool {
    let Some((host, port)) = core.split_once(':') else {
        return false;
    };
    if port.is_empty()
        || port.len() > 5
        || !port.bytes().all(|b| b.is_ascii_digit())
        || port.parse::<u16>().is_err()
        || host.matches('.').count() != 3
    {
        return false;
    }
    let octets: Vec<&str> = host.split('.').collect();
    if octets
        .iter()
        .all(|p| !p.is_empty() && p.len() <= 3 && p.bytes().all(|b| b.is_ascii_digit()))
        && octets
            .iter()
            .all(|p| p.parse::<u16>().is_ok_and(|v| v <= 255))
    {
        verbalize_ipv4_octets(ctx, &octets, src_idx);
        ctx.push_word("colon", src_idx, JoinMode::Space);
        verbalize_digits_individually(ctx, port, src_idx);
        return true;
    }
    false
}

fn is_valid_semver_part(part: &str) -> bool {
    if part.is_empty()
        || part.starts_with(['.', '-'])
        || part.ends_with(['.', '-'])
        || part.contains("..")
        || !part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
    {
        return false;
    }
    // Leave versioned filenames (`v1.2.3-release.apk`, `foo-1.2.3-rc1.tar`) to filename handling.
    if let Some((_, ext)) = part.rsplit_once('.')
        && file_extension_spell_mode(&ext.to_ascii_lowercase()).is_some()
    {
        return false;
    }
    true
}

fn is_clearly_version_base(base: &str) -> bool {
    let v_prefixed = (base.starts_with('v') || base.starts_with('V'))
        && base.len() >= 4
        && base.as_bytes()[1].is_ascii_digit();
    base.matches('.').count() >= 2 || v_prefixed
}

/// Splits optional `SemVer` `-prerelease` and `+build` metadata (`v8.5.2-rc1`, `1.2.3-1+build.4`,
/// `1.2.3+build.4`) while rejecting invalid double `+`, file extensions, and numeric ranges (`1.5-2.0`).
fn split_semver_suffix(core: &str) -> Option<(&str, Option<&str>, Option<&str>)> {
    let (left, build) = match core.split_once('+') {
        Some((l, b)) => {
            if !is_valid_semver_part(b) {
                return None;
            }
            (l, Some(b))
        }
        None => (core, None),
    };
    let (base, pre) = match left.split_once('-') {
        Some((b, p)) => {
            if !is_valid_semver_part(p) {
                return None;
            }
            let starts_alpha = p.as_bytes()[0].is_ascii_alphabetic();
            if !(starts_alpha || is_clearly_version_base(b)) {
                return None;
            }
            (b, Some(p))
        }
        None => (left, None),
    };
    if build.is_some() && pre.is_none() && !is_clearly_version_base(base) {
        return None;
    }
    Some((base, pre, build))
}

fn verbalize_semver_part(ctx: &mut EmitCtx<'_>, part: &str, src_idx: usize) {
    for seg in part.split(['-', '.']) {
        if seg.is_empty() {
            continue;
        }
        if seg.bytes().all(|b| b.is_ascii_digit()) {
            if seg.len() <= 2 && !seg.starts_with('0') {
                verbalize_cardinal_digits(ctx, seg, false, src_idx);
            } else {
                verbalize_digits_individually(ctx, seg, src_idx);
            }
        } else if has_mixed_alpha_digit(seg) {
            verbalize_code_runs(ctx, seg, src_idx);
        } else {
            verbalize_label(ctx, seg, src_idx);
        }
    }
}

fn try_verbalize_version_or_ipv4(
    ctx: &mut EmitCtx<'_>,
    core: &str,
    prev_lower: Option<&str>,
    src_idx: usize,
) -> bool {
    // Optional `:PORT` on bare IPv4 (`192.168.1.1:8080`, `127.0.0.1:443`).
    if try_verbalize_ipv4_with_port(ctx, core, src_idx) {
        return true;
    }

    // Optional SemVer pre-release and/or build suffix (`v8.5.2-rc1`, `1.2.3-1+build.4`, `1.2.3+build.4`).
    let Some((ver_base, semver_pre, semver_build)) = split_semver_suffix(core) else {
        return false;
    };

    let (has_v_prefix, num_part) = if (ver_base.starts_with('v') || ver_base.starts_with('V'))
        && ver_base.len() >= 4
        && ver_base.as_bytes()[1].is_ascii_digit()
        && ver_base.contains('.')
    {
        (true, &ver_base[1..])
    } else {
        (false, ver_base)
    };
    let dot_count = num_part.matches('.').count();
    if dot_count == 0 {
        return false;
    }
    let parts: Vec<&str> = num_part.split('.').collect();
    if !parts
        .iter()
        .all(|p| !p.is_empty() && p.len() <= 5 && p.bytes().all(|b| b.is_ascii_digit()))
    {
        return false;
    }
    let version_cued = has_v_prefix || prev_lower.is_some_and(is_version_cue);

    // 4-octet IPv4 (when not explicitly version-cued and without SemVer suffix)
    if dot_count == 3
        && !version_cued
        && semver_pre.is_none()
        && semver_build.is_none()
        && parts
            .iter()
            .all(|p| p.parse::<u16>().is_ok_and(|v| v <= 255))
    {
        verbalize_ipv4_octets(ctx, &parts, src_idx);
        return true;
    }

    // Multi-dot Version (`16.0.4`, `1.2.3.4`, `v8.5.2-rc1`) or version-cued `v2.1` / `Android 16.0`
    if dot_count >= 2 || version_cued {
        if has_v_prefix {
            ctx.push_word("version", src_idx, JoinMode::Space);
        }
        for (i, p) in parts.iter().enumerate() {
            if i > 0 {
                ctx.push_word("point", src_idx, JoinMode::Space);
            }
            if p.len() > 1 && p.starts_with('0') {
                verbalize_digits_individually(ctx, p, src_idx);
            } else {
                verbalize_cardinal_digits(ctx, p, false, src_idx);
            }
        }
        if let Some(pre) = semver_pre {
            verbalize_semver_part(ctx, pre, src_idx);
        }
        if let Some(build) = semver_build {
            ctx.push_word("plus", src_idx, JoinMode::Space);
            verbalize_semver_part(ctx, build, src_idx);
        }
        return true;
    }
    false
}

/// Verbalizes dotted alphanumeric build/release IDs like `SQ3A.220605.009.A1.2022060701`.
fn try_verbalize_dotted_code(ctx: &mut EmitCtx<'_>, core: &str, src_idx: usize) -> bool {
    if core.matches('.').count() < 2 {
        return false;
    }
    let parts: Vec<&str> = core.split('.').collect();
    if parts.len() < 3
        || parts.len() > MAX_URL_SEGMENTS
        || !parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphanumeric()))
    {
        return false;
    }
    let has_digit = core.bytes().any(|b| b.is_ascii_digit());
    let has_alpha = core.bytes().any(|b| b.is_ascii_alphabetic());
    if !has_digit || !has_alpha {
        return false;
    }
    // Reject dotted initialisms attached to a year/section (`D.C.2026`, `U.S.101`, `U.S.C.1983a`):
    // any token beginning with >= 2 consecutive single-letter alphabetic segments is never a build ID.
    let starts_with_initialism = parts[0].len() == 1
        && parts[1].len() == 1
        && parts[0].as_bytes()[0].is_ascii_alphabetic()
        && parts[1].as_bytes()[0].is_ascii_alphabetic();
    let has_mixed_seg = parts.iter().any(|p| has_mixed_alpha_digit(p));
    if starts_with_initialism || (!has_mixed_seg && parts.len() < 4) {
        return false;
    }
    // Leave dotted filenames with known extensions (`foo.v2.apk`) to filename handling.
    if let Some(last) = parts.last()
        && file_extension_spell_mode(&last.to_ascii_lowercase()).is_some()
    {
        return false;
    }
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            ctx.push_word("dot", src_idx, JoinMode::Space);
        }
        if part.bytes().all(|b| b.is_ascii_digit()) {
            if part.len() <= 2 && !part.starts_with('0') {
                verbalize_cardinal_digits(ctx, part, false, src_idx);
            } else {
                verbalize_digits_individually(ctx, part, src_idx);
            }
        } else if has_mixed_alpha_digit(part) {
            verbalize_code_runs(ctx, part, src_idx);
        } else {
            verbalize_label(ctx, part, src_idx);
        }
    }
    true
}

/// Extracts an IPv6 address from a raw chunk without stripping trailing colons (`::`, `2001:db8::`).
fn extract_ipv6_candidate(raw: &str) -> Option<(&str, &str)> {
    let trimmed_start = raw.trim_start_matches(['(', '[', '{', '"', '«']);
    let mut end = trimmed_start.len();
    while end > 0 {
        let ch = trimmed_start[..end].chars().next_back()?;
        if matches!(
            ch,
            ')' | ']' | '}' | '"' | '»' | ',' | ';' | '!' | '?' | '.'
        ) {
            end -= ch.len_utf8();
        } else {
            break;
        }
    }
    let core = &trimmed_start[..end];
    if core.matches(':').count() >= 2 && Ipv6Addr::from_str(core).is_ok() {
        Some((core, &trimmed_start[end..]))
    } else {
        None
    }
}

fn verbalize_ipv6(ctx: &mut EmitCtx<'_>, s: &str, src_idx: usize) {
    let mut rest = s;
    let mut emitted = 0_usize;
    while !rest.is_empty() && emitted < MAX_URL_SEGMENTS {
        if let Some(after) = rest.strip_prefix("::") {
            ctx.push_word("double", src_idx, JoinMode::Space);
            ctx.push_word("colon", src_idx, JoinMode::Space);
            rest = after;
            emitted += 1;
        } else if let Some(after) = rest.strip_prefix(':') {
            ctx.push_word("colon", src_idx, JoinMode::Space);
            rest = after;
        } else {
            let end = rest.find(':').unwrap_or(rest.len());
            let grp = &rest[..end];
            if grp.contains('.') {
                for (di, part) in grp.split('.').enumerate() {
                    if di > 0 {
                        ctx.push_word("dot", src_idx, JoinMode::Space);
                    }
                    verbalize_digits_individually(ctx, part, src_idx);
                }
            } else {
                for ch in grp.chars() {
                    if ch.is_ascii_digit() {
                        verbalize_digits_individually(ctx, &ch.to_string(), src_idx);
                    } else if ch.is_ascii_alphabetic() {
                        ctx.push_spell(ch.to_ascii_uppercase().to_string(), src_idx, false);
                    }
                }
            }
            rest = &rest[end..];
            emitted += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_verbalize_phone(
    ctx: &mut EmitCtx<'_>,
    raw: &str,
    core: &str,
    had_dot: bool,
    trail: &str,
    next_chunk: Option<&str>,
    following_chunk: Option<&str>,
    src_idx: usize,
) -> Option<usize> {
    // 1. Multi-chunk parenthesized US/NANP phone: `+1 (202) 555-0100`
    if !had_dot
        && trail.is_empty()
        && let Some(cc) = core.strip_prefix('+')
        && (1..=3).contains(&cc.len())
        && cc.bytes().all(|b| b.is_ascii_digit())
        && let (Some(area_raw), Some(local_raw)) = (next_chunk, following_chunk)
        && let Some(area) = parse_paren_area_code(area_raw)
        && let Some((exch, sub, l_dot, l_trail)) = parse_local_phone_chunk(local_raw)
    {
        ctx.push_word("plus", src_idx, JoinMode::Space);
        verbalize_digits_individually(ctx, cc, src_idx);
        ctx.push_prosody(',', src_idx);
        verbalize_digits_individually(ctx, area, src_idx + 1);
        ctx.push_prosody(',', src_idx + 1);
        verbalize_digits_individually(ctx, exch, src_idx + 2);
        ctx.push_prosody(',', src_idx + 2);
        verbalize_digits_individually(ctx, sub, src_idx + 2);
        if l_dot {
            ctx.push_prosody('.', src_idx + 2);
        }
        emit_trailing_punct(ctx, l_trail, src_idx + 2);
        return Some(3);
    }

    // 2. Two-chunk parenthesized phone: `(202) 555-0100`
    if let Some(area) = parse_paren_area_code(raw)
        && let Some(local_raw) = next_chunk
        && let Some((exch, sub, l_dot, l_trail)) = parse_local_phone_chunk(local_raw)
    {
        verbalize_digits_individually(ctx, area, src_idx);
        ctx.push_prosody(',', src_idx);
        verbalize_digits_individually(ctx, exch, src_idx + 1);
        ctx.push_prosody(',', src_idx + 1);
        verbalize_digits_individually(ctx, sub, src_idx + 1);
        if l_dot {
            ctx.push_prosody('.', src_idx + 1);
        }
        emit_trailing_punct(ctx, l_trail, src_idx + 1);
        return Some(2);
    }

    // 3. Single-chunk hyphenated phone: `+1-555-123-4567`, `555-123-4567`
    let (plus, body) = match core.strip_prefix('+') {
        Some(b) => (true, b),
        None => (false, core),
    };
    let groups: Vec<&str> = body.split('-').collect();
    if groups.len() < 3 || groups.len() > 4 {
        return None;
    }
    if !groups
        .iter()
        .all(|g| !g.is_empty() && g.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let total_digits: usize = groups.iter().map(|g| g.len()).sum();
    if !(7..=15).contains(&total_digits) {
        return None;
    }
    verbalize_phone_groups(ctx, plus, &groups, src_idx);
    if had_dot {
        ctx.push_prosody('.', src_idx);
    }
    emit_trailing_punct(ctx, trail, src_idx);
    Some(1)
}

fn verbalize_phone_groups(ctx: &mut EmitCtx<'_>, plus: bool, groups: &[&str], src_idx: usize) {
    if plus {
        ctx.push_word("plus", src_idx, JoinMode::Space);
    }
    for (i, g) in groups.iter().enumerate() {
        if i > 0 {
            ctx.push_prosody(',', src_idx);
        }
        verbalize_digits_individually(ctx, g, src_idx);
    }
}

fn parse_paren_area_code(raw: &str) -> Option<&str> {
    let trimmed = raw.trim_start_matches(['"', '\'', '«']);
    let inner = trimmed.strip_prefix('(')?.strip_suffix(')')?;
    if inner.len() == 3 && inner.bytes().all(|b| b.is_ascii_digit()) {
        Some(inner)
    } else {
        None
    }
}

fn parse_local_phone_chunk(raw: &str) -> Option<(&str, &str, bool, &str)> {
    let (_, core_dot, trail) = strip_wrappers(raw);
    let (core, had_dot) = strip_single_trailing_dot(core_dot);
    let (exch, sub) = core.split_once('-')?;
    if exch.len() == 3
        && sub.len() == 4
        && exch.bytes().all(|b| b.is_ascii_digit())
        && sub.bytes().all(|b| b.is_ascii_digit())
    {
        Some((exch, sub, had_dot, trail))
    } else {
        None
    }
}

// ---------- Currency, Percent, Units, Fractions, Ranges, Numbers ----------

#[allow(clippy::too_many_lines)]
fn try_verbalize_currency(
    ctx: &mut EmitCtx<'_>,
    core: &str,
    had_dot: bool,
    trail: &str,
    next_chunk: Option<&str>,
    src_idx: usize,
) -> Option<usize> {
    let (sign_word, rest) = if let Some(r) = core.strip_prefix('-') {
        (Some("minus"), r)
    } else if let Some(r) = core.strip_prefix('+') {
        (Some("plus"), r)
    } else {
        (None, core)
    };
    let (sym, num_rest) = if let Some(r) = rest.strip_prefix("US$") {
        ("US$", r)
    } else if let Some(r) = rest.strip_prefix("C$") {
        ("C$", r)
    } else if let Some(r) = rest.strip_prefix("A$") {
        ("A$", r)
    } else if let Some(r) = rest.strip_prefix('$') {
        ("$", r)
    } else if let Some(r) = rest.strip_prefix('£') {
        ("£", r)
    } else if let Some(r) = rest.strip_prefix('€') {
        ("€", r)
    } else if let Some(r) = rest.strip_prefix('¥') {
        ("¥", r)
    } else {
        let r = rest.strip_prefix('₹')?;
        ("₹", r)
    };
    let (sign_word, num_rest) = if let Some(r) = num_rest.strip_prefix('-') {
        if sign_word.is_some() {
            return None;
        }
        (Some("minus"), r)
    } else if let Some(r) = num_rest.strip_prefix('+') {
        if sign_word.is_some() {
            return None;
        }
        (Some("plus"), r)
    } else {
        (sign_word, num_rest)
    };
    if num_rest.is_empty() || num_rest.starts_with(['-', '+']) {
        return None;
    }
    let (maj_s, maj_p, min_s, min_p) = currency_info(sym)?;

    // Check scale suffix (`$1.5M`, `$3bn`, `$500K`)
    let (num_str, scale_word) = extract_scale_suffix(num_rest);
    if !is_valid_number_str(num_str) {
        return None;
    }
    if let Some(sw) = sign_word {
        ctx.push_word(sw, src_idx, JoinMode::Space);
    }

    if let Some(scale) = scale_word {
        verbalize_number_or_decimal(ctx, num_str, src_idx);
        ctx.push_word(scale, src_idx, JoinMode::Space);
        ctx.push_word(maj_p, src_idx, JoinMode::Space);
        if had_dot {
            ctx.push_prosody('.', src_idx);
        }
        emit_trailing_punct(ctx, trail, src_idx);
        return Some(1);
    }

    // Check spaced scale word (`$5 million`)
    if !had_dot
        && trail.is_empty()
        && let Some(nxt) = next_chunk
    {
        let (_, ncore_dot, ntrail) = strip_wrappers(nxt);
        let (ncore, nhad_dot) = strip_single_trailing_dot(ncore_dot);
        if matches!(
            ncore.to_ascii_lowercase().as_str(),
            "thousand" | "million" | "billion" | "trillion"
        ) {
            verbalize_number_or_decimal(ctx, num_str, src_idx);
            ctx.push_word(ncore.to_ascii_lowercase(), src_idx + 1, JoinMode::Space);
            ctx.push_word(maj_p, src_idx + 1, JoinMode::Space);
            if nhad_dot {
                ctx.push_prosody('.', src_idx + 1);
            }
            emit_trailing_punct(ctx, ntrail, src_idx + 1);
            return Some(2);
        }
    }

    let cleaned = num_str.replace(',', "");
    let (whole, frac) = cleaned.split_once('.').unwrap_or((&cleaned, ""));
    if !frac.is_empty() && (min_p.is_empty() || frac.len() > 2) {
        verbalize_number_or_decimal(ctx, &cleaned, src_idx);
        ctx.push_word(maj_p, src_idx, JoinMode::Space);
    } else {
        // Only the fractional part is bounded to two digits. Keep the whole amount
        // as digits so even values beyond u64 use the normal digit-by-digit fallback.
        let whole = canonical_digits(whole);
        let minor = match frac.len() {
            0 => 0,
            1 => frac.parse::<u8>().ok()? * 10,
            _ => frac.parse::<u8>().ok()?,
        };
        if whole != "0" || minor == 0 {
            verbalize_cardinal_digits(ctx, whole, false, src_idx);
            ctx.push_word(
                if whole == "1" { maj_s } else { maj_p },
                src_idx,
                JoinMode::Space,
            );
        }
        if minor > 0 {
            if whole != "0" {
                ctx.push_word("and", src_idx, JoinMode::Space);
            }
            verbalize_cardinal_digits(ctx, &minor.to_string(), false, src_idx);
            ctx.push_word(
                if minor == 1 { min_s } else { min_p },
                src_idx,
                JoinMode::Space,
            );
        }
    }

    if had_dot {
        ctx.push_prosody('.', src_idx);
    }
    emit_trailing_punct(ctx, trail, src_idx);
    Some(1)
}

fn extract_scale_suffix(s: &str) -> (&str, Option<&'static str>) {
    let lower = s.to_ascii_lowercase();
    for (suf, word) in [
        ("bn", "billion"),
        ("mm", "million"),
        ("k", "thousand"),
        ("m", "million"),
        ("b", "billion"),
        ("t", "trillion"),
    ] {
        if let Some(pre) = lower.strip_suffix(suf)
            && !pre.is_empty()
            && pre.bytes().last().is_some_and(|b| b.is_ascii_digit())
        {
            return (&s[..pre.len()], Some(word));
        }
    }
    (s, None)
}

fn try_verbalize_percent(ctx: &mut EmitCtx<'_>, core: &str, src_idx: usize) -> bool {
    let (num_part, word) = if let Some(p) = core.strip_suffix('%') {
        (p, "percent")
    } else if let Some(p) = core.strip_suffix('‰') {
        (p, "per mille")
    } else {
        return false;
    };
    if num_part.is_empty() {
        return false;
    }
    // Range percent (`10-20%`, `10–20%`, `-5--1%`, `+2-+5%`)
    if let Some((a, b)) = split_signed_range(num_part)
        && is_valid_number_str(a)
        && is_valid_number_str(b)
    {
        verbalize_number_or_decimal(ctx, a, src_idx);
        ctx.push_word("to", src_idx, JoinMode::Space);
        verbalize_number_or_decimal(ctx, b, src_idx);
        ctx.push_words_phrase(word, src_idx, TAG_NOUN);
        return true;
    }
    if !is_valid_number_str(num_part) {
        return false;
    }
    verbalize_number_or_decimal(ctx, num_part, src_idx);
    ctx.push_words_phrase(word, src_idx, TAG_NOUN);
    true
}

fn try_verbalize_dimension_or_resolution(
    ctx: &mut EmitCtx<'_>,
    core: &str,
    src_idx: usize,
) -> bool {
    // Video resolutions (`480p`, `720p`, `1080p`, `1440p`, `2160p`)
    if matches!(core, "480p" | "720p" | "1080p" | "1440p" | "2160p") {
        let digits = &core[..core.len() - 1];
        if digits.len() == 4 {
            if let Some(yr) = number_to_words(digits, NumberStyle::Year) {
                ctx.push_words_phrase(&yr, src_idx, TAG_NUM);
            }
        } else {
            verbalize_cardinal_digits(ctx, digits, false, src_idx);
        }
        ctx.push_spell("P", src_idx, false);
        return true;
    }
    // `1920x1080` or `1920×1080`
    for sep in ['×', 'x', 'X'] {
        if let Some((a, b)) = core.split_once(sep)
            && !a.is_empty()
            && !b.is_empty()
            && a.bytes().all(|c| c.is_ascii_digit())
            && b.bytes().all(|c| c.is_ascii_digit())
        {
            verbalize_dim_part(ctx, a, src_idx);
            ctx.push_word("by", src_idx, JoinMode::Space);
            verbalize_dim_part(ctx, b, src_idx);
            return true;
        }
    }
    // `2x`, `1.5x`, `2×`
    if let Some(num) = core.strip_suffix(['×', 'x', 'X'])
        && !num.is_empty()
        && is_valid_number_str(num)
    {
        verbalize_number_or_decimal(ctx, num, src_idx);
        ctx.push_word("times", src_idx, JoinMode::Space);
        return true;
    }
    false
}

fn verbalize_dim_part(ctx: &mut EmitCtx<'_>, d: &str, src_idx: usize) {
    if d.len() == 4 && d.parse::<u32>().is_ok_and(|v| (1000..=2999).contains(&v)) {
        if let Some(yr) = number_to_words(d, NumberStyle::Year) {
            ctx.push_words_phrase(&yr, src_idx, TAG_NUM);
        }
    } else {
        verbalize_cardinal_digits(ctx, d, false, src_idx);
    }
}

/// Splits an approximate prefix (`~12`, `~12.5%`, `~100ms`, `≈3.5`) when followed by a number.
fn strip_approx_numeric_prefix(core: &str) -> Option<(&'static str, &str)> {
    let (word, rest) = if let Some(r) = core.strip_prefix('~') {
        ("about", r)
    } else {
        ("approximately", core.strip_prefix('≈')?)
    };
    let first = rest.as_bytes().first().copied()?;
    if first.is_ascii_digit() || matches!(first, b'+' | b'-' | b'.') {
        Some((word, rest))
    } else {
        None
    }
}

/// Splits a numeric range (`8-32`, `-5--1`, `-5–-1`, `60-120Hz`) into `(lhs, rhs)` while
/// preserving a leading sign on `lhs`.
fn split_signed_range(core: &str) -> Option<(&str, &str)> {
    let search_start = usize::from(core.starts_with(['-', '+']));
    if search_start >= core.len() {
        return None;
    }
    let tail = &core[search_start..];
    for sep in ['–', '-'] {
        if let Some(rel) = tail.find(sep) {
            let split_at = search_start + rel;
            let lhs = &core[..split_at];
            let rhs = &core[split_at + sep.len_utf8()..];
            if !lhs.is_empty() && !rhs.is_empty() {
                return Some((lhs, rhs));
            }
        }
    }
    None
}

fn try_verbalize_quantity_unit(
    ctx: &mut EmitCtx<'_>,
    core: &str,
    had_dot: bool,
    trail: &str,
    prev_lower: Option<&str>,
    next_chunk: Option<&str>,
    src_idx: usize,
) -> Option<usize> {
    // 0. Numeric range + attached unit (`8-32GB`, `60-120Hz`, `-5--1°C`, `10–20ms`)
    if let Some((a, rhs)) = split_signed_range(core)
        && is_valid_number_str(a)
    {
        let b_end = find_number_prefix_end(rhs);
        if b_end > 0 && b_end < rhs.len() {
            let b = &rhs[..b_end];
            let unit_str = &rhs[b_end..];
            if is_valid_number_str(b)
                && let Some((_sing, plur)) = unit_words(unit_str, true)
            {
                verbalize_number_or_decimal(ctx, a, src_idx);
                ctx.push_word("to", src_idx, JoinMode::Space);
                verbalize_number_or_decimal(ctx, b, src_idx);
                ctx.push_words_phrase(plur, src_idx, TAG_NOUN);
                if had_dot {
                    ctx.push_prosody('.', src_idx);
                }
                emit_trailing_punct(ctx, trail, src_idx);
                return Some(1);
            }
        }
    }

    // 0b. Numeric range + spaced unit (`8-32 GB`, `60-120 Hz`, `-5--1 °C`)
    if !had_dot
        && trail.is_empty()
        && let Some(nxt) = next_chunk
        && let Some((a, b)) = split_signed_range(core)
        && is_valid_number_str(a)
        && is_valid_number_str(b)
    {
        let (_, ncore_dot, ntrail) = strip_wrappers(nxt);
        let (ncore, nhad_dot) = strip_single_trailing_dot(ncore_dot);
        if let Some((_sing, plur)) = unit_words(ncore, false) {
            verbalize_number_or_decimal(ctx, a, src_idx);
            ctx.push_word("to", src_idx, JoinMode::Space);
            verbalize_number_or_decimal(ctx, b, src_idx);
            ctx.push_words_phrase(plur, src_idx + 1, TAG_NOUN);
            if nhad_dot {
                ctx.push_prosody('.', src_idx + 1);
            }
            emit_trailing_punct(ctx, ntrail, src_idx + 1);
            return Some(2);
        }
    }

    // 1. Attached unit (`100ms`, `25GB`, `72°F`, `22°C`, `90°`, `5km`)
    let split_pos = find_number_prefix_end(core);
    if split_pos > 0 && split_pos < core.len() {
        let num_str = &core[..split_pos];
        let unit_str = &core[split_pos..];
        let blocked_byte_designator = unit_str == "B"
            && prev_lower.is_some_and(|p| is_designator_cue(p.trim_end_matches('.')));
        if !blocked_byte_designator
            && is_valid_number_str(num_str)
            && let Some((sing, plur)) = unit_words(unit_str, true)
        {
            let is_one = matches!(num_str, "1" | "+1" | "-1");
            verbalize_number_or_decimal(ctx, num_str, src_idx);
            ctx.push_words_phrase(if is_one { sing } else { plur }, src_idx, TAG_NOUN);
            if had_dot {
                ctx.push_prosody('.', src_idx);
            }
            emit_trailing_punct(ctx, trail, src_idx);
            return Some(1);
        }
    }

    // 2. Spaced unit (`25 GB`, `100 ms`, `50 MB/s`, `72 °F`)
    if !had_dot
        && trail.is_empty()
        && is_valid_number_str(core)
        && let Some(nxt) = next_chunk
    {
        let (_, ncore_dot, ntrail) = strip_wrappers(nxt);
        let (ncore, nhad_dot) = strip_single_trailing_dot(ncore_dot);
        if let Some((sing, plur)) = unit_words(ncore, false) {
            let is_one = matches!(core, "1" | "+1" | "-1");
            verbalize_number_or_decimal(ctx, core, src_idx);
            ctx.push_words_phrase(if is_one { sing } else { plur }, src_idx + 1, TAG_NOUN);
            if nhad_dot {
                ctx.push_prosody('.', src_idx + 1);
            }
            emit_trailing_punct(ctx, ntrail, src_idx + 1);
            return Some(2);
        }
    }
    None
}

fn find_number_prefix_end(s: &str) -> usize {
    let mut end = 0;
    for (idx, ch) in s.char_indices() {
        if ch.is_ascii_digit() || (idx == 0 && matches!(ch, '-' | '+')) || matches!(ch, '.' | ',') {
            end = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

fn try_consume_fraction_unit(
    ctx: &mut EmitCtx<'_>,
    had_dot: bool,
    trail: &str,
    unit_chunk: Option<&str>,
    plural: bool,
    unit_src_idx: usize,
) -> bool {
    if !had_dot
        && trail.is_empty()
        && let Some(nxt) = unit_chunk
    {
        let (_, ncore_dot, ntrail) = strip_wrappers(nxt);
        let (ncore, nhad_dot) = strip_single_trailing_dot(ncore_dot);
        // Never expand lowercase English pronoun `"us"` as microseconds after a fraction (`1/2 us`).
        if ncore != "us"
            && let Some((sing, plur)) = unit_words(ncore, false)
        {
            ctx.push_words_phrase(if plural { plur } else { sing }, unit_src_idx, TAG_NOUN);
            if nhad_dot {
                ctx.push_prosody('.', unit_src_idx);
            }
            emit_trailing_punct(ctx, ntrail, unit_src_idx);
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn try_verbalize_fraction(
    ctx: &mut EmitCtx<'_>,
    core: &str,
    had_dot: bool,
    trail: &str,
    next_chunk: Option<&str>,
    following_chunk: Option<&str>,
    src_idx: usize,
) -> Option<usize> {
    // Unicode vulgar fraction (`½`, `-½`, `¾`, `½tsp`) and mixed integer + vulgar fraction (`1½`, `1½tsp`)
    let (neg_frac, frac_core) = match core.strip_prefix('-') {
        Some(rest) if !rest.is_empty() => (true, rest),
        _ => (false, core),
    };
    let digit_prefix_end = frac_core
        .bytes()
        .take_while(u8::is_ascii_digit)
        .count();
    if let Some(frac_ch) = frac_core[digit_prefix_end..].chars().next()
        && let Some((n, d)) = vulgar_fraction(frac_ch)
    {
        let prefix = &frac_core[..digit_prefix_end];
        let unit_suffix = &frac_core[digit_prefix_end + frac_ch.len_utf8()..];
        let attached_unit = if unit_suffix.is_empty() {
            None
        } else {
            Some(unit_words(unit_suffix, true)?)
        };
        if neg_frac {
            ctx.push_word("minus", src_idx, JoinMode::Space);
        }
        let plural_unit = if prefix.is_empty() {
            verbalize_simple_fraction(ctx, n, d, src_idx);
            false
        } else {
            verbalize_cardinal_digits(ctx, prefix, false, src_idx);
            ctx.push_word("and", src_idx, JoinMode::Space);
            if n == 1 && (d == 2 || d == 4) {
                ctx.push_word("a", src_idx, JoinMode::Space);
                ctx.push_word(
                    if d == 2 { "half" } else { "quarter" },
                    src_idx,
                    JoinMode::Space,
                );
            } else {
                verbalize_simple_fraction(ctx, n, d, src_idx);
            }
            true
        };
        if let Some((sing, plur)) = attached_unit {
            ctx.push_words_phrase(if plural_unit { plur } else { sing }, src_idx, TAG_NOUN);
            if had_dot {
                ctx.push_prosody('.', src_idx);
            }
            emit_trailing_punct(ctx, trail, src_idx);
            return Some(1);
        }
        if try_consume_fraction_unit(ctx, had_dot, trail, next_chunk, plural_unit, src_idx + 1) {
            return Some(2);
        }
        if had_dot {
            ctx.push_prosody('.', src_idx);
        }
        emit_trailing_punct(ctx, trail, src_idx);
        return Some(1);
    }
    if core == "24/7" {
        ctx.push_words_phrase("twenty-four seven", src_idx, TAG_NUM);
        if had_dot {
            ctx.push_prosody('.', src_idx);
        }
        emit_trailing_punct(ctx, trail, src_idx);
        return Some(1);
    }
    // Mixed number `1 1/2` (and optional attached/spaced unit `1 1/2tsp`, `1 1/2 tsp`)
    if !had_dot
        && trail.is_empty()
        && core.bytes().all(|b| b.is_ascii_digit())
        && let Some(nxt) = next_chunk
    {
        let (_, ncore_dot, ntrail) = strip_wrappers(nxt);
        let (ncore, nhad_dot) = strip_single_trailing_dot(ncore_dot);
        if let Some(frac) = parse_proper_slash_fraction(ncore)
            && frac.sign.is_none()
        {
            verbalize_cardinal_digits(ctx, core, false, src_idx);
            ctx.push_word("and", src_idx + 1, JoinMode::Space);
            if frac.num == 1 && (frac.den == 2 || frac.den == 4) {
                ctx.push_word("a", src_idx + 1, JoinMode::Space);
                ctx.push_word(
                    if frac.den == 2 { "half" } else { "quarter" },
                    src_idx + 1,
                    JoinMode::Space,
                );
            } else {
                verbalize_simple_fraction(ctx, frac.num, frac.den, src_idx + 1);
            }
            if let Some((_sing, plur)) = frac.unit {
                ctx.push_words_phrase(plur, src_idx + 1, TAG_NOUN);
            } else if try_consume_fraction_unit(
                ctx,
                nhad_dot,
                ntrail,
                following_chunk,
                true,
                src_idx + 2,
            ) {
                return Some(3);
            }
            if nhad_dot {
                ctx.push_prosody('.', src_idx + 1);
            }
            emit_trailing_punct(ctx, ntrail, src_idx + 1);
            return Some(2);
        }
    }
    if let Some(frac) = parse_proper_slash_fraction(core) {
        if let Some(sign_word) = frac.sign {
            ctx.push_word(sign_word, src_idx, JoinMode::Space);
        }
        verbalize_simple_fraction(ctx, frac.num, frac.den, src_idx);
        if let Some((sing, _plur)) = frac.unit {
            ctx.push_words_phrase(sing, src_idx, TAG_NOUN);
        } else if try_consume_fraction_unit(ctx, had_dot, trail, next_chunk, false, src_idx + 1) {
            return Some(2);
        }
        if had_dot {
            ctx.push_prosody('.', src_idx);
        }
        emit_trailing_punct(ctx, trail, src_idx);
        return Some(1);
    }
    if let Some((ns, ds)) = core.split_once('/')
        && ns.bytes().all(|b| b.is_ascii_digit())
        && ds.bytes().all(|b| b.is_ascii_digit())
        && ns.parse::<u32>().is_ok()
        && ds.parse::<u32>().is_ok_and(|d| d > 0)
    {
        verbalize_cardinal_digits(ctx, ns, false, src_idx);
        ctx.push_word("slash", src_idx, JoinMode::Space);
        verbalize_cardinal_digits(ctx, ds, false, src_idx);
        if had_dot {
            ctx.push_prosody('.', src_idx);
        }
        emit_trailing_punct(ctx, trail, src_idx);
        return Some(1);
    }
    None
}

struct ProperSlashFraction {
    sign: Option<&'static str>,
    num: u32,
    den: u32,
    unit: Option<(&'static str, &'static str)>,
}

fn parse_proper_slash_fraction(s: &str) -> Option<ProperSlashFraction> {
    let (ns_raw, ds_rest) = s.split_once('/')?;
    let (sign, ns) = if let Some(rest) = ns_raw.strip_prefix('+') {
        (Some("plus"), rest)
    } else if let Some(rest) = ns_raw.strip_prefix('-') {
        (Some("minus"), rest)
    } else {
        (None, ns_raw)
    };
    if ns.is_empty() || !ns.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let d_end = ds_rest.bytes().take_while(u8::is_ascii_digit).count();
    let ds = &ds_rest[..d_end];
    let unit_suffix = &ds_rest[d_end..];
    let num = ns.parse::<u32>().ok()?;
    let den = ds.parse::<u32>().ok()?;
    if num < 1 || num >= den || den > 16 {
        return None;
    }
    let unit = if unit_suffix.is_empty() {
        None
    } else {
        Some(unit_words(unit_suffix, true)?)
    };
    Some(ProperSlashFraction {
        sign,
        num,
        den,
        unit,
    })
}

fn verbalize_simple_fraction(ctx: &mut EmitCtx<'_>, n: u32, d: u32, src_idx: usize) {
    if let Some(nw) = number_to_words(&n.to_string(), NumberStyle::Cardinal) {
        ctx.push_words_phrase(&nw, src_idx, TAG_NUM);
    }
    let denom = match d {
        2 => {
            if n == 1 {
                "half".to_owned()
            } else {
                "halves".to_owned()
            }
        }
        4 => {
            if n == 1 {
                "quarter".to_owned()
            } else {
                "quarters".to_owned()
            }
        }
        _ => {
            let base = number_to_words(&d.to_string(), NumberStyle::Ordinal).unwrap_or_default();
            if n == 1 { base } else { format!("{base}s") }
        }
    };
    ctx.push_words_phrase(&denom, src_idx, TAG_NUM);
}

fn try_verbalize_numeric_range(ctx: &mut EmitCtx<'_>, core: &str, src_idx: usize) -> bool {
    if let Some((a, b)) = split_signed_range(core)
        && is_valid_number_str(a)
        && is_valid_number_str(b)
    {
        verbalize_number_or_decimal(ctx, a, src_idx);
        ctx.push_word("to", src_idx, JoinMode::Space);
        verbalize_number_or_decimal(ctx, b, src_idx);
        return true;
    }
    false
}

fn chunk_core_lower(chunk: &SourceChunk) -> String {
    let (_, core_dot, _) = strip_wrappers(&chunk.text);
    core_dot.trim_end_matches('.').to_ascii_lowercase()
}

fn ends_with_sentence_punct(raw: &str) -> bool {
    raw.trim_end_matches([')', ']', '}', '"', '\'', '»'])
        .ends_with(['.', '!', '?'])
}

fn has_emergency_call_context(
    chunks: &[SourceChunk],
    next_chunk: Option<&str>,
    src_idx: usize,
) -> bool {
    // Immediate emergency-service nouns right after `911` (`911 emergency`, `911 operator`, `911 dispatch`).
    if let Some(nxt) = next_chunk {
        let (_, nc, _) = strip_wrappers(nxt);
        let nl = nc.trim_end_matches('.').to_ascii_lowercase();
        if matches!(nl.as_str(), "emergency" | "operator" | "dispatch") {
            return true;
        }
    }
    // Immediate `emergency 911` or dialing/calling verb within 3 tokens (`call 911`, `dial 911`,
    // `calling 911`, `I called 911`, `Call us at 911`), never crossing sentence or clause punctuation.
    let start = src_idx.saturating_sub(3);
    for i in (start..src_idx).rev() {
        let prev = &chunks[i];
        if ends_with_sentence_punct(&prev.text) || prev.text.ends_with([',', ';']) {
            break;
        }
        let word = chunk_core_lower(prev);
        if i + 1 == src_idx && word == "emergency" {
            return true;
        }
        let preceded_by_det = i > 0
            && matches!(
                chunk_core_lower(&chunks[i - 1]).as_str(),
                "the" | "a" | "an" | "my" | "your" | "this" | "that" | "their" | "our" | "his"
                    | "her"
            );
        if matches!(
            word.as_str(),
            "dial" | "dialed" | "dialled" | "dialing" | "called" | "calling" | "phoned"
        ) || (matches!(word.as_str(), "call" | "phone") && !preceded_by_det)
        {
            return true;
        }
    }
    false
}

fn compact_phone_digits(core: &str) -> Option<&str> {
    let digits = core.strip_prefix('+')?;
    ((10..=15).contains(&digits.len())
        && !digits.starts_with('0')
        && digits.bytes().all(|b| b.is_ascii_digit()))
    .then_some(digits)
}

fn number_context_core(raw: &str) -> &str {
    // The sentence period may be inside or outside a closing parenthesis.
    strip_wrappers(raw.trim_end_matches('.'))
        .1
        .trim_end_matches('.')
}

fn has_numeric_operand(op: &SourceChunk, other: &SourceChunk, label: Option<&SourceChunk>) -> bool {
    if !matches!(op.text.as_str(), "-" | "/" | "*" | "^") {
        return false;
    }
    // In "x=5 * ..." or "... / 1000=y", only the side facing the
    // operator is the operand. A URL query is not an equation.
    let token = number_context_core(&other.text);
    if token.contains('?') {
        return false;
    }
    let adjacent = if other.orig_start < op.orig_start {
        token.rsplit_once(is_math_operator_char).map(|(_, rhs)| rhs)
    } else {
        token.split_once(is_math_operator_char).map(|(lhs, _)| lhs)
    };
    let operand = adjacent.map_or(token, number_context_core);
    let percentage = operand.strip_suffix(['%', '‰']);
    let explicit = matches!(op.text.as_str(), "*" | "^");
    if !is_valid_number_str(percentage.unwrap_or(operand)) {
        if let Some(amount) = operand.strip_prefix(['$', '£', '€', '¥', '₹']) {
            return is_valid_number_str(amount);
        }
        // Require numbers on both sides of a compact expression. A date
        // like 10/12 can itself be a label next to a slash or dash.
        let binary = |c| matches!(c, '+' | '*' | '^') || (explicit && matches!(c, '-' | '/'));
        return operand
            .split_once(binary)
            .is_some_and(|(a, b)| is_valid_number_str(a) && is_valid_number_str(b));
    }
    // A slash or dash can separate a phone from another phone or a label
    // ("Ext. 5", "2 missed calls", "80% battery"). Equations take precedence.
    let label = label.map(|c| number_context_core(&c.text));
    if explicit
        || adjacent.is_some()
        || label.is_some_and(|s| {
            matches!(s, "+" | "-" | "*" | "/" | "^" | "%")
                || s.chars().any(is_math_operator_char)
                || currency_info(s).is_some()
        })
    {
        return true;
    }
    if compact_phone_digits(operand).is_some() {
        return false;
    }
    label.is_none() || (percentage.is_none() && !operand.bytes().all(|b| b.is_ascii_digit()))
}

// Contacts can supply a single international number with no separators.
fn try_verbalize_compact_phone(
    ctx: &mut EmitCtx<'_>,
    core: &str,
    chunks: &[SourceChunk],
    next: Option<&str>,
    src_idx: usize,
) -> bool {
    let Some(digits) = compact_phone_digits(core) else {
        return false;
    };
    let left = &chunks[..src_idx];
    let right = &chunks[src_idx + 1..];
    let eq = equation_context(chunks, src_idx);
    if eq.prev_chunk_math_op
        || eq.next_chunk_math_op
        || left
            .last()
            .is_some_and(|c| currency_info(number_context_core(&c.text)).is_some())
        || next
            .map(number_context_core)
            .is_some_and(|s| s == "%" || currency_info(s).is_some())
        || next_chunk_is_count_noun(next)
        || matches!(left, [before @ .., lhs, op] if has_numeric_operand(op, lhs, before.last()))
        || matches!(right, [op, rhs, after @ ..] if has_numeric_operand(
            op, rhs, after.first().filter(|_| !ends_sentence_or_clause(&rhs.text))))
    {
        return false;
    }
    if digits.len() == 11 && digits.starts_with('1') {
        // Match +1-650-555-0123. Other country codes have variable lengths.
        let groups = [&digits[..1], &digits[1..4], &digits[4..7], &digits[7..]];
        verbalize_phone_groups(ctx, true, &groups, src_idx);
    } else {
        verbalize_phone_groups(ctx, true, &[digits], src_idx);
    }
    true
}

fn try_verbalize_number(
    ctx: &mut EmitCtx<'_>,
    core: &str,
    chunks: &[SourceChunk],
    prev_lower: Option<&str>,
    next_chunk: Option<&str>,
    src_idx: usize,
) -> bool {
    // Ordinals (`1st`, `21st`, `1,000th`)
    if let Some((raw, suffix)) = ordinal_parts(core) {
        let cleaned = raw.replace(',', "");
        let digits = canonical_digits(&cleaned);
        if digits.len() <= MAX_NUMBER_DIGITS
            && let Some(ord) = number_to_words(digits, NumberStyle::Ordinal)
        {
            ctx.push_words_phrase(&ord, src_idx, TAG_NUM);
        } else {
            verbalize_digits_individually(ctx, digits, src_idx);
            ctx.push_spell(suffix, src_idx, false);
        }
        return true;
    }

    // Decades (`1990s`, `'90s`, `90s`)
    let lower = core.to_ascii_lowercase();
    if let Some(stem) = lower.strip_suffix('s') {
        let stem_clean = stem.strip_prefix('\'').unwrap_or(stem);
        if (stem_clean.len() == 4 || stem_clean.len() == 2)
            && stem_clean.ends_with('0')
            && stem_clean.bytes().all(|b| b.is_ascii_digit())
            && let Ok(val) = stem_clean.parse::<u64>()
        {
            if stem_clean.len() == 4 && val == 2000 {
                ctx.push_words_phrase("two thousands", src_idx, TAG_NUM);
                return true;
            }
            if let Some(words) = number_to_words(
                stem_clean,
                if stem_clean.len() == 4 {
                    NumberStyle::Year
                } else {
                    NumberStyle::Cardinal
                },
            ) {
                let pluralized = pluralize_decade_words(&words);
                ctx.push_words_phrase(&pluralized, src_idx, TAG_NUM);
                return true;
            }
        }
    }

    if !is_valid_number_str(core) {
        return false;
    }

    let cleaned = core.replace(',', "");
    let prev1_is_code_cue = src_idx >= 1
        && !ends_with_sentence_punct(&chunks[src_idx - 1].text)
        && prev_lower.is_some_and(is_digit_code_cue);
    let prev2_is_code_cue = src_idx >= 2
        && !ends_with_sentence_punct(&chunks[src_idx - 2].text)
        && !ends_with_sentence_punct(&chunks[src_idx - 1].text)
        && (chunks[src_idx - 1].text == ":"
            || prev_lower.is_some_and(|p| matches!(p, "is" | "was" | "be" | ":" | "#")))
        && is_digit_code_cue(&chunk_core_lower(&chunks[src_idx - 2]));
    let code_cued = prev1_is_code_cue || prev2_is_code_cue;
    let next_modifies_num = if chunks[src_idx]
        .text
        .trim_end_matches([')', ']', '}', '"', '\'', '»'])
        .ends_with(['.', '!', '?', ',', ';', ':'])
    {
        None
    } else {
        next_chunk
    };
    // Units, currencies, percentages and ranges have already been handled.
    if try_verbalize_compact_phone(ctx, core, chunks, next_modifies_num, src_idx) {
        return true;
    }
    // Code cue (`PIN 482910`, `code is 123456`, `Code : 482917`) or emergency `911` or leading zero (`007`) or >9 bare digits
    if !core.contains(',')
        && !core.contains('.')
        && !core.starts_with(['-', '+'])
        && ((cleaned.len() > 1 && cleaned.starts_with('0'))
            || cleaned.len() > 9
            || (code_cued
                && (4..=12).contains(&cleaned.len())
                && !next_chunk_is_count_noun(next_modifies_num))
            || (cleaned == "911"
                && !next_chunk_is_count_noun(next_modifies_num)
                && has_emergency_call_context(chunks, next_modifies_num, src_idx)))
    {
        verbalize_digits_individually(ctx, &cleaned, src_idx);
        return true;
    }

    // Bare 4-digit year (`1984`, `2026`) unless comma-grouped, signed, or followed by plural count noun
    if !core.contains(',')
        && !core.contains('.')
        && !core.starts_with(['-', '+'])
        && cleaned.len() == 4
        && let Ok(y) = cleaned.parse::<u32>()
        && (1000..=2999).contains(&y)
        && !next_chunk_is_count_noun(next_modifies_num)
        && let Some(yr) = number_to_words(&cleaned, NumberStyle::Year)
    {
        ctx.push_words_phrase(&yr, src_idx, TAG_NUM);
        return true;
    }

    verbalize_number_or_decimal(ctx, core, src_idx);
    true
}

fn next_chunk_is_count_noun(next_chunk: Option<&str>) -> bool {
    let Some(nxt) = next_chunk else { return false };
    let (_, core, _) = strip_wrappers(nxt);
    let lower = core.trim_end_matches('.').to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "items"
            | "bytes"
            | "bits"
            | "files"
            | "users"
            | "messages"
            | "people"
            | "residents"
            | "patients"
            | "characters"
            | "chars"
            | "tokens"
            | "records"
            | "entries"
            | "days"
            | "hours"
            | "minutes"
            | "seconds"
            | "dollars"
            | "euros"
            | "pounds"
            | "percent"
            | "pixels"
            | "steps"
            | "words"
            | "lines"
            | "pages"
            | "times"
            | "samples"
            | "frames"
            | "meters"
            | "feet"
            | "miles"
            | "years"
    )
}

fn ordinal_parts(s: &str) -> Option<(&str, &'static str)> {
    if !s.as_bytes().first()?.is_ascii_digit() {
        return None;
    }
    let (digits, suffix) = s.split_at_checked(s.len().checked_sub(2)?)?;
    if !is_valid_unsigned_integer_str(digits) {
        return None;
    }
    // Once grouping is validated, the last two digits are always contiguous.
    let expected = match digits.as_bytes() {
        [.., b'1', _] => "th",
        [.., b'1'] => "st",
        [.., b'2'] => "nd",
        [.., b'3'] => "rd",
        _ => "th",
    };
    suffix
        .eq_ignore_ascii_case(expected)
        .then_some((digits, expected))
}

fn canonical_digits(digits: &str) -> &str {
    match digits.trim_start_matches('0') {
        "" => "0",
        significant => significant,
    }
}

fn pluralize_decade_words(words: &str) -> String {
    if let Some(stem) = words.strip_suffix('y') {
        format!("{stem}ies")
    } else {
        format!("{words}s")
    }
}

fn is_valid_number_str(s: &str) -> bool {
    let unsigned = s.strip_prefix(['-', '+']).unwrap_or(s);
    if unsigned.is_empty() {
        return false;
    }
    let (int_part, frac_part) = match unsigned.split_once('.') {
        Some((i, f)) => {
            if f.contains('.') || f.is_empty() || !f.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
            (i, Some(f))
        }
        None => (unsigned, None),
    };
    if int_part.is_empty() {
        return frac_part.is_some();
    }
    is_valid_unsigned_integer_str(int_part)
}

fn is_valid_unsigned_integer_str(s: &str) -> bool {
    if let Some((first, rest)) = s.split_once(',') {
        (1..=3).contains(&first.len())
            && first.bytes().all(|b| b.is_ascii_digit())
            && rest
                .split(',')
                .all(|g| g.len() == 3 && g.bytes().all(|b| b.is_ascii_digit()))
    } else {
        !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
    }
}

fn verbalize_number_or_decimal(ctx: &mut EmitCtx<'_>, s: &str, src_idx: usize) {
    let (sign_word, unsigned) = if let Some(u) = s.strip_prefix('-') {
        (Some("minus"), u)
    } else if let Some(u) = s.strip_prefix('+') {
        (Some("plus"), u)
    } else {
        (None, s)
    };
    let cleaned = unsigned.replace(',', "");
    if let Some((int_part, frac_part)) = cleaned.split_once('.') {
        if let Some(sw) = sign_word {
            ctx.push_word(sw, src_idx, JoinMode::Space);
        }
        if !int_part.is_empty() {
            verbalize_cardinal_digits(ctx, int_part, false, src_idx);
        }
        ctx.push_word("point", src_idx, JoinMode::Space);
        verbalize_digits_individually(ctx, frac_part, src_idx);
    } else {
        if let Some(sw) = sign_word {
            ctx.push_word(sw, src_idx, JoinMode::Space);
        }
        verbalize_cardinal_digits(ctx, &cleaned, false, src_idx);
    }
}

fn verbalize_cardinal_digits(ctx: &mut EmitCtx<'_>, digits: &str, negative: bool, src_idx: usize) {
    if negative {
        ctx.push_word("minus", src_idx, JoinMode::Space);
    }
    if digits.len() <= MAX_NUMBER_DIGITS
        && let Some(words) = number_to_words(digits, NumberStyle::Cardinal)
    {
        ctx.push_words_phrase(&words, src_idx, TAG_NUM);
    } else {
        verbalize_digits_individually(ctx, digits, src_idx);
    }
}

fn verbalize_digits_individually(ctx: &mut EmitCtx<'_>, digits: &str, src_idx: usize) {
    const DIGITS: [&str; 10] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    ];
    for b in digits.bytes().take(32) {
        if b.is_ascii_digit() {
            ctx.push_word_with_tag(
                DIGITS[usize::from(b - b'0')],
                src_idx,
                JoinMode::Space,
                TAG_NUM,
                None,
                None,
                None,
            );
        }
    }
}

// ---------- Abbreviations, Initials, Filenames, Brands, Codes, Words ----------

fn is_highway_prev(chunks: &[SourceChunk], prev_lower: Option<&str>, src_idx: usize) -> bool {
    let Some(prev) = prev_lower else {
        return false;
    };
    if let Some((_, num)) = prev.split_once('-')
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
        && matches!(prev.split_once('-').map(|(p, _)| p), Some("i" | "us" | "sr"))
    {
        return true;
    }
    prev.bytes().all(|b| b.is_ascii_digit())
        && src_idx >= 2
        && matches!(
            chunk_core_lower(&chunks[src_idx - 2]).as_str(),
            "hwy" | "highway" | "interstate" | "route" | "rt" | "rte"
        )
}

fn next_starts_with_street_number(next_chunk: Option<&str>) -> bool {
    let Some(nxt) = next_chunk else { return false };
    let (_, core_dot, _) = strip_wrappers(nxt);
    let core = core_dot.trim_end_matches('.');
    if core.is_empty() || !core.as_bytes()[0].is_ascii_digit() {
        return false;
    }
    // Accept street ordinals (`42nd`, `1,000th`) or 1-4 digit street numbers (`1200`),
    // rejecting 5-digit US ZIP codes (`Omaha, NE 68102`).
    ordinal_parts(core).is_some()
        || ((1..=4).contains(&core.len()) && core.bytes().all(|b| b.is_ascii_digit()))
}

fn next_is_unit_designator(next_chunk: Option<&str>, allow_single_letter: bool) -> bool {
    next_chunk.is_some_and(|nxt| {
        let (_, nc, _) = strip_wrappers(nxt);
        let nc = nc.trim_end_matches(['.', '"', ')', ']', '}', '»']);
        !nc.is_empty()
            && (nc.as_bytes()[0].is_ascii_digit()
                || (allow_single_letter
                    && nc.len() == 1
                    && nc.as_bytes()[0].is_ascii_uppercase()
                    && nc != "I"
                    && nc != "A"))
    })
}

#[allow(clippy::too_many_lines)]
fn try_verbalize_abbreviation_or_initial(
    ctx: &mut EmitCtx<'_>,
    core_with_dot: &str,
    trail: &str,
    chunks: &[SourceChunk],
    prev_lower: Option<&str>,
    next_chunk: Option<&str>,
    src_idx: usize,
) -> bool {
    let lower = core_with_dot.to_ascii_lowercase();

    // Undotted `vs` / `Vs` -> `versus` (keep uppercase `VS` untouched unless dotted `vs.`)
    if matches!(core_with_dot, "vs" | "Vs") {
        ctx.push_word("versus", src_idx, JoinMode::Space);
        emit_trailing_punct(ctx, trail, src_idx);
        return true;
    }

    // Undotted unambiguous street/road abbreviations (`Blvd`, `Hwy`, `Pkwy`, `Expy`, `Fwy`, `Tpke`, `Bldg`)
    if let Some(exp) = match lower.as_str() {
        "blvd" => Some("boulevard"),
        "hwy" => Some("highway"),
        "pkwy" => Some("parkway"),
        "expy" => Some("expressway"),
        "fwy" => Some("freeway"),
        "tpke" => Some("turnpike"),
        "bldg" => Some("building"),
        _ => None,
    } {
        ctx.push_words_phrase(exp, src_idx, TAG_NOUN);
        emit_trailing_punct(ctx, trail, src_idx);
        return true;
    }

    // Context-safe Title-case address abbreviations (`42nd Ave`, `Main Rd`, `Main St`, `Apt 4B`, `Apt. 4B`, `Ste. 200`).
    // Unify street-suffix gating (`prev_is_street_prefix || !trail.is_empty() || !next_is_non_dir_title`)
    // so proper names (`Ave Maria`, `Ave Maria's`, `Ave Verum Corpus`, `Sault Ste. Marie`, `St John`)
    // and lowercase prose (`That was apt. 2 more people agreed.`) stay intact.
    let next_is_non_dir_title = next_chunk.is_some_and(|nxt| {
        let (_, nc, _) = strip_wrappers(nxt);
        let nc = nc.trim_end_matches('.');
        starts_with_upper_alpha(nxt)
            && !matches!(nc, "N" | "S" | "E" | "W" | "NE" | "NW" | "SE" | "SW")
    });
    let prev_is_street_prefix = prev_lower.and_then(ordinal_parts).is_some()
        || (src_idx >= 2
            && starts_with_upper_alpha(&chunks[src_idx - 1].text)
            && {
                let p2 = chunk_core_lower(&chunks[src_idx - 2]);
                (!p2.is_empty() && p2.bytes().all(|b| b.is_ascii_digit()))
                    || matches!(p2.as_str(), "n" | "s" | "e" | "w" | "ne" | "nw" | "se" | "sw")
            });
    if prev_lower.is_some()
        && matches!(core_with_dot, "Ave" | "Rd")
        && (prev_is_street_prefix || !trail.is_empty() || !next_is_non_dir_title)
    {
        let word = if core_with_dot == "Ave" {
            "avenue"
        } else {
            "road"
        };
        ctx.push_word(word, src_idx, JoinMode::Space);
        emit_trailing_punct(ctx, trail, src_idx);
        return true;
    }
    if core_with_dot == "St" {
        if prev_lower.is_some()
            && (prev_is_street_prefix || !trail.is_empty() || !next_is_non_dir_title)
        {
            ctx.push_word("street", src_idx, JoinMode::Space);
            emit_trailing_punct(ctx, trail, src_idx);
            return true;
        }
        if trail.is_empty() && next_is_non_dir_title {
            ctx.push_word("saint", src_idx, JoinMode::Space);
            return true;
        }
    }
    if matches!(core_with_dot, "Apt" | "Apt." | "Ste" | "Ste.")
        && next_is_unit_designator(next_chunk, true)
    {
        let word = if core_with_dot.starts_with('A') {
            "apartment"
        } else {
            "suite"
        };
        ctx.push_word(word, src_idx, JoinMode::Space);
        emit_trailing_punct(ctx, trail, src_idx);
        return true;
    }

    // Street quadrant prefix before street ordinal/number (`NE 42nd Ave`, `SW 5th St`) —
    // NOT `Omaha, NE` or `Omaha, NE 68102`.
    let prev_ended_with_comma = src_idx > 0 && chunks[src_idx - 1].text.ends_with(',');
    if trail.is_empty()
        && !prev_ended_with_comma
        && matches!(core_with_dot, "NE" | "NW" | "SE" | "SW")
        && next_starts_with_street_number(next_chunk)
    {
        let dir = match core_with_dot {
            "NE" => "northeast",
            "NW" => "northwest",
            "SE" => "southeast",
            _ => "southwest",
        };
        ctx.push_word(dir, src_idx, JoinMode::Space);
        return true;
    }

    // Highway directional suffix (`I-95 N`, `I-95 N.`, `US-101 S`, `Hwy 101 E`)
    let (dir_base, dir_had_dot) = strip_single_trailing_dot(core_with_dot);
    if matches!(dir_base, "N" | "S" | "E" | "W") && is_highway_prev(chunks, prev_lower, src_idx) {
        let dir = match dir_base {
            "N" => "north",
            "S" => "south",
            "E" => "east",
            _ => "west",
        };
        ctx.push_word(dir, src_idx, JoinMode::Space);
        if dir_had_dot {
            ctx.push_prosody('.', src_idx);
        }
        emit_trailing_punct(ctx, trail, src_idx);
        return true;
    }

    // `Co.s` and `Co.'s` (pinned `Maltby and Co.s wharf` / `Co.'s`)
    if matches!(lower.as_str(), "co.s" | "co.'s") {
        ctx.push_word("company's", src_idx, JoinMode::Space);
        emit_trailing_punct(ctx, trail, src_idx);
        return true;
    }

    // `No.` -> `number` before digit/uppercase designator (`Route No. 77`), else `no` + `.` (`Answer: No. I would wait.`)
    if lower == "no." {
        let next_is_designator = next_chunk.is_some_and(|nxt| {
            let (_, nc, _) = strip_wrappers(nxt);
            let nc = nc.trim_end_matches('.');
            !nc.is_empty()
                && nc != "I"
                && nc != "A"
                && (nc.bytes().all(|b| b.is_ascii_digit())
                    || (nc.len() == 1 && nc.as_bytes()[0].is_ascii_uppercase()))
        });
        if next_is_designator && trail.is_empty() {
            ctx.push_word("number", src_idx, JoinMode::Space);
            return true;
        }
        ctx.push_word("no", src_idx, JoinMode::Space);
        ctx.push_prosody('.', src_idx);
        emit_trailing_punct(ctx, trail, src_idx);
        return true;
    }

    // `a.m.` / `p.m.` standalone (e.g. `one:twenty-two p.m.`)
    if matches!(lower.as_str(), "a.m." | "p.m.") {
        ctx.push_spell(
            if lower.starts_with('a') { "AM" } else { "PM" },
            src_idx,
            false,
        );
        if next_chunk.is_none() || !trail.is_empty() {
            if trail.is_empty() {
                ctx.push_prosody('.', src_idx);
            } else {
                emit_trailing_punct(ctx, trail, src_idx);
            }
        }
        return true;
    }

    // Dotted initialisms (`I.Q.`, `U.S.`, `e.g.`, `i.e.`)
    if let Some(exp) = abbreviation_expansion(lower.trim_end_matches('.'))
        && matches!(lower.as_str(), "e.g." | "i.e.")
    {
        ctx.push_words_phrase(exp, src_idx, TAG_NOUN);
        emit_trailing_punct(ctx, trail, src_idx);
        return true;
    }
    if is_dotted_initialism(core_with_dot) {
        let letters: String = core_with_dot
            .chars()
            .filter(char::is_ascii_alphabetic)
            .collect();
        ctx.push_spell(letters, src_idx, false);
        emit_trailing_punct(ctx, trail, src_idx);
        return true;
    }

    // `Dr.` -> Doctor before Title word, Drive after Title word or number
    if lower == "dr." {
        let next_is_title = next_chunk.is_some_and(starts_with_upper_alpha);
        let word = if next_is_title || prev_lower.is_none() {
            "doctor"
        } else {
            "drive"
        };
        ctx.push_word(word, src_idx, JoinMode::Space);
        emit_trailing_punct(ctx, trail, src_idx);
        return true;
    }
    if lower == "st." {
        let word = if !prev_is_street_prefix && next_is_non_dir_title && trail.is_empty() {
            "saint"
        } else {
            "street"
        };
        ctx.push_word(word, src_idx, JoinMode::Space);
        emit_trailing_punct(ctx, trail, src_idx);
        return true;
    }

    // Known dotted abbreviations (`Mrs.`, `Mr.`, `Maj.`, `Gen.`, `Co.`, `Messrs.`, `etc.`, `vs.`)
    if let Some(stem) = core_with_dot.strip_suffix('.') {
        let stem_l = stem.to_ascii_lowercase();
        let prev_is_all_caps = src_idx > 0 && {
            let (_, pc, _) = strip_wrappers(&chunks[src_idx - 1].text);
            let pc = pc.trim_end_matches('.');
            pc.len() >= 2 && pc.bytes().all(|b| b.is_ascii_uppercase())
        };
        let is_all_caps_state_collision = (prev_ended_with_comma || !prev_is_all_caps)
            && stem.len() == 2
            && stem.bytes().all(|b| b.is_ascii_uppercase())
            && matches!(
                stem_l.as_str(),
                "ct" | "co" | "ms" | "mt" | "pl" | "ln" | "rd" | "sq"
            );
        if !is_all_caps_state_collision
            && let Some(ipa) = owned_ipa(&stem_l)
            && is_silent_period_abbreviation(&stem_l)
        {
            ctx.push_owned(ipa, stem, src_idx);
            emit_trailing_punct(ctx, trail, src_idx);
            return true;
        }
        if !is_all_caps_state_collision
            && let Some(exp) = abbreviation_expansion(&stem_l)
        {
            ctx.push_words_phrase(exp, src_idx, TAG_NOUN);
            emit_trailing_punct(ctx, trail, src_idx);
            return true;
        }
        // Single-letter name initial (`C. Garter`, `O. H. Lee`, `Edwin A. Walker`, `S T. W.`) — NOT `I.` or `Chapter I.`
        let prev_is_initial = prev_lower.is_some_and(|p| {
            let ps = p.trim_end_matches('.');
            ps.len() == 1 && ps.as_bytes()[0].is_ascii_alphabetic()
        });
        if stem.len() == 1
            && stem.as_bytes()[0].is_ascii_uppercase()
            && stem != "I"
            && (next_chunk.is_some_and(starts_with_upper_alpha) || prev_is_initial)
        {
            ctx.push_spell(stem, src_idx, false);
            emit_trailing_punct(ctx, trail, src_idx);
            return true;
        }
    }

    false
}

fn starts_with_upper_alpha(chunk: &str) -> bool {
    let (_, core, _) = strip_wrappers(chunk);
    core.bytes().next().is_some_and(|b| b.is_ascii_uppercase())
}

fn is_dotted_initialism(s: &str) -> bool {
    if !s.contains('.') || s.len() < 3 {
        return false;
    }
    let trimmed = s.trim_end_matches('.');
    let parts: Vec<&str> = trimmed.split('.').collect();
    parts.len() >= 2
        && parts
            .iter()
            .all(|p| p.len() == 1 && p.as_bytes()[0].is_ascii_alphabetic())
}

/// Keep filename fields in label mode so dates and leading zeros stay digitwise.
/// A standalone or edge underscore still has a spoken name, as do email and handle symbols.
fn verbalize_underscored_label(
    ctx: &mut EmitCtx<'_>,
    label: &str,
    src_idx: usize,
    spans: Option<&[(usize, usize)]>,
) -> bool {
    if !label.contains('_')
        || !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return false;
    }
    let bytes = label.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'_' {
            i += 1;
            continue;
        }
        let end = i;
        while i < bytes.len() && bytes[i] == b'_' {
            i += 1;
        }
        if end > 0
            && bytes[end - 1].is_ascii_alphanumeric()
            && bytes.get(i).is_some_and(u8::is_ascii_alphanumeric)
        {
            let before = ctx.items.len();
            verbalize_filename_field(ctx, &label[start..end], src_idx);
            stamp_sub_span(ctx, before, spans, start, end);
            start = i;
        }
    }
    if start == 0 {
        return false;
    }
    let before = ctx.items.len();
    verbalize_filename_field(ctx, &label[start..], src_idx);
    stamp_sub_span(ctx, before, spans, start, label.len());
    true
}

fn verbalize_filename_field(ctx: &mut EmitCtx<'_>, field: &str, src_idx: usize) {
    if field.contains(['-', '_']) && field.bytes().any(|b| b.is_ascii_digit()) {
        verbalize_code_runs(ctx, field, src_idx);
    } else {
        verbalize_label(ctx, field, src_idx);
    }
}

fn try_verbalize_filename(ctx: &mut EmitCtx<'_>, core: &str, src_idx: usize) -> bool {
    let Some((stem, ext)) = core.rsplit_once('.') else {
        return false;
    };
    if stem.is_empty() || ext.is_empty() || !stem.chars().any(char::is_alphanumeric) {
        return false;
    }
    let ext_l = ext.to_ascii_lowercase();
    let spell = if let Some(s) = file_extension_spell_mode(&ext_l) {
        s
    } else if (2..=4).contains(&ext_l.len())
        && ext_l.bytes().all(|b| b.is_ascii_lowercase())
        && !has_english_vowel(&ext_l)
        && !is_vowelless_interjection(&ext_l)
        && !ctx.lexicon.contains_key(&ext_l)
        && stem.bytes().any(|b| b.is_ascii_alphanumeric())
        && stem
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        true
    } else {
        return false;
    };
    for (i, seg) in stem.split('.').enumerate() {
        if i > 0 {
            ctx.push_word("dot", src_idx, JoinMode::Space);
        }
        if !seg.is_empty() && !verbalize_underscored_label(ctx, seg, src_idx, None) {
            verbalize_label(ctx, seg, src_idx);
        }
    }
    ctx.push_word("dot", src_idx, JoinMode::Space);
    verbalize_file_extension(ctx, ext, spell, src_idx);
    true
}

fn verbalize_file_extension(ctx: &mut EmitCtx<'_>, ext: &str, spell: bool, src_idx: usize) {
    if has_mixed_alpha_digit(ext) {
        verbalize_code_runs(ctx, ext, src_idx);
    } else if spell {
        ctx.push_spell(ext.to_ascii_uppercase(), src_idx, false);
    } else {
        ctx.push_word(ext.to_ascii_lowercase(), src_idx, JoinMode::Space);
    }
}

fn emit_mixed_case_tech(ctx: &mut EmitCtx<'_>, word: &str, src_idx: usize) -> bool {
    let Some(parts) = mixed_case_tech_acronym(word) else {
        return false;
    };
    for part in parts {
        if let Some(ipa) = part.owned_ipa {
            ctx.push_owned(ipa, part.text, src_idx);
        } else if part.is_spell {
            ctx.push_spell(part.text, src_idx, part.plural);
        } else {
            ctx.push_word(part.text, src_idx, JoinMode::Space);
        }
    }
    true
}

#[allow(clippy::too_many_lines)]
fn try_verbalize_brand_or_code(
    ctx: &mut EmitCtx<'_>,
    core: &str,
    src_idx: usize,
    core_spans: Option<&[(usize, usize)]>,
    eq_ctx: EquationContext,
) -> bool {
    if emit_mixed_case_tech(ctx, core, src_idx) {
        return true;
    }
    let lower = core.to_ascii_lowercase();
    if let Some(ipa) = owned_ipa(&lower) {
        ctx.push_owned(ipa, core, src_idx);
        return true;
    }
    if let Some(parts) = brand_split(&lower) {
        for &(text, spell) in parts {
            if spell {
                ctx.push_spell(text, src_idx, false);
            } else {
                ctx.push_word(text, src_idx, JoinMode::Space);
            }
        }
        return true;
    }

    // Hyphenated numeric compound with dictionary noun (`128-bit`, `256-bit`, `100-year`)
    if core.contains('-') {
        let parts: Vec<&str> = core.split('-').collect();
        if parts.len() == 2
            && (1..=4).contains(&parts[0].len())
            && parts[0].bytes().all(|b| b.is_ascii_digit())
            && (parts[0].len() == 1 || !parts[0].starts_with('0'))
            && parts[1].len() >= 2
            && parts[1].bytes().all(|b| b.is_ascii_lowercase())
            && ctx.lexicon.contains_key(parts[1])
        {
            verbalize_cardinal_digits(ctx, parts[0], false, src_idx);
            verbalize_word_or_symbols(
                ctx,
                parts[1],
                false,
                src_idx,
                None,
                GreekHandling::KeepSymbols,
            );
            return true;
        }
        // Hyphenated code with acronym/digit (`USB-C`, `COVID-19`, `Wi-Fi`, `SM-G991B`)
        let has_code_part = parts.iter().any(|p| {
            !p.is_empty()
                && (has_mixed_alpha_digit(p)
                    || p.bytes().all(|b| b.is_ascii_digit())
                    || (p.len() <= 4
                        && p.bytes().all(|b| b.is_ascii_uppercase())
                        && is_spelled_acronym(p))
                    || (p.len() == 1 && p.as_bytes()[0].is_ascii_uppercase()))
        });
        if has_code_part {
            let has_greek = !core.is_ascii() && parts.iter().any(|p| has_greek_prose_word(p));
            let active_part_spans = if has_greek { core_spans } else { None };
            let mut char_pos = 0_usize;
            for (pi, &p) in parts.iter().enumerate() {
                let p_chars = p.chars().count();
                let cs = char_pos;
                let ce = char_pos + p_chars;
                char_pos = ce + 1;
                if p.is_empty() {
                    continue;
                }
                let start_item = ctx.items.len();
                let part_spans = active_part_spans.and_then(|s| s.get(cs..ce));
                if p.bytes().all(|b| b.is_ascii_digit()) {
                    if p.len() <= 2 {
                        verbalize_cardinal_digits(ctx, p, false, src_idx);
                    } else {
                        verbalize_digits_individually(ctx, p, src_idx);
                    }
                } else if has_mixed_alpha_digit(p) {
                    verbalize_code_runs(ctx, p, src_idx);
                } else if p.len() == 1 && p.as_bytes()[0].is_ascii_alphabetic() {
                    ctx.push_spell(p.to_ascii_uppercase(), src_idx, false);
                } else {
                    let part_suppress_singletons = has_greek
                        && (is_greek_single_letter_article(p) || is_greek_single_letter_elision(p))
                        && ((pi > 0 && has_greek_prose_word(parts[pi - 1]))
                            || (pi + 1 < parts.len() && has_greek_prose_word(parts[pi + 1])));
                    verbalize_word_or_symbols(
                        ctx,
                        p,
                        false,
                        src_idx,
                        part_spans,
                        GreekHandling::SkipProse {
                            suppress_leading_singleton: part_suppress_singletons,
                            suppress_trailing_singleton: part_suppress_singletons,
                            eq_ctx,
                        },
                    );
                }
                stamp_sub_span(ctx, start_item, active_part_spans, cs, ce);
            }
            return true;
        }
    }

    // Mixed alphanumeric code (`2FA`, `8a`, `4K`, `5G`, `H2O`, `MP3`, `ARM64`, `x86`)
    if has_mixed_alpha_digit(core) && core.bytes().all(|b| b.is_ascii_alphanumeric()) {
        verbalize_code_runs(ctx, core, src_idx);
        return true;
    }

    false
}

fn has_mixed_alpha_digit(s: &str) -> bool {
    let mut has_a = false;
    let mut has_d = false;
    for b in s.bytes() {
        if b.is_ascii_alphabetic() {
            has_a = true;
        } else if b.is_ascii_digit() {
            has_d = true;
        }
    }
    has_a && has_d
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum CodeRunKind {
    Digit,
    Alpha,
    Other,
}

fn code_run_kind(ch: char) -> CodeRunKind {
    if ch.is_ascii_digit() {
        CodeRunKind::Digit
    } else if ch.is_ascii_alphabetic() {
        CodeRunKind::Alpha
    } else {
        CodeRunKind::Other
    }
}

fn verbalize_code_runs(ctx: &mut EmitCtx<'_>, s: &str, src_idx: usize) {
    let mut chars = s.char_indices().peekable();
    while let Some(&(start, first_ch)) = chars.peek() {
        let kind = code_run_kind(first_ch);
        let mut end = start + first_ch.len_utf8();
        chars.next();
        while let Some(&(pos, ch)) = chars.peek() {
            if kind == CodeRunKind::Alpha
                && ch == '\''
                && s[pos + 1..]
                    .chars()
                    .next()
                    .is_some_and(|next_ch| next_ch.is_ascii_alphabetic())
            {
                end = pos + ch.len_utf8();
                chars.next();
                continue;
            }
            if code_run_kind(ch) != kind {
                break;
            }
            end = pos + ch.len_utf8();
            chars.next();
        }
        let run = &s[start..end];
        match kind {
            CodeRunKind::Digit => {
                if run.len() <= 2 && !run.starts_with('0') {
                    verbalize_cardinal_digits(ctx, run, false, src_idx);
                } else {
                    verbalize_digits_individually(ctx, run, src_idx);
                }
            }
            CodeRunKind::Other => {
                for ch in run.chars() {
                    if ch == '.' {
                        ctx.push_word("dot", src_idx, JoinMode::Space);
                    } else if let Some(name) = greek_letter_name(ch) {
                        ctx.push_word(name, src_idx, JoinMode::Space);
                    } else if let Some(name) = standalone_symbol_name(ch) {
                        ctx.push_words_phrase(name, src_idx, TAG_NOUN);
                    }
                }
            }
            CodeRunKind::Alpha => {
                let followed_by_digit = chars.peek().is_some_and(|&(_, ch)| ch.is_ascii_digit());
                // `<ACRONYM>v<DIGITS>` (`IKEv2`, `IPv6`, `TLSv1`, `ARMv8`)
                if followed_by_digit
                    && run.len() >= 3
                    && let Some(prefix) = run.strip_suffix('v')
                    && prefix.bytes().all(|b| b.is_ascii_uppercase())
                {
                    if is_word_acronym(prefix) {
                        ctx.push_word(prefix.to_ascii_lowercase(), src_idx, JoinMode::Space);
                    } else {
                        ctx.push_spell(prefix, src_idx, false);
                    }
                    ctx.push_spell("V", src_idx, false);
                    continue;
                }
                let lower = run.to_ascii_lowercase();
                let upper = run.to_ascii_uppercase();
                if let Some(parts) = brand_split(&lower) {
                    for &(text, spell) in parts {
                        if spell {
                            ctx.push_spell(text, src_idx, false);
                        } else {
                            ctx.push_word(text, src_idx, JoinMode::Space);
                        }
                    }
                } else if is_word_acronym(&upper)
                    || (run.len() >= 3
                        && !run.bytes().all(|b| b.is_ascii_uppercase())
                        && (owned_ipa(&lower).is_some()
                            || ctx.lexicon.contains_key(&lower)
                            || run.contains('\'')))
                {
                    ctx.push_word(lower, src_idx, JoinMode::Space);
                } else if run.len() >= 4
                    && !run.bytes().all(|b| b.is_ascii_uppercase())
                    && try_verbalize_alpha_code_compound(ctx, &lower, src_idx)
                {
                    // Handled by word-break DP or vowelless-acronym + dictionary word split (`3gppnetwork`).
                } else {
                    // `FA` in `2FA`, `a` in `8a`, `K` in `4K`, `G` in `5G`, `H`/`O` in `H2O`, `MP` in `MP3`
                    ctx.push_spell(upper, src_idx, false);
                }
            }
        }
    }
}

/// Splits a long lowercase alpha run inside a mixed code/domain label (e.g. `gppnetwork` in
/// `3gppnetwork.org`) into lexicon words or a 2-4 letter vowelless acronym prefix + lexicon word.
fn try_verbalize_alpha_code_compound(ctx: &mut EmitCtx<'_>, lower: &str, src_idx: usize) -> bool {
    if !lower.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    if lower.len() <= 24
        && let Some(pieces) = word_break_dp(lower, ctx.lexicon)
    {
        for piece in pieces {
            if matches!(piece, "os" | "io" | "ai" | "ui" | "ux" | "id" | "tv" | "hq") {
                ctx.push_spell(piece.to_ascii_uppercase(), src_idx, false);
            } else {
                ctx.push_word(piece, src_idx, JoinMode::Space);
            }
        }
        return true;
    }
    for prefix_len in (2..=4).rev() {
        if lower.len() >= prefix_len + 3 {
            let (prefix, rem) = lower.split_at(prefix_len);
            if !has_english_vowel(prefix)
                && !is_vowelless_interjection(prefix)
                && !ctx.lexicon.contains_key(prefix)
            {
                if ctx.lexicon.contains_key(rem) {
                    ctx.push_spell(prefix.to_ascii_uppercase(), src_idx, false);
                    ctx.push_word(rem, src_idx, JoinMode::Space);
                    return true;
                }
                if rem.len() <= 24
                    && let Some(pieces) = word_break_dp(rem, ctx.lexicon)
                {
                    ctx.push_spell(prefix.to_ascii_uppercase(), src_idx, false);
                    for piece in pieces {
                        ctx.push_word(piece, src_idx, JoinMode::Space);
                    }
                    return true;
                }
            }
        }
    }
    false
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct EquationContext {
    prev_chunk_math_op: bool,
    next_chunk_math_op: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GreekHandling {
    KeepSymbols,
    SkipProse {
        suppress_leading_singleton: bool,
        suppress_trailing_singleton: bool,
        eq_ctx: EquationContext,
    },
}

#[derive(Clone, Copy, Debug)]
struct GreekRun {
    end: usize,
    letter_count: usize,
    first: char,
    second: Option<char>,
    has_greek_accent: bool,
    all_delta: bool,
}

impl GreekRun {
    fn is_math_or_si_run(self, chars: &[(usize, char)]) -> bool {
        (self.letter_count >= 2
            && !self.has_greek_accent
            && self.all_delta
            && chars
                .get(self.end)
                .is_some_and(|&(_, c)| c.is_ascii_alphanumeric()))
            || (self.letter_count == 2
                && !self.has_greek_accent
                && ((self.first == 'Δ'
                    && self.second.is_some_and(|s| {
                        !matches!(s, 'ε' | 'Ε' | 'ρ' | 'Ρ') && greek_letter_name(s).is_some()
                    }))
                    || (self.first == 'μ' && self.second == Some('Ω'))))
    }

    fn is_prose(self, chars: &[(usize, char)], in_equation: bool) -> bool {
        if self.is_math_or_si_run(chars) {
            return false;
        }
        if in_equation && !self.has_greek_accent && self.letter_count <= 4 {
            return false;
        }
        self.has_greek_accent || self.letter_count >= 2
    }
}

fn scan_greek_run(chars: &[(usize, char)], start: usize) -> Option<GreekRun> {
    let &(_, first) = chars.get(start)?;
    if !is_greek_letter(first) {
        return None;
    }
    let mut letter_count = 1_usize;
    let mut second = None;
    let mut has_greek_accent = greek_letter_name(first).is_none();
    let mut all_delta = first == 'Δ';
    let mut last_greek = first;
    let mut j = start + 1;
    while let Some(&(_, c)) = chars.get(j) {
        if is_greek_letter(c) {
            letter_count += 1;
            if letter_count == 2 {
                second = Some(c);
            }
            if greek_letter_name(c).is_none() {
                has_greek_accent = true;
            }
            if c != 'Δ' {
                all_delta = false;
            }
            last_greek = c;
            j += 1;
        } else if is_combining_mark(c) {
            if is_greek_prose_combining_mark(last_greek, c) {
                has_greek_accent = true;
            }
            j += 1;
        } else {
            break;
        }
    }
    Some(GreekRun {
        end: j,
        letter_count,
        first,
        second,
        has_greek_accent,
        all_delta,
    })
}

fn is_clause_boundary_char(c: char) -> bool {
    matches!(
        c,
        '.' | '!' | '?' | ';' | ':' | '—' | '–' | '\u{037E}' | '\u{0387}' | '\u{00B7}'
    )
}

fn ends_sentence_or_clause(text: &str) -> bool {
    text.trim_end_matches(['"', ')', ']', '}', '»'])
        .chars()
        .next_back()
        .is_some_and(is_clause_boundary_char)
}

fn is_math_operator_char(c: char) -> bool {
    matches!(
        c,
        '=' | '≈' | '≠' | '≤' | '≥' | '<' | '>' | '±' | '×' | '÷' | '∝'
    )
}

fn equation_context(chunks: &[SourceChunk], idx: usize) -> EquationContext {
    let prev_chunk_math_op = idx > 0
        && (chunks[idx - 1].text == "+"
            || chunks[idx - 1]
                .text
                .trim_end_matches(['"', ')', ']', '}'])
                .chars()
                .next_back()
                .is_some_and(is_math_operator_char));
    let next_chunk_math_op = chunks.get(idx + 1).is_some_and(|c| {
        c.text == "+"
            || c.text
                .trim_start_matches(['"', '(', '[', '{'])
                .chars()
                .next()
                .is_some_and(is_math_operator_char)
    });
    EquationContext {
        prev_chunk_math_op,
        next_chunk_math_op,
    }
}

fn clause_bounds(chars: &[(usize, char)], pos: usize) -> (usize, usize) {
    let mut c_start = pos;
    while c_start > 0 && !is_clause_boundary_char(chars[c_start - 1].1) {
        c_start -= 1;
    }
    let mut c_end = pos;
    while c_end < chars.len() && !is_clause_boundary_char(chars[c_end].1) {
        c_end += 1;
    }
    (c_start, c_end)
}

fn clause_in_equation(chars: &[(usize, char)], pos: usize, eq_ctx: EquationContext) -> bool {
    let (c_start, c_end) = clause_bounds(chars, pos);
    chars[c_start..c_end]
        .iter()
        .any(|&(_, c)| is_math_operator_char(c))
        || (c_start == 0 && eq_ctx.prev_chunk_math_op)
        || (c_end == chars.len() && eq_ctx.next_chunk_math_op)
}

fn is_greek_single_letter_article(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some('ο' | 'Ο' | 'η' | 'Η')) && chars.next().is_none()
}

fn is_greek_single_letter_elision(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if is_greek_letter(c))
        && chars.next() == Some('\'')
        && chars.next().is_none()
}

fn is_greek_prose_run_ending_at(
    chars: &[(usize, char)],
    end: usize,
    in_equation: bool,
) -> bool {
    let mut k = end;
    while k > 0 {
        let c = chars[k - 1].1;
        if is_greek_letter(c) || is_combining_mark(c) {
            k -= 1;
        } else {
            break;
        }
    }
    k < end && scan_greek_run(chars, k).is_some_and(|r| r.is_prose(chars, in_equation))
}

fn same_clause_following_has_greek_prose(
    chars: &[(usize, char)],
    mut j: usize,
    in_equation: bool,
) -> bool {
    while let Some(&(_, c)) = chars.get(j) {
        if is_clause_boundary_char(c) {
            return false;
        }
        if let Some(run) = scan_greek_run(chars, j) {
            if run.is_prose(chars, in_equation) {
                return true;
            }
            j = run.end;
            continue;
        }
        j += 1;
    }
    false
}

fn emit_post_word_punct(
    ctx: &mut EmitCtx<'_>,
    items_before: usize,
    had_dot: bool,
    trail: &str,
    src_idx: usize,
) {
    let emitted_spoken = ctx.items[items_before..]
        .iter()
        .any(|item| !matches!(item.mode, PronounceMode::Prosody(_)));
    if emitted_spoken {
        if had_dot {
            ctx.push_prosody('.', src_idx);
        }
        emit_trailing_punct(ctx, trail, src_idx);
        return;
    }
    if !ctx.has_spoken() {
        return;
    }
    let last_prosody = match ctx.items.last().map(|item| &item.mode) {
        Some(PronounceMode::Prosody(c)) => Some(*c),
        _ => None,
    };
    if ctx.chunk_skipped_greek {
        if last_prosody.is_none() || matches!(last_prosody, Some(',' | '—')) {
            if had_dot {
                ctx.push_prosody('.', src_idx);
            }
            emit_trailing_punct(ctx, trail, src_idx);
        }
    } else {
        if had_dot && last_prosody != Some('.') {
            ctx.push_prosody('.', src_idx);
        }
        emit_trailing_punct(ctx, trail, src_idx);
    }
}

fn has_greek_prose_word_with_eq(text: &str, eq_ctx: EquationContext) -> bool {
    if text.is_ascii() {
        return false;
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut i = 0;
    while i < chars.len() {
        if let Some(run) = scan_greek_run(&chars, i) {
            let in_eq = clause_in_equation(&chars, i, eq_ctx);
            if run.is_prose(&chars, in_eq) {
                return true;
            }
            i = run.end;
        } else {
            i += 1;
        }
    }
    false
}

fn has_greek_prose_word(text: &str) -> bool {
    has_greek_prose_word_with_eq(text, EquationContext::default())
}

fn has_greek_prose_word_at(chunks: &[SourceChunk], idx: usize) -> bool {
    let text = chunks[idx].text.as_str();
    if text.is_ascii() {
        return false;
    }
    has_greek_prose_word_with_eq(text, equation_context(chunks, idx))
}

fn verbalize_hyphenated(
    ctx: &mut EmitCtx<'_>,
    core: &str,
    shout: bool,
    src_idx: usize,
    core_spans: Option<&[(usize, usize)]>,
    eq_ctx: EquationContext,
) {
    if emit_mixed_case_tech(ctx, core, src_idx) {
        return;
    }
    let lower = core.to_ascii_lowercase();
    if let Some(ipa) = owned_ipa(&lower) {
        ctx.push_owned(ipa, core, src_idx);
        return;
    }
    // Check if the full hyphenated word is directly in `lexicon.bin`
    if ctx.lexicon.contains_key(&lower) {
        ctx.push_word(lower, src_idx, JoinMode::Space);
        return;
    }
    let split_spans = core_spans.filter(|s| has_span_discontinuity(s));
    let mut part_ranges: Vec<(&str, usize, usize)> = Vec::new();
    let mut char_pos = 0_usize;
    for raw_part in core.split('-') {
        let part_chars = raw_part.chars().count();
        if !raw_part.is_empty() {
            part_ranges.push((raw_part, char_pos, char_pos + part_chars));
        }
        char_pos += part_chars + 1;
    }
    let has_special_part = part_ranges.iter().any(|&(p, _, _)| {
        let pl = p.to_ascii_lowercase();
        mixed_case_tech_acronym(p).is_some()
            || brand_split(&pl).is_some()
            || owned_ipa(&pl).is_some()
            || has_camel_boundary(p)
            || (p.bytes().all(|b| b.is_ascii_lowercase()) && is_lowercase_spelled_acronym(p))
            || (p.len() >= 2
                && p.bytes().all(|b| b.is_ascii_uppercase())
                && (is_spelled_acronym(p) || (!shout && !ctx.lexicon.contains_key(&pl))))
    });
    if !has_special_part
        && part_ranges.len() == 2
        && part_ranges.iter().all(|&(p, _, _)| {
            p.bytes().any(|b| b.is_ascii_alphabetic())
                && p.bytes().all(|b| b.is_ascii_alphabetic() || b == b'\'')
        })
    {
        let gid = ctx.alloc_compound_id();
        for (idx_p, &(part, cs, ce)) in part_ranges.iter().enumerate() {
            let join = if idx_p == 0 {
                JoinMode::Space
            } else {
                JoinMode::Bound
            };
            let stress = case_stress_for(part, shout);
            let start_item = ctx.items.len();
            ctx.push_word_with_tag(
                part.to_ascii_lowercase(),
                src_idx,
                join,
                TAG_NOUN,
                stress,
                None,
                Some(gid),
            );
            stamp_sub_span(ctx, start_item, split_spans, cs, ce);
        }
        return;
    }
    let has_greek = !core.is_ascii()
        && part_ranges.iter().any(|&(p, _, _)| has_greek_prose_word(p));
    let active_part_spans = if split_spans.is_some() || has_greek {
        core_spans
    } else {
        None
    };
    let part_eq = if !core.is_ascii() && core.chars().any(is_math_operator_char) {
        EquationContext {
            prev_chunk_math_op: true,
            next_chunk_math_op: true,
        }
    } else {
        eq_ctx
    };
    for (pi, &(part, cs, ce)) in part_ranges.iter().enumerate() {
        let start_item = ctx.items.len();
        let part_spans = active_part_spans.and_then(|s| s.get(cs..ce));
        let part_suppress_singletons = has_greek
            && (is_greek_single_letter_article(part) || is_greek_single_letter_elision(part))
            && ((pi > 0 && has_greek_prose_word(part_ranges[pi - 1].0))
                || (pi + 1 < part_ranges.len() && has_greek_prose_word(part_ranges[pi + 1].0)));
        verbalize_word_or_symbols(
            ctx,
            part,
            shout,
            src_idx,
            part_spans,
            GreekHandling::SkipProse {
                suppress_leading_singleton: part_suppress_singletons,
                suppress_trailing_singleton: part_suppress_singletons,
                eq_ctx: part_eq,
            },
        );
        stamp_sub_span(ctx, start_item, active_part_spans, cs, ce);
    }
}

fn stamp_sub_span(
    ctx: &mut EmitCtx<'_>,
    start_item: usize,
    core_spans: Option<&[(usize, usize)]>,
    char_start: usize,
    char_end: usize,
) {
    let Some(spans) = core_spans.and_then(|s| s.get(char_start..char_end)) else {
        return;
    };
    if spans.is_empty() {
        return;
    }
    let span = contiguous_span(spans);
    if span.0 >= span.1 {
        return;
    }
    for item in &mut ctx.items[start_item..] {
        if !matches!(item.mode, PronounceMode::Prosody(_)) && item.sub_span.is_none() {
            item.sub_span = Some(span);
        }
    }
}

#[allow(clippy::too_many_lines)]
fn verbalize_word_or_symbols(
    ctx: &mut EmitCtx<'_>,
    core: &str,
    shout: bool,
    src_idx: usize,
    core_spans: Option<&[(usize, usize)]>,
    greek_handling: GreekHandling,
) {
    // Pure ASCII alphabetic (+ apostrophe) word
    if core.bytes().all(|b| b.is_ascii_alphabetic() || b == b'\'')
        && core.bytes().any(|b| b.is_ascii_alphabetic())
    {
        verbalize_alpha_word(ctx, core, shout, src_idx, core_spans);
        return;
    }

    // Mixed chunk with internal separators (`one:twenty-two`, `and/or`, `15%`, emoji, symbols)
    let lower = core.to_ascii_lowercase();
    if lower == "and/or" {
        let s0 = ctx.items.len();
        ctx.push_word("and", src_idx, JoinMode::Space);
        stamp_sub_span(ctx, s0, core_spans, 0, 3);
        let s1 = ctx.items.len();
        ctx.push_word("or", src_idx, JoinMode::Space);
        stamp_sub_span(ctx, s1, core_spans, 4, 6);
        return;
    }

    let mut i = 0;
    let chars: Vec<(usize, char)> = core.char_indices().collect();
    let mut last_emoji: Option<char> = None;
    let mut clause_has_greek_prose = false;
    let mut skipped_greek_since_spoken = false;
    let field = core.trim_matches('_');
    while i < chars.len() {
        let (byte_pos, ch) = chars[i];
        if ch.is_ascii_alphabetic() {
            last_emoji = None;
            skipped_greek_since_spoken = false;
            let start_ci = i;
            let start = byte_pos;
            while i < chars.len() && (chars[i].1.is_ascii_alphabetic() || chars[i].1 == '\'') {
                i += 1;
            }
            let end = chars.get(i).map_or(core.len(), |(p, _)| *p);
            let start_item = ctx.items.len();
            let word_spans = core_spans.and_then(|s| s.get(start_ci..i));
            verbalize_alpha_word(ctx, &core[start..end], shout, src_idx, word_spans);
            stamp_sub_span(ctx, start_item, core_spans, start_ci, i);
            continue;
        }
        if ch.is_ascii_digit() {
            last_emoji = None;
            skipped_greek_since_spoken = false;
            let start_ci = i;
            let start = byte_pos;
            while i < chars.len() && chars[i].1.is_ascii_digit() {
                i += 1;
            }
            let end = chars.get(i).map_or(core.len(), |(p, _)| *p);
            let start_item = ctx.items.len();
            let digits = &core[start..end];
            // A lone numeric field like `_01` has no interior separator. Keep
            // the underscore's own source range while reading the digits as a code.
            if field.len() < core.len() && digits == field {
                verbalize_code_runs(ctx, digits, src_idx);
            } else {
                verbalize_cardinal_digits(ctx, digits, false, src_idx);
            }
            stamp_sub_span(ctx, start_item, core_spans, start_ci, i);
            continue;
        }
        // Regional indicator flag pair (`🇺🇸` -> `flag U S`)
        if let Some(a) = regional_indicator_letter(ch)
            && let Some(&(_, next_ch)) = chars.get(i + 1)
            && let Some(b) = regional_indicator_letter(next_ch)
        {
            let start_ci = i;
            let start_item = ctx.items.len();
            ctx.push_word("flag", src_idx, JoinMode::Space);
            ctx.push_spell(format!("{a}{b}"), src_idx, false);
            i += 2;
            stamp_sub_span(ctx, start_item, core_spans, start_ci, i);
            last_emoji = None;
            skipped_greek_since_spoken = false;
            continue;
        }
        if let Some(run) = scan_greek_run(&chars, i) {
            let start_ci = i;
            i = run.end;
            let emit_all = match greek_handling {
                GreekHandling::KeepSymbols => true,
                GreekHandling::SkipProse {
                    suppress_leading_singleton,
                    suppress_trailing_singleton,
                    eq_ctx,
                } => {
                    let (c_start, c_end) = clause_bounds(&chars, start_ci);
                    let in_equation = clause_in_equation(&chars, start_ci, eq_ctx);
                    if run.is_prose(&chars, in_equation) {
                        false
                    } else if run.letter_count == 1 && !run.has_greek_accent && !in_equation {
                        let glued_to_ascii = (start_ci > 0
                            && chars[start_ci - 1].1.is_ascii_alphanumeric())
                            || chars.get(i).is_some_and(|&(_, c)| c.is_ascii_alphanumeric());
                        let is_article = !glued_to_ascii && matches!(ch, 'ο' | 'Ο' | 'η' | 'Η');
                        let has_right_apostrophe = chars.get(i).is_some_and(|&(_, c)| c == '\'');
                        let right_apostrophe_prose = has_right_apostrophe
                            && scan_greek_run(&chars, i + 1)
                                .is_some_and(|next_run| next_run.is_prose(&chars, in_equation));
                        let left_apostrophe_prose = start_ci >= 2
                            && chars[start_ci - 1].1 == '\''
                            && is_greek_prose_run_ending_at(&chars, start_ci - 1, in_equation);
                        let suppress_from_neighbors = (c_start == 0 && suppress_leading_singleton)
                            || (c_end == chars.len() && suppress_trailing_singleton);
                        let suppressed = right_apostrophe_prose
                            || left_apostrophe_prose
                            || (has_right_apostrophe
                                && c_end == chars.len()
                                && suppress_trailing_singleton)
                            || (is_article
                                && (suppress_from_neighbors
                                    || clause_has_greek_prose
                                    || same_clause_following_has_greek_prose(
                                        &chars,
                                        i,
                                        in_equation,
                                    )));
                        !suppressed
                    } else {
                        true
                    }
                }
            };
            if emit_all {
                for (rel, &(_, c)) in chars[start_ci..i].iter().enumerate() {
                    if let Some(name) = greek_letter_name(c) {
                        let start_item = ctx.items.len();
                        ctx.push_word(name, src_idx, JoinMode::Space);
                        let (span_start, span_end) = if run.letter_count == 1 {
                            (start_ci, i)
                        } else {
                            (start_ci + rel, start_ci + rel + 1)
                        };
                        stamp_sub_span(ctx, start_item, core_spans, span_start, span_end);
                        last_emoji = None;
                        skipped_greek_since_spoken = false;
                    }
                }
            } else {
                ctx.chunk_skipped_greek = true;
                skipped_greek_since_spoken = true;
                if run.has_greek_accent || run.letter_count >= 2 {
                    clause_has_greek_prose = true;
                }
            }
            continue;
        }
        if let Some(name) = greek_letter_name(ch) {
            let start_ci = i;
            let start_item = ctx.items.len();
            ctx.push_word(name, src_idx, JoinMode::Space);
            i += 1;
            stamp_sub_span(ctx, start_item, core_spans, start_ci, i);
            last_emoji = None;
            skipped_greek_since_spoken = false;
            continue;
        }
        if let Some(name) = emoji_name(ch) {
            let start_ci = i;
            let start_item = ctx.items.len();
            if last_emoji != Some(ch) {
                ctx.push_words_phrase(name, src_idx, TAG_NOUN);
                last_emoji = Some(ch);
            }
            // Skip ZWJ-attached secondary emoji components in one cluster
            i += 1;
            while i < chars.len() && chars[i].1 == '\u{200D}' {
                i += 1;
                if i < chars.len() {
                    i += 1;
                }
            }
            stamp_sub_span(ctx, start_item, core_spans, start_ci, i);
            skipped_greek_since_spoken = false;
            continue;
        }
        if ch == '⁻' && i + 1 < chars.len() && superscript_digit(chars[i + 1].1).is_some() {
            let start_ci = i;
            let start_item = ctx.items.len();
            i += 1;
            let mut exp_str = String::new();
            while i < chars.len()
                && let Some(next_d) = superscript_digit(chars[i].1)
            {
                exp_str.push(char::from(b'0' + next_d));
                i += 1;
            }
            ctx.push_word("to", src_idx, JoinMode::Space);
            ctx.push_word("the", src_idx, JoinMode::Space);
            ctx.push_word("minus", src_idx, JoinMode::Space);
            verbalize_cardinal_digits(ctx, &exp_str, false, src_idx);
            stamp_sub_span(ctx, start_item, core_spans, start_ci, i);
            last_emoji = None;
            skipped_greek_since_spoken = false;
            continue;
        }
        if let Some(exp_d) = superscript_digit(ch) {
            let start_ci = i;
            let start_item = ctx.items.len();
            let mut exp_str = String::new();
            exp_str.push(char::from(b'0' + exp_d));
            i += 1;
            while i < chars.len()
                && let Some(next_d) = superscript_digit(chars[i].1)
            {
                exp_str.push(char::from(b'0' + next_d));
                i += 1;
            }
            if exp_str == "2" {
                ctx.push_word("squared", src_idx, JoinMode::Space);
            } else if exp_str == "3" {
                ctx.push_word("cubed", src_idx, JoinMode::Space);
            } else {
                ctx.push_word("to", src_idx, JoinMode::Space);
                ctx.push_word("the", src_idx, JoinMode::Space);
                if let Some(ord) = number_to_words(&exp_str, NumberStyle::Ordinal) {
                    ctx.push_words_phrase(&ord, src_idx, TAG_NUM);
                } else {
                    verbalize_digits_individually(ctx, &exp_str, src_idx);
                }
            }
            stamp_sub_span(ctx, start_item, core_spans, start_ci, i);
            last_emoji = None;
            skipped_greek_since_spoken = false;
            continue;
        }
        if let Some(sym) = standalone_symbol_name(ch) {
            if ch == '/'
                && skipped_greek_since_spoken
                && let GreekHandling::SkipProse { eq_ctx, .. } = greek_handling
                && scan_greek_run(&chars, i + 1).is_some_and(|next_run| {
                    next_run.is_prose(&chars, clause_in_equation(&chars, i + 1, eq_ctx))
                })
            {
                i += 1;
                continue;
            }
            let start_ci = i;
            let start_item = ctx.items.len();
            ctx.push_words_phrase(sym, src_idx, TAG_NOUN);
            i += 1;
            stamp_sub_span(ctx, start_item, core_spans, start_ci, i);
            last_emoji = None;
            skipped_greek_since_spoken = false;
            continue;
        }
        if is_emoji_base(ch) {
            // Unknown emoji cluster: skip cleanly rather than emitting "unknown".
            i += 1;
            while i < chars.len() && chars[i].1 == '\u{200D}' {
                i += 1;
                if i < chars.len() {
                    i += 1;
                }
            }
            continue;
        }
        if matches!(ch, ':' | ';' | ',' | '.' | '!' | '?') {
            if is_clause_boundary_char(ch) {
                clause_has_greek_prose = false;
            }
            if !skipped_greek_since_spoken {
                ctx.push_prosody(ch, src_idx);
            }
            i += 1;
            last_emoji = None;
            continue;
        }
        if ch == '—' || ch == '–' {
            clause_has_greek_prose = false;
            if !skipped_greek_since_spoken {
                ctx.push_prosody('—', src_idx);
            }
            i += 1;
            last_emoji = None;
            continue;
        }
        if is_clause_boundary_char(ch) {
            clause_has_greek_prose = false;
        }
        i += 1;
    }
}

fn verbalize_alpha_word(
    ctx: &mut EmitCtx<'_>,
    word: &str,
    shout: bool,
    src_idx: usize,
    word_spans: Option<&[(usize, usize)]>,
) {
    if emit_mixed_case_tech(ctx, word, src_idx) {
        return;
    }
    let lower = word.to_ascii_lowercase();
    if let Some(ipa) = owned_ipa(&lower) {
        ctx.push_owned(ipa, word, src_idx);
        return;
    }
    if let Some(parts) = brand_split(&lower) {
        for &(text, spell) in parts {
            if spell {
                ctx.push_spell(text, src_idx, false);
            } else {
                ctx.push_word(text, src_idx, JoinMode::Space);
            }
        }
        return;
    }

    // Unambiguous lowercase CLI/tech acronyms (`adb`, `ssh`, `tls`, `tts`, ...)
    if word.bytes().all(|b| b.is_ascii_lowercase()) && is_lowercase_spelled_acronym(word) {
        ctx.push_spell(word.to_ascii_uppercase(), src_idx, false);
        return;
    }

    // Plural/possessive acronyms (`APIs`, `URLs`, `PDFs`, `PC's`)
    if let Some(base) = word.strip_suffix("'s").or_else(|| word.strip_suffix('s'))
        && base.len() >= 2
        && base.bytes().all(|b| b.is_ascii_uppercase())
        && (is_spelled_acronym(base) || !has_english_vowel(&base.to_ascii_lowercase()))
    {
        ctx.push_spell(base, src_idx, true);
        return;
    }

    // CamelCase (`XMLHttpRequest`, `GrapheneOS`, `SpeechServices`, or adjacent Markdown links `[Help](u)[Center](v)`)
    if has_camel_boundary(word)
        && !ctx.lexicon.contains_key(word)
        && !ctx.lexicon.contains_key(&lower)
    {
        let split_spans = word_spans.filter(|s| has_span_discontinuity(s));
        let mut ci = 0_usize;
        for part in split_camel_case(word) {
            let part_chars = part.chars().count();
            let part_spans = split_spans.and_then(|s| s.get(ci..ci + part_chars));
            let start_item = ctx.items.len();
            verbalize_alpha_word(ctx, part, false, src_idx, part_spans);
            stamp_sub_span(ctx, start_item, split_spans, ci, ci + part_chars);
            ci += part_chars;
        }
        return;
    }

    // ALL-CAPS policy (`len >= 2`)
    if word.len() >= 2 && word.bytes().all(|b| b.is_ascii_uppercase()) {
        if is_spelled_acronym(word) {
            ctx.push_spell(word, src_idx, false);
            return;
        }
        if is_word_acronym(word) {
            ctx.push_word(lower, src_idx, JoinMode::Space);
            return;
        }
        // Consonant-only short initialism (`PRS`, `FPCC`, `MVD`, `BBL`) not in lowercase lexicon
        if word.len() <= 5 && !has_english_vowel(&lower) && !ctx.lexicon.contains_key(&lower) {
            ctx.push_spell(word, src_idx, false);
            return;
        }
        // Shout mode OR normal English word of length >= 4 OR known short English word (`LOW`, `NEW`, `NOW`, ...)
        let in_lex = ctx.lexicon.contains_key(&lower);
        if in_lex && (shout || word.len() >= 4 || is_short_english_word(word)) {
            ctx.push_word_with_tag(lower, src_idx, JoinMode::Space, TAG_NOUN, None, None, None);
            return;
        }
        // Ambiguous short uppercase (`US`, `AM`, `IT` outside shout) -> spell if not word.
        if word.len() <= 4 && !in_lex {
            ctx.push_spell(word, src_idx, false);
            return;
        }
        if word.len() <= 3 && !shout {
            ctx.push_spell(word, src_idx, false);
            return;
        }
        ctx.push_word(lower, src_idx, JoinMode::Space);
        return;
    }

    // 2-4 letter all-consonant unknown tokens or CamelCase pieces (`ctsProfileMatch`, `GmsCompat`)
    if (2..=4).contains(&lower.len())
        && lower.bytes().all(|b| b.is_ascii_lowercase())
        && !has_english_vowel(&lower)
        && !is_vowelless_interjection(&lower)
        && !ctx.lexicon.contains_key(&lower)
    {
        ctx.push_spell(lower.to_ascii_uppercase(), src_idx, false);
        return;
    }

    let stress = case_stress_for(word, shout);
    ctx.push_word_with_tag(
        word.to_owned(),
        src_idx,
        JoinMode::Space,
        TAG_NOUN,
        stress,
        None,
        None,
    );
}

fn case_stress_for(word: &str, shout: bool) -> Option<f64> {
    if shout || word.bytes().all(|b| !b.is_ascii_uppercase()) {
        None
    } else if word.len() >= 2 && word.bytes().all(|b| !b.is_ascii_lowercase()) {
        Some(2.0)
    } else {
        Some(0.5)
    }
}

fn has_english_vowel(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    bytes
        .iter()
        .enumerate()
        .any(|(i, &b)| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u') || (b == b'y' && i > 0))
}

fn has_camel_boundary(word: &str) -> bool {
    let b = word.as_bytes();
    for i in 1..b.len() {
        if b[i - 1].is_ascii_lowercase() && b[i].is_ascii_uppercase() {
            return true;
        }
        if i + 1 < b.len()
            && b[i - 1].is_ascii_uppercase()
            && b[i].is_ascii_uppercase()
            && b[i + 1].is_ascii_lowercase()
        {
            return true;
        }
    }
    false
}

fn split_camel_case(word: &str) -> Vec<&str> {
    let b = word.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0;
    for i in 1..b.len() {
        let lower_to_upper = b[i - 1].is_ascii_lowercase() && b[i].is_ascii_uppercase();
        let acronym_end = i + 1 < b.len()
            && b[i - 1].is_ascii_uppercase()
            && b[i].is_ascii_uppercase()
            && b[i + 1].is_ascii_lowercase();
        if lower_to_upper || acronym_end {
            parts.push(&word[start..i]);
            start = i;
        }
    }
    if start < word.len() {
        parts.push(&word[start..]);
    }
    parts
}

fn verbalize_opaque_chunk(ctx: &mut EmitCtx<'_>, s: &str, src_idx: usize) {
    let preview = &s[..s.floor_char_boundary(32.min(s.len()))];
    for ch in preview.chars() {
        if ch.is_ascii_digit() {
            verbalize_digits_individually(ctx, &ch.to_string(), src_idx);
        } else if ch.is_ascii_alphabetic() {
            ctx.push_spell(ch.to_ascii_uppercase().to_string(), src_idx, false);
        }
    }
}
