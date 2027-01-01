//! Abbreviation- and URL-aware sentence splitting with bounded streaming phrase limits
//! and semantic boundary classification for multi-sentence prosody continuity.

use std::borrow::Cow;

use crate::english::chars::is_java_whitespace;
use crate::english::tables::is_silent_period_abbreviation;

/// Maximum UTF-16 code units for legacy `mini_phrases` and the first spoken streaming phrase
/// (preserves minimal time-to-first-audio latency).
pub const MAX_FIRST_PHRASE_UTF16: usize = 150;
/// Maximum UTF-16 code units for continuation phrases once audio has started, avoiding most
/// artificial mid-sentence cuts while staying safely below the 512-phone planner limit.
pub const MAX_CONTINUATION_PHRASE_UTF16: usize = 360;

/// Semantic boundary immediately following a split phrase chunk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PhraseBoundary {
    /// Mid-sentence forced split (whitespace/UTF-16 limit or 512-phone subchunk boundary).
    Forced,
    /// Clause break (`,`, `;`, `:` chosen by the length splitter).
    Clause,
    /// Single newline break (`\n`) without terminal sentence punctuation.
    Newline,
    /// Terminal sentence stop (`.`, `!`, `?`, optionally followed by quotes/brackets or one newline).
    Sentence,
    /// Blank-line paragraph break (`\n\n` with optional horizontal whitespace).
    Paragraph,
    /// Final chunk of the request (no subsequent phrase).
    End,
}

impl PhraseBoundary {
    /// Returns the stronger of two interior boundaries when coalescing skipped empty phrases.
    ///
    /// Ordering: `Paragraph > Sentence > Newline > Clause > Forced`.
    #[must_use]
    pub const fn stronger(self, other: Self) -> Self {
        if self.rank() >= other.rank() {
            self
        } else {
            other
        }
    }

    const fn rank(self) -> u8 {
        match self {
            Self::End => 0,
            Self::Forced => 1,
            Self::Clause => 2,
            Self::Newline => 3,
            Self::Sentence => 4,
            Self::Paragraph => 5,
        }
    }
}

/// Borrowed phrase slice paired with the semantic boundary that follows it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhraseSpan<'a> {
    /// Trimmed text slice for this phrase.
    pub text: &'a str,
    /// Boundary separating this phrase from the next phrase (`PhraseBoundary::End` on the last).
    pub boundary_after: PhraseBoundary,
}

/// Returns sentences bounded by the 150 UTF-16-unit Android streaming policy without splitting
/// mid-URL, mid-decimal/version, or immediately after known abbreviations (`Mrs.`, `Dr.`, `No.`).
#[must_use]
pub fn mini_phrases(text: &str) -> Vec<&str> {
    split_phrase_spans_with_limits(text, MAX_FIRST_PHRASE_UTF16, MAX_FIRST_PHRASE_UTF16)
        .into_iter()
        .map(|span| span.text)
        .collect()
}

/// Returns boundary-tagged sentence/line spans before applying UTF-16 chunk length caps.
#[must_use]
pub fn sentence_spans(text: &str) -> Vec<PhraseSpan<'_>> {
    split_sentences_with_boundaries(text)
}

/// Takes the next non-empty phrase piece from `sentence` within `max_utf16.max(1)` UTF-16 code
/// units, returning `(piece_span, remaining_slice)` or `None` when no non-whitespace text remains.
///
/// Runs in `O(max_utf16)` time per emitted piece (`O(n)` total across a sentence). Internal splits
/// are tagged `Clause` (`,`, `;`, `:`) or `Forced`; the final piece inherits `outgoing_boundary`.
/// A `max_utf16` of `0` is clamped to `1`, and when the effective cap is `1` and the next scalar
/// requires a UTF-16 surrogate pair (`2` code units), that single scalar is emitted whole to
/// preserve UTF-8 validity and forward progress.
#[must_use]
pub fn take_next_phrase_piece(
    mut sentence: &str,
    max_utf16: usize,
    outgoing_boundary: PhraseBoundary,
) -> Option<(PhraseSpan<'_>, &str)> {
    let limit_cap = max_utf16.max(1);
    loop {
        let trimmed = sentence.trim_start_matches(is_space);
        if trimmed.is_empty() {
            return None;
        }
        sentence = trimmed;

        let mut units = 0_usize;
        let mut limit = 0_usize;
        let mut exceeded = false;
        let mut punctuation: Option<usize> = None;
        let mut whitespace: Option<usize> = None;
        let mut link_protected_until = 0_usize;
        for (byte, character) in sentence.char_indices() {
            let char_utf16 = character.len_utf16();
            let next_units = units + char_utf16;
            if next_units > limit_cap {
                exceeded = true;
                break;
            }
            let next_byte = byte + character.len_utf8();
            limit = next_byte;
            if byte >= link_protected_until
                && character == '['
                && let Some(link_end) = find_markdown_link_end(sentence, byte)
            {
                link_protected_until = link_end;
            }
            let in_link = byte < link_protected_until;
            // Only treat `,`, `;`, `:` as clause breaks when outside markdown links and
            // followed by whitespace (or end), which avoids cutting inside URLs (`https://...`),
            // times (`9:42`), IPv6 (`::1`), or comma-grouped numbers (`1,249.50`).
            if !in_link
                && units >= 40
                && matches!(character, ',' | ';' | ':')
                && sentence[next_byte..].chars().next().is_none_or(is_space)
            {
                punctuation = Some(next_byte);
            }
            if !in_link && units > 0 && is_space(character) {
                whitespace = Some(byte);
            }
            units = next_units;
        }
        if !exceeded {
            let piece = sentence.trim_matches(is_space);
            if piece.is_empty() {
                return None;
            }
            return Some((
                PhraseSpan {
                    text: piece,
                    boundary_after: outgoing_boundary,
                },
                "",
            ));
        }

        let (split, split_boundary) = if let Some(b) = punctuation {
            (b, PhraseBoundary::Clause)
        } else if let Some(b) = whitespace {
            (b, PhraseBoundary::Forced)
        } else if limit > 0 {
            (limit, PhraseBoundary::Forced)
        } else {
            let ch = sentence.chars().next()?;
            (ch.len_utf8(), PhraseBoundary::Forced)
        };
        let piece = sentence[..split].trim_matches(is_space);
        let rest = sentence[split..].trim_start_matches(is_space);
        let rest_has_content = !rest.is_empty();
        if !piece.is_empty() {
            let boundary = if rest_has_content {
                split_boundary
            } else {
                outgoing_boundary
            };
            return Some((
                PhraseSpan {
                    text: piece,
                    boundary_after: boundary,
                },
                rest,
            ));
        }
        sentence = rest;
    }
}

/// Splits one phrase slice so every emitted piece fits within `max_utf16.max(1)` UTF-16 code
/// units (`0` is clamped to `1`, and a single 2-unit surrogate-pair scalar is emitted whole when
/// the effective cap is `1`), tagging internal splits as `Clause` (`,`, `;`, `:`) or `Forced` and
/// preserving `outgoing_boundary` on the final piece.
#[must_use]
pub fn split_phrase_to_limit(
    sentence: &str,
    max_utf16: usize,
    outgoing_boundary: PhraseBoundary,
) -> Vec<PhraseSpan<'_>> {
    let mut out = Vec::new();
    let limit = max_utf16.max(1);
    push_split_sentence_with_limits(sentence, outgoing_boundary, limit, limit, &mut out);
    out
}

/// Returns boundary-tagged streaming phrases using a 150 UTF-16-unit cap on the first phrase
/// (for minimal time-to-first-audio) and a 360 UTF-16-unit cap on continuation phrases
/// (eliminating most artificial mid-sentence cuts while staying within the 512-phone limit).
#[must_use]
pub fn streaming_phrase_spans(text: &str) -> Vec<PhraseSpan<'_>> {
    split_phrase_spans_with_limits(text, MAX_FIRST_PHRASE_UTF16, MAX_CONTINUATION_PHRASE_UTF16)
}

fn split_phrase_spans_with_limits(
    text: &str,
    first_limit_utf16: usize,
    continuation_limit_utf16: usize,
) -> Vec<PhraseSpan<'_>> {
    let mut spans = Vec::new();
    for sent_span in split_sentences_with_boundaries(text) {
        push_split_sentence_with_limits(
            sent_span.text,
            sent_span.boundary_after,
            first_limit_utf16,
            continuation_limit_utf16,
            &mut spans,
        );
    }
    if let Some(last) = spans.last_mut() {
        last.boundary_after = PhraseBoundary::End;
    }
    spans
}

fn push_split_sentence_with_limits<'a>(
    mut sentence: &'a str,
    outgoing_boundary: PhraseBoundary,
    first_limit_utf16: usize,
    continuation_limit_utf16: usize,
    spans: &mut Vec<PhraseSpan<'a>>,
) {
    while !sentence.is_empty() {
        let max_utf16 = if spans.is_empty() {
            first_limit_utf16
        } else {
            continuation_limit_utf16
        };
        let Some((span, rest)) = take_next_phrase_piece(sentence, max_utf16, outgoing_boundary)
        else {
            break;
        };
        spans.push(span);
        sentence = rest;
    }
}

/// Scans contiguous whitespace starting at `pos` and returns `(next_non_space_byte, newline_count)`.
fn scan_whitespace_run(text: &str, mut pos: usize) -> (usize, usize) {
    let mut newlines = 0_usize;
    while pos < text.len() {
        let Some(ch) = text[pos..].chars().next() else {
            break;
        };
        if !is_space(ch) {
            break;
        }
        if ch == '\n' {
            newlines += 1;
        }
        pos += ch.len_utf8();
    }
    (pos, newlines)
}

/// Splits text on sentence-ending punctuation (`.`, `!`, `?`, newlines) while preserving
/// abbreviations (`Mrs.`, `Dr.`, `No.`, `Nov.`, `a.m.`, `p.m.`, single initials), decimals (`16.0.4`),
/// URLs (`https://...`), emails (`a@b.org`), and boundary classes (`Newline`, `Sentence`, `Paragraph`).
fn split_sentences_with_boundaries(text: &str) -> Vec<PhraseSpan<'_>> {
    let mut sentences: Vec<PhraseSpan<'_>> = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0;
    let mut i = 0;

    while i < bytes.len() {
        let Some(ch) = text[i..].chars().next() else {
            break;
        };
        let next_i = i + ch.len_utf8();

        if ch == '\n' {
            let (ws_end, newlines) = scan_whitespace_run(text, i);
            let boundary = if newlines >= 2 {
                PhraseBoundary::Paragraph
            } else {
                PhraseBoundary::Newline
            };
            let seg = text[start..i].trim_matches(is_space);
            if !seg.is_empty() {
                sentences.push(PhraseSpan {
                    text: seg,
                    boundary_after: boundary,
                });
            } else if let Some(prev) = sentences.last_mut() {
                prev.boundary_after = prev.boundary_after.stronger(boundary);
            }
            start = ws_end;
            i = ws_end;
            continue;
        }

        if ch == '[' {
            // Keep complete markdown links `[label](url)` together when within bounded span so
            // sentence punctuation inside the link label does not leak the URL into speech.
            if let Some(link_end) = find_markdown_link_end(text, i) {
                i = link_end;
                continue;
            }
        }

        if matches!(ch, '.' | '!' | '?') {
            // Advance past consecutive sentence terminators and closing quotes/brackets in one O(n) pass.
            let mut end = next_i;
            while end < bytes.len() {
                let Some(c2) = text[end..].chars().next() else {
                    break;
                };
                if matches!(
                    c2,
                    '.' | '!' | '?' | '"' | '\'' | ')' | ']' | '”' | '’' | '»'
                ) {
                    end += c2.len_utf8();
                } else {
                    break;
                }
            }

            // A sentence break requires following whitespace (or end of input).
            let followed_by_space = text[end..].chars().next().is_none_or(is_space);

            if followed_by_space && (ch != '.' || !is_non_breaking_dot(text, i, end)) {
                let (ws_end, newlines) = scan_whitespace_run(text, end);
                let boundary = if newlines >= 2 {
                    PhraseBoundary::Paragraph
                } else {
                    PhraseBoundary::Sentence
                };
                let seg = text[start..end].trim_matches(is_space);
                if !seg.is_empty() {
                    sentences.push(PhraseSpan {
                        text: seg,
                        boundary_after: boundary,
                    });
                }
                start = ws_end;
                i = ws_end;
                continue;
            }
            i = end;
            continue;
        }
        i = next_i;
    }

    if start < text.len() {
        let seg = text[start..].trim_matches(is_space);
        if !seg.is_empty() {
            sentences.push(PhraseSpan {
                text: seg,
                boundary_after: PhraseBoundary::End,
            });
        }
    }
    if let Some(last) = sentences.last_mut() {
        last.boundary_after = PhraseBoundary::End;
    }
    sentences
}

/// Reports whether a `.` at byte `dot_idx` belongs to an abbreviation, initial, or dotted token
/// that should NOT trigger a sentence break.
fn is_non_breaking_dot(text: &str, dot_idx: usize, run_end: usize) -> bool {
    let prefix = &text[..dot_idx];
    let token_start = prefix.rfind(is_space).map_or(0, |p| {
        p + prefix[p..].chars().next().map_or(1, char::len_utf8)
    });
    let word = prefix[token_start..].trim_start_matches(['(', '[', '"', '\'', '“']);
    if word.is_empty() {
        return false;
    }
    let lower = word.to_ascii_lowercase();
    if is_silent_period_abbreviation(&lower)
        || matches!(
            lower.as_str(),
            "no" | "e.g" | "i.e" | "etc" | "approx" | "inc" | "ltd"
        )
    {
        return true;
    }
    // Navigation/address designator abbreviations before a numeric or single-letter identifier
    // (`Hwy. 101 E`, `Apt. 4B`, `Apt. (4B)`, `Apt. “4B”`, `Ste. 200`, `Bldg. A`), NEVER lowercase
    // or ALL-CAPS prose `apt.`/`APT.` (`That was apt. 2 more people agreed.`).
    if word != "apt"
        && word != "APT"
        && matches!(lower.as_str(), "hwy" | "apt" | "ste" | "bldg")
    {
        let rest = text[run_end..]
            .trim_start_matches(is_space)
            .trim_start_matches(['(', '[', '{', '"', '“', '«']);
        let bytes = rest.as_bytes();
        let next_is_digit = bytes.first().is_some_and(u8::is_ascii_digit);
        let next_is_letter_designator = bytes.first().is_some_and(|&b| {
            b.is_ascii_uppercase()
                && b != b'I'
                && !bytes.get(1).is_some_and(u8::is_ascii_alphabetic)
                && (b != b'A'
                    || !rest[1..]
                        .trim_start_matches(is_space)
                        .bytes()
                        .next()
                        .is_some_and(|c| c.is_ascii_lowercase()))
        });
        if next_is_digit || next_is_letter_designator {
            return true;
        }
    }
    // Month abbreviations before a day number (`Nov. 24, 2026`, `Jan. 5`)
    if matches!(
        lower.as_str(),
        "jan"
            | "feb"
            | "mar"
            | "apr"
            | "jun"
            | "jul"
            | "aug"
            | "sep"
            | "sept"
            | "oct"
            | "nov"
            | "dec"
    ) && text[run_end..]
        .trim_start_matches(is_space)
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_digit())
    {
        return true;
    }
    // Single uppercase initial (`C.`, `O.`, `H.`, `A.`) — not standalone pronoun `I.`
    if word.len() == 1 && word.as_bytes()[0].is_ascii_uppercase() && word != "I" {
        return true;
    }
    // Dotted initialism (`a.m`, `p.m`, `U.S`, `I.Q`) when followed by lowercase or non-sentence-end
    if word.contains('.')
        && word
            .split('.')
            .all(|p| p.len() == 1 && p.as_bytes()[0].is_ascii_alphabetic())
    {
        return true;
    }
    false
}

/// Byte-offset map produced by [`strip_markdown_links_mapped`] to map byte ranges in the
/// stripped string back to byte ranges in the original input string.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MarkdownLinkMap {
    pieces: Vec<MarkdownLinkPiece>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct MarkdownLinkPiece {
    stripped_start: usize,
    orig_start: usize,
    len: usize,
}

impl MarkdownLinkMap {
    fn map_byte_pos(&self, stripped_pos: usize) -> usize {
        let idx = self
            .pieces
            .partition_point(|piece| piece.stripped_start <= stripped_pos);
        if let Some(p) = idx.checked_sub(1).and_then(|i| self.pieces.get(i)) {
            let offset = stripped_pos.saturating_sub(p.stripped_start);
            if offset < p.len {
                p.orig_start + offset
            } else {
                p.orig_start + p.len
            }
        } else {
            self.pieces.first().map_or(0, |p| p.orig_start)
        }
    }

    /// Maps a half-open byte range `[stripped_start, stripped_end)` (whose endpoints must be
    /// valid UTF-8 character boundaries in the stripped string) back to a contiguous half-open
    /// byte range `(orig_start, orig_end)` in the original input.
    ///
    /// When the stripped range crosses a deleted markdown link seam (`[` or `](url)`), selects the
    /// longest contiguous original run covered by `[stripped_start, stripped_end)` so highlights
    /// never span across a deleted URL. Empty ranges and synthetic-gap ranges project to valid
    /// UTF-8 character boundaries in the original input.
    #[must_use]
    pub fn map_byte_range(&self, stripped_start: usize, stripped_end: usize) -> (usize, usize) {
        if self.pieces.is_empty() {
            return (stripped_start, stripped_end);
        }
        if stripped_start >= stripped_end {
            let pos = self.map_byte_pos(stripped_start);
            return (pos, pos);
        }
        let mut idx = self
            .pieces
            .partition_point(|piece| piece.stripped_start <= stripped_start)
            .saturating_sub(1);
        let mut best: Option<(usize, usize)> = None;
        let mut cur_run: Option<(usize, usize)> = None;

        while idx < self.pieces.len() {
            let p = self.pieces[idx];
            let p_end = p.stripped_start + p.len;
            if p.stripped_start >= stripped_end {
                break;
            }
            if p_end > stripped_start {
                let s = stripped_start.max(p.stripped_start);
                let e = stripped_end.min(p_end);
                let orig_s = p.orig_start + (s - p.stripped_start);
                let orig_e = p.orig_start + (e - p.stripped_start);
                match cur_run {
                    Some((rs, re)) if re == orig_s => {
                        cur_run = Some((rs, orig_e));
                    }
                    Some(prev) => {
                        if best.is_none_or(|(bs, be)| prev.1 - prev.0 > be - bs) {
                            best = Some(prev);
                        }
                        cur_run = Some((orig_s, orig_e));
                    }
                    None => {
                        cur_run = Some((orig_s, orig_e));
                    }
                }
            }
            idx += 1;
        }
        if let Some(last) = cur_run
            && best.is_none_or(|(bs, be)| last.1 - last.0 > be - bs)
        {
            best = Some(last);
        }
        if let Some(span) = best {
            return span;
        }
        let boundary = self.map_byte_pos(stripped_start);
        (boundary, boundary)
    }
}

const fn is_dropped_between_links(c: char) -> bool {
    crate::english::chars::is_invisible_control(c)
        || crate::english::chars::is_skin_tone_modifier(c)
        || crate::english::chars::is_combining_mark(c)
        || matches!(c, '\u{200B}' | '\u{200D}')
        || (c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
}

/// Replaces bounded markdown `[label](url)` links with `label` in linear time, also returning a
/// [`MarkdownLinkMap`] for mapping stripped byte ranges back to the original input.
///
/// Returns `(Cow::Borrowed(input), MarkdownLinkMap::default())` without allocating when no valid
/// markdown link is present.
#[must_use]
pub fn strip_markdown_links_mapped(input: &str) -> (Cow<'_, str>, MarkdownLinkMap) {
    if !input.contains("](") {
        return (Cow::Borrowed(input), MarkdownLinkMap::default());
    }
    let bytes = input.as_bytes();
    let mut out: Option<String> = None;
    let mut pieces: Vec<MarkdownLinkPiece> = Vec::new();
    let mut copied_until = 0_usize;
    let mut prev_ended_with_link = false;
    let mut last_surviving: Option<char> = None;
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] == b'['
            && let Some((close_bracket, close_paren)) = find_markdown_link_parts(input, i)
        {
            let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
            if i > copied_until {
                let between = &input[copied_until..i];
                pieces.push(MarkdownLinkPiece {
                    stripped_start: buf.len(),
                    orig_start: copied_until,
                    len: i - copied_until,
                });
                buf.push_str(between);
                if let Some(ch) = between
                    .chars()
                    .rev()
                    .find(|&c| !is_dropped_between_links(c))
                {
                    last_surviving = Some(ch);
                    prev_ended_with_link = false;
                }
            }
            let label_start = i + 1;
            let label_len = close_bracket - label_start;
            if label_len > 0 {
                let label = &input[label_start..close_bracket];
                let next_surviving = label.chars().find(|&c| !is_dropped_between_links(c));
                if let Some(first_ch) = next_surviving {
                    if prev_ended_with_link
                        && last_surviving.is_some_and(|c| !c.is_whitespace())
                        && !first_ch.is_whitespace()
                    {
                        // Separate directly adjacent Markdown links (`[help](u)[center](v)`,
                        // `[25](u)[GB](v)`) so both synthesis paths speak and highlight each label.
                        buf.push(' ');
                    }
                    last_surviving = label.chars().rev().find(|&c| !is_dropped_between_links(c));
                    prev_ended_with_link = true;
                }
                pieces.push(MarkdownLinkPiece {
                    stripped_start: buf.len(),
                    orig_start: label_start,
                    len: label_len,
                });
                buf.push_str(label);
            }
            i = close_paren + 1;
            copied_until = i;
            continue;
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            if bytes.len() > copied_until {
                pieces.push(MarkdownLinkPiece {
                    stripped_start: buf.len(),
                    orig_start: copied_until,
                    len: bytes.len() - copied_until,
                });
                buf.push_str(&input[copied_until..]);
            }
            (Cow::Owned(buf), MarkdownLinkMap { pieces })
        }
        None => (Cow::Borrowed(input), MarkdownLinkMap::default()),
    }
}

/// Replaces bounded markdown `[label](url)` links with `label` in linear time.
///
/// Returns `Cow::Borrowed(input)` without allocating when no valid markdown link is present.
#[must_use]
pub fn strip_markdown_links(input: &str) -> Cow<'_, str> {
    strip_markdown_links_mapped(input).0
}

/// If `text[start..]` begins a bounded markdown link `[label](url)`, returns
/// `(close_bracket_byte, close_paren_byte)`.
pub(crate) fn find_markdown_link_parts(text: &str, start: usize) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    if bytes.get(start) != Some(&b'[') {
        return None;
    }
    let mut j = start + 1;
    let label_limit = (start + 256).min(bytes.len());
    while j < label_limit {
        if bytes[j] == b']' && j + 1 < bytes.len() && bytes[j + 1] == b'(' {
            let mut k = j + 2;
            let url_limit = (k + 512).min(bytes.len());
            let mut depth = 0_usize;
            while k < url_limit && bytes[k] != b'\n' {
                if bytes[k] == b'\\' && k + 1 < url_limit {
                    k += 2;
                    continue;
                }
                if bytes[k] == b'(' {
                    depth += 1;
                } else if bytes[k] == b')' {
                    if depth == 0 {
                        return Some((j, k));
                    }
                    depth -= 1;
                }
                k += 1;
            }
            return None;
        }
        if bytes[j] == b'[' || bytes[j] == b'\n' {
            return None;
        }
        j += 1;
    }
    None
}

/// If `text[start..]` begins a bounded markdown link `[label](url)`, returns the byte offset
/// immediately after the closing `)`.
pub(crate) fn find_markdown_link_end(text: &str, start: usize) -> Option<usize> {
    find_markdown_link_parts(text, start).map(|(_, close_paren)| close_paren + 1)
}

fn is_space(character: char) -> bool {
    character == '\u{200B}' || u16::try_from(u32::from(character)).is_ok_and(is_java_whitespace)
}

#[cfg(test)]
mod tests {
    use super::{
        PhraseBoundary, PhraseSpan, mini_phrases, split_phrase_to_limit, streaming_phrase_spans,
        strip_markdown_links,
    };

    #[test]
    fn phrase_limits_preserve_unicode_and_prefer_punctuation() {
        assert_eq!(mini_phrases(" \t\n"), [] as [&str; 0]);
        assert_eq!(mini_phrases("\u{200B} \u{200B}"), [] as [&str; 0]);
        assert_eq!(mini_phrases("Hi.\u{200B}Hello!"), ["Hi.", "Hello!"]);
        assert_eq!(mini_phrases("Hi. Hello!"), ["Hi.", "Hello!"]);
        let long = format!("{}; {}", "a".repeat(90), "b".repeat(70));
        assert_eq!(
            mini_phrases(&long),
            [format!("{};", "a".repeat(90)), "b".repeat(70)]
        );
        let surrogate = format!("{}🦀tail", "x".repeat(149));
        assert_eq!(mini_phrases(&surrogate), ["x".repeat(149), "🦀tail".into()]);
    }

    #[test]
    fn preserves_abbreviations_versions_and_urls_without_spurious_splits() {
        assert_eq!(
            mini_phrases("Mrs. Fry met Dr. Smith on Route No. 77."),
            ["Mrs. Fry met Dr. Smith on Route No. 77."]
        );
        assert_eq!(
            mini_phrases("Visit https://grapheneos.org/install/web now. Version 16.0.4 is out."),
            [
                "Visit https://grapheneos.org/install/web now.",
                "Version 16.0.4 is out."
            ]
        );
        assert_eq!(
            mini_phrases("Updated on Nov. 24, 2026."),
            ["Updated on Nov. 24, 2026."]
        );
        assert_eq!(
            mini_phrases("Open [Read this. Then go here](https://example.org/a(b)c)."),
            ["Open [Read this. Then go here](https://example.org/a(b)c)."]
        );
        // Markdown link straddling the 150 UTF-16 limit must stay whole in the next phrase.
        let prefixed_link = format!(
            "{}[Read this. Then go here](https://example.org/a(b)c).",
            "word ".repeat(27)
        );
        let link_phrases = mini_phrases(&prefixed_link);
        assert!(
            link_phrases
                .iter()
                .any(|p| p.contains("[Read this. Then go here](https://example.org/a(b)c)")),
            "markdown link split across 150-unit phrases: {link_phrases:?}"
        );
        // Must not split at the `:` inside `https://` when whitespace precedes the URL.
        let url_long = format!(
            "{} https://grapheneos.org/install/web {}",
            "word ".repeat(25),
            "tail ".repeat(15)
        );
        let url_phrases = mini_phrases(&url_long);
        assert!(
            url_phrases
                .iter()
                .any(|p| p.contains("https://grapheneos.org/install/web")),
            "URL was split across phrases: {url_phrases:?}"
        );
        // Comma right at UTF-16 offset 150 must not produce a 151-unit phrase.
        let comma_at_150 = format!("{}, {}", "a".repeat(150), "b".repeat(10));
        for p in mini_phrases(&comma_at_150) {
            assert!(
                p.encode_utf16().count() <= 150,
                "phrase exceeded 150 UTF-16 units: {}",
                p.encode_utf16().count()
            );
        }
        // Adversarial punctuation run must stay linear and fast.
        let t0 = std::time::Instant::now();
        let adv = format!("{}a", ".".repeat(50_000));
        let adv_phrases = mini_phrases(&adv);
        assert_ne!(adv_phrases, [] as [&str; 0]);
        assert!(
            t0.elapsed().as_millis() < 200,
            "phrase split took {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn streaming_phrase_spans_classify_boundaries_and_use_adaptive_continuation_limit() {
        let multi = "First sentence. Second sentence?\n\nNew paragraph!\nList item";
        let spans = streaming_phrase_spans(multi);
        assert_eq!(
            spans,
            vec![
                PhraseSpan {
                    text: "First sentence.",
                    boundary_after: PhraseBoundary::Sentence,
                },
                PhraseSpan {
                    text: "Second sentence?",
                    boundary_after: PhraseBoundary::Paragraph,
                },
                PhraseSpan {
                    text: "New paragraph!",
                    boundary_after: PhraseBoundary::Sentence,
                },
                PhraseSpan {
                    text: "List item",
                    boundary_after: PhraseBoundary::End,
                },
            ]
        );

        let lines = "Header\nItem one\r\n\r\nFooter";
        let line_spans = streaming_phrase_spans(lines);
        assert_eq!(
            line_spans,
            vec![
                PhraseSpan {
                    text: "Header",
                    boundary_after: PhraseBoundary::Newline,
                },
                PhraseSpan {
                    text: "Item one",
                    boundary_after: PhraseBoundary::Paragraph,
                },
                PhraseSpan {
                    text: "Footer",
                    boundary_after: PhraseBoundary::End,
                },
            ]
        );

        // First phrase stays <= 150 UTF-16 units; a 220-char second sentence stays whole!
        let second = format!("{} end.", "word ".repeat(43)); // ~220 chars
        let combined = format!("Short intro. {second}");
        let adaptive = streaming_phrase_spans(&combined);
        assert_eq!(adaptive.len(), 2);
        assert_eq!(adaptive[0].text, "Short intro.");
        assert_eq!(adaptive[0].boundary_after, PhraseBoundary::Sentence);
        assert_eq!(adaptive[1].text, second);
        assert_eq!(adaptive[1].boundary_after, PhraseBoundary::End);

        // Long first sentence splits <= 150 at clause or forced whitespace cleanly.
        let long_first = format!(
            "{}, {}",
            "alpha ".repeat(14).trim(),
            "beta ".repeat(20).trim()
        );
        let first_spans = streaming_phrase_spans(&long_first);
        assert_eq!(first_spans.len(), 2);
        assert!(first_spans[0].text.encode_utf16().count() <= 150);
        assert_eq!(first_spans[0].boundary_after, PhraseBoundary::Clause);
        assert_eq!(first_spans[1].boundary_after, PhraseBoundary::End);

        // Boundary strength coalescing: Paragraph > Sentence > Newline > Clause > Forced.
        assert_eq!(
            PhraseBoundary::Forced.stronger(PhraseBoundary::Clause),
            PhraseBoundary::Clause
        );
        assert_eq!(
            PhraseBoundary::Sentence.stronger(PhraseBoundary::Newline),
            PhraseBoundary::Sentence
        );
        assert_eq!(
            PhraseBoundary::Sentence.stronger(PhraseBoundary::Paragraph),
            PhraseBoundary::Paragraph
        );

        // Guillemet closing quote `»` terminates sentence cleanly.
        let guillemet = streaming_phrase_spans("«Ready?» Continue.");
        assert_eq!(
            guillemet,
            vec![
                PhraseSpan {
                    text: "«Ready?»",
                    boundary_after: PhraseBoundary::Sentence,
                },
                PhraseSpan {
                    text: "Continue.",
                    boundary_after: PhraseBoundary::End,
                },
            ]
        );

        // Long unpunctuated sentence (including trailing whitespace) must split in strict O(n) time.
        let huge = format!("{}{}", "word ".repeat(100_000), " ".repeat(100_000));
        let t_lin = std::time::Instant::now();
        let huge_pieces = split_phrase_to_limit(&huge, 150, PhraseBoundary::End);
        assert!(huge_pieces.len() > 3_000);
        assert!(
            t_lin.elapsed().as_millis() < 150,
            "split_phrase_to_limit took {:?} on 600k-char padded text",
            t_lin.elapsed()
        );
    }

    #[test]
    fn strip_markdown_links_and_strict_limit_caps() {
        // `split_phrase_to_limit` strictly obeys its UTF-16 cap even on markdown links.
        let tight =
            split_phrase_to_limit("[Open](https://example.org/a(b)c)", 3, PhraseBoundary::End);
        assert!(tight.len() > 1);
        assert!(tight.iter().all(|s| s.text.encode_utf16().count() <= 3));

        // `strip_markdown_links` strips bounded links cleanly and borrows without allocation otherwise.
        assert!(matches!(
            strip_markdown_links("Plain text without links."),
            std::borrow::Cow::Borrowed("Plain text without links.")
        ));
        assert!(matches!(
            strip_markdown_links("Unmatched ]( token"),
            std::borrow::Cow::Borrowed("Unmatched ]( token")
        ));
        let long_md = format!("[Open](https://example.org/{})", "a".repeat(150));
        assert_eq!(strip_markdown_links(&long_md).as_ref(), "Open");
        assert_eq!(
            strip_markdown_links("Open [Help](https://example.org/a(b)c).").as_ref(),
            "Open Help."
        );

        // `strip_markdown_links_mapped` maps stripped byte ranges back to exact original spans.
        let orig = "🔔 [read](https://example.org) read";
        let (stripped, map) = super::strip_markdown_links_mapped(orig);
        assert_eq!(stripped.as_ref(), "🔔 read read");
        let first_s = stripped.find("read").expect("first read");
        let second_s = stripped.rfind("read").expect("second read");
        let (os1, oe1) = map.map_byte_range(first_s, first_s + 4);
        let (os2, oe2) = map.map_byte_range(second_s, second_s + 4);
        assert_eq!(&orig[os1..oe1], "read");
        assert_eq!(&orig[os2..oe2], "read");
        assert!(oe1 < os2);
        assert_eq!(orig[..os1].encode_utf16().count(), 4);
        assert_eq!(orig[..oe1].encode_utf16().count(), 8);

        // Trailing punctuation or wrappers adjacent to a stripped link must never span the URL.
        let punct_link = "Open [Help](https://example.org/a(b)c).";
        let (sp2, map2) = super::strip_markdown_links_mapped(punct_link);
        assert_eq!(sp2.as_ref(), "Open Help.");
        let (hs, he) = map2.map_byte_range(5, 10);
        assert_eq!(&punct_link[hs..he], "Help");

        let wrapped_link = "([Help](https://example.org/a(b)c))";
        let (sp3, map3) = super::strip_markdown_links_mapped(wrapped_link);
        assert_eq!(sp3.as_ref(), "(Help)");
        let (ws, we) = map3.map_byte_range(0, sp3.len());
        assert_eq!(&wrapped_link[ws..we], "Help");

        // Navigation/address designator periods must not split before route/unit identifiers,
        // while ordinary prose (`That was apt. She nodded.`) must still split cleanly.
        assert_eq!(mini_phrases("Take Hwy. 101 E to Apt. 4B."), vec!["Take Hwy. 101 E to Apt. 4B."]);
        assert_eq!(mini_phrases("Visit Ste. 200 in Bldg. A."), vec!["Visit Ste. 200 in Bldg. A."]);
        assert_eq!(
            mini_phrases("That was apt. She nodded."),
            vec!["That was apt.", "She nodded."]
        );
        assert_eq!(
            mini_phrases("That was apt. A few people agreed."),
            vec!["That was apt.", "A few people agreed."]
        );
        assert_eq!(
            mini_phrases("That was apt. 2 more people agreed."),
            vec!["That was apt.", "2 more people agreed."]
        );
        assert_eq!(
            mini_phrases("Visit Apt. (4B)."),
            vec!["Visit Apt. (4B)."]
        );
        assert_eq!(
            mini_phrases("Visit Apt. “4B”."),
            vec!["Visit Apt. “4B”."]
        );
        assert_eq!(
            mini_phrases("THAT WAS APT. 2 MORE PEOPLE AGREED."),
            vec!["THAT WAS APT.", "2 MORE PEOPLE AGREED."]
        );
    }
}
