//! Defines the accepted English text-frontend lexicon (`GOSLEX2\0`) and acoustic phone-symbol schemas.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Debug, Display, Formatter};
use std::ops::Deref;
use std::str;

/// Defines the exact phone symbol order accepted by the acoustic model.
///
/// Attribution: symbol inventory and ordering adapted from `GrapheneOS`
/// `SpeechServices` `Symbols.kt` (MIT License); see root `CREDITS`.
pub const PHONE_SYMBOLS: &str = concat!(
    "_",
    ";:,.!?¡¿—…\"«»“” ",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
    "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘ",
    "ɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞",
    "↓↑→↗↘'̩'ᵻ",
    "ᵊ",
);
/// Defines the stable part-of-speech tag ABI used by lexicon entries and disambiguation.
pub const POS_OUTCOMES: [&str; 38] = [
    "PROPN",
    "PUNCT",
    "ADJ",
    "NOUN",
    "VERB",
    "DET",
    "ADP",
    "AUX",
    "PRON",
    "PART",
    "SCONJ",
    "NUM",
    "ADV",
    "CCONJ",
    "AUX+PART",
    "ADJ+PART",
    "PRON+AUX",
    "PROPN+PART",
    "NOUN+PART",
    "PRON+PART",
    "VERB+PRON",
    "INTJ",
    "X",
    "SYM",
    "ADV+AUX",
    "PROPN+AUX",
    "PRON+VERB",
    "NOUN+AUX",
    "VERB+PART",
    "NUM+PART",
    "ADV+PART",
    "PROPN+PROPN",
    "DET+NOUN",
    "NOUN+ADP",
    "VERB+ADV",
    "ADP+ADP",
    "AUX+AUX",
    "AUX+PART+VERB",
];

const LEXICON_MAGIC: [u8; 8] = *b"GOSLEX2\0";
const LEXICON_HEADER_BYTES: usize = 16;
const LEXICON_INDEX_BYTES: usize = size_of::<u32>();
const MAXIMUM_LEXICON_ENTRIES: usize = 1_000_000;
const MAXIMUM_BLOCK_SIZE: usize = 256;
const MAXIMUM_PHONE_ALPHABET: usize = 64;
const MAXIMUM_POS_TAGS: usize = 127;
const MAXIMUM_KEY_BYTES: usize = 255;
const MAXIMUM_PHONE_LEN: usize = 254;
const KEY_ESCAPE: u8 = 0xFF;
const VAL_STRING_ESCAPE: u8 = 0x7F;
const VAL_MAP_FLAG: u8 = 0x80;
const MAP_NULL_LEN: u8 = 0xFF;
const INLINE_TEXT_CAPACITY: usize = 96;

/// Default block size for `GOSLEX2\0` front-coded blocks.
pub const DEFAULT_LEXICON_BLOCK_SIZE: u16 = 32;

/// Compact owned UTF-8 pronunciation string stored inline on the stack for all real English words
/// (up to 96 UTF-8 bytes) with heap fallback for longer synthetic strings.
#[derive(Clone, Eq, PartialEq)]
pub struct LexiconText(LexiconTextRepr);

#[derive(Clone, Eq, PartialEq)]
enum LexiconTextRepr {
    Inline { buf: [u8; INLINE_TEXT_CAPACITY], len: u8 },
    Heap(String),
}

impl LexiconText {
    /// Returns the decoded UTF-8 string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match &self.0 {
            LexiconTextRepr::Inline { buf, len } => {
                str::from_utf8(&buf[..usize::from(*len)]).unwrap_or("")
            }
            LexiconTextRepr::Heap(s) => s.as_str(),
        }
    }

    fn from_phone_ids(phone_ids: &[u8], alphabet: &[char]) -> Self {
        let mut inline = [0_u8; INLINE_TEXT_CAPACITY];
        let mut len = 0_usize;
        let mut char_buf = [0_u8; 4];
        for (idx, &pid) in phone_ids.iter().enumerate() {
            let ch = alphabet[usize::from(pid)];
            let encoded = ch.encode_utf8(&mut char_buf).as_bytes();
            if len + encoded.len() <= INLINE_TEXT_CAPACITY {
                inline[len..len + encoded.len()].copy_from_slice(encoded);
                len += encoded.len();
            } else {
                let mut heap = String::with_capacity(phone_ids.len() * 2);
                heap.push_str(
                    str::from_utf8(&inline[..len]).expect("inline prefix is valid UTF-8"),
                );
                for &rem_pid in &phone_ids[idx..] {
                    heap.push(alphabet[usize::from(rem_pid)]);
                }
                return Self(LexiconTextRepr::Heap(heap));
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        Self(LexiconTextRepr::Inline {
            buf: inline,
            len: len as u8,
        })
    }
}

impl Deref for LexiconText {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl AsRef<str> for LexiconText {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl Display for LexiconText {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Debug for LexiconText {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Debug::fmt(self.as_str(), f)
    }
}

impl PartialEq<str> for LexiconText {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<&str> for LexiconText {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

/// Owns one fully validated lossless front-coded packed pronunciation lexicon (`GOSLEX2\0`).
///
/// Keys and single-string IPA values are front-coded inside fixed-size sorted blocks with
/// 6-bit packed phone IDs and 1-byte POS tag IDs, allowing zero-decompression direct lookup
/// in sub-microsecond time.
#[derive(Clone, Debug)]
pub struct PackedLexicon {
    data: Box<[u8]>,
    entry_count: usize,
    block_size: usize,
    block_count: usize,
    phone_alphabet: Box<[char]>,
    pos_tags: Box<[Box<str>]>,
    default_pos_id: Option<u8>,
    index_start: usize,
    blocks_start: usize,
}

impl PackedLexicon {
    /// Validates and owns one packed `GOSLEX2\0` lexicon.
    ///
    /// # Errors
    ///
    /// Returns an error when the header, symbol tables, block index, key ordering,
    /// front-coding prefixes, 6-bit phone payloads, or map options are invalid.
    pub fn new(data: Vec<u8>) -> Result<Self, FrontendFormatError> {
        let meta = validate_lexicon(&data)?;
        Ok(Self {
            data: data.into_boxed_slice(),
            entry_count: meta.entry_count,
            block_size: meta.block_size,
            block_count: meta.block_count,
            phone_alphabet: meta.phone_alphabet,
            pos_tags: meta.pos_tags,
            default_pos_id: meta.default_pos_id,
            index_start: meta.index_start,
            blocks_start: meta.blocks_start,
        })
    }

    /// Returns the complete canonical packed representation.
    #[must_use]
    pub fn encoded(&self) -> &[u8] {
        &self.data
    }

    /// Returns the number of pronunciation entries.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entry_count
    }

    /// Returns whether the lexicon has no entries.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entry_count == 0
    }

    /// Reports whether one exact UTF-8 key exists without decoding pronunciation payloads.
    #[must_use]
    pub fn contains_key(&self, key: &str) -> bool {
        let target = key.as_bytes();
        if target.is_empty() || target.len() > MAXIMUM_KEY_BYTES {
            return false;
        }
        let Some(block_idx) = self.locate_block(target) else {
            return false;
        };
        let block = self.block_slice(block_idx);
        let count = self.entries_in_block(block_idx);
        let mut cursor = 0_usize;
        let mut key_buf = [0_u8; MAXIMUM_KEY_BYTES];
        let mut key_len = 0_usize;

        for j in 0..count {
            let next_pos = decode_block_key(block, cursor, j == 0, &mut key_buf, &mut key_len);
            match key_buf[..key_len].cmp(target) {
                Ordering::Equal => return true,
                Ordering::Greater => return false,
                Ordering::Less => {
                    cursor = skip_block_value(block, next_pos);
                }
            }
        }
        false
    }

    /// Finds one exact UTF-8 key and decodes its unambiguous pronunciation or borrows its POS map.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<LexiconValue<'_>> {
        let target = key.as_bytes();
        if target.is_empty() || target.len() > MAXIMUM_KEY_BYTES {
            return None;
        }
        let block_idx = self.locate_block(target)?;
        let block = self.block_slice(block_idx);
        let count = self.entries_in_block(block_idx);
        let mut cursor = 0_usize;
        let mut key_buf = [0_u8; MAXIMUM_KEY_BYTES];
        let mut key_len = 0_usize;
        let mut prev_phones = [0_u8; MAXIMUM_PHONE_LEN];
        let mut prev_phones_len = 0_usize;

        for j in 0..count {
            let val_pos = decode_block_key(block, cursor, j == 0, &mut key_buf, &mut key_len);
            match key_buf[..key_len].cmp(target) {
                Ordering::Greater => return None,
                Ordering::Equal => {
                    let tag = block[val_pos];
                    if (tag & VAL_MAP_FLAG) == 0 {
                        let _ = decode_string_phones(
                            block,
                            val_pos,
                            &mut prev_phones,
                            &mut prev_phones_len,
                        );
                        return Some(LexiconValue::String(LexiconText::from_phone_ids(
                            &prev_phones[..prev_phones_len],
                            &self.phone_alphabet,
                        )));
                    }
                    let opt_count = usize::from(tag & !VAL_MAP_FLAG);
                    let end = skip_map_options(block, val_pos + 1, opt_count);
                    return Some(LexiconValue::Map(LexiconOptions {
                        lexicon: self,
                        data: &block[val_pos + 1..end],
                        count: opt_count,
                    }));
                }
                Ordering::Less => {
                    let tag = block[val_pos];
                    if (tag & VAL_MAP_FLAG) == 0 {
                        cursor = decode_string_phones(
                            block,
                            val_pos,
                            &mut prev_phones,
                            &mut prev_phones_len,
                        );
                    } else {
                        let opt_count = usize::from(tag & !VAL_MAP_FLAG);
                        cursor = update_prev_phones_from_map(
                            block,
                            val_pos + 1,
                            opt_count,
                            self.default_pos_id,
                            &mut prev_phones,
                            &mut prev_phones_len,
                        );
                    }
                }
            }
        }
        None
    }

    /// Binary-searches block anchor keys to find the unique block that could contain `target`.
    fn locate_block(&self, target: &[u8]) -> Option<usize> {
        let mut lo = 0_usize;
        let mut hi = self.block_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let anchor = self.block_anchor_key(mid);
            match anchor.cmp(target) {
                Ordering::Less | Ordering::Equal => lo = mid + 1,
                Ordering::Greater => hi = mid,
            }
        }
        lo.checked_sub(1)
    }

    fn block_anchor_key(&self, block_idx: usize) -> &[u8] {
        let start = self.blocks_start + self.block_offset(block_idx);
        let key_len = usize::from(self.data[start]);
        &self.data[start + 1..start + 1 + key_len]
    }

    fn block_slice(&self, block_idx: usize) -> &[u8] {
        let start = self.blocks_start + self.block_offset(block_idx);
        let end = self.blocks_start + self.block_offset(block_idx + 1);
        &self.data[start..end]
    }

    fn entries_in_block(&self, block_idx: usize) -> usize {
        let remaining = self.entry_count - block_idx * self.block_size;
        remaining.min(self.block_size)
    }

    fn block_offset(&self, index: usize) -> usize {
        let offset = self.index_start + index * LEXICON_INDEX_BYTES;
        usize::try_from(u32::from_le_bytes(
            self.data[offset..offset + LEXICON_INDEX_BYTES]
                .try_into()
                .expect("validated lexicon offset has fixed width"),
        ))
        .expect("u32 fits supported usize")
    }

    fn pos_tag(&self, id: u8) -> &str {
        self.pos_tags[usize::from(id)].as_ref()
    }
}

/// Borrows or returns one unambiguous or context-dependent pronunciation.
#[derive(Clone, Debug)]
pub enum LexiconValue<'data> {
    /// Stores one decoded exact pronunciation.
    String(LexiconText),
    /// Borrows context keys and optional pronunciations from the packed block.
    Map(LexiconOptions<'data>),
}

/// Borrows the context options for one pronunciation.
#[derive(Clone, Copy, Debug)]
pub struct LexiconOptions<'data> {
    lexicon: &'data PackedLexicon,
    data: &'data [u8],
    count: usize,
}

impl<'data> LexiconOptions<'data> {
    /// Finds one exact option and distinguishes a null value from absence.
    #[must_use]
    pub fn get(self, key: &str) -> Option<Option<LexiconText>> {
        self.iter()
            .find(|option| option.key == key)
            .map(|option| option.pronunciation)
    }

    /// Iterates over options in their encoded order.
    #[must_use]
    pub const fn iter(self) -> LexiconOptionIter<'data> {
        LexiconOptionIter {
            lexicon: self.lexicon,
            remaining: self.data,
            count: self.count,
        }
    }

    /// Returns the number of context options.
    #[must_use]
    pub const fn len(self) -> usize {
        self.count
    }

    /// Returns whether the context map has no options.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.count == 0
    }
}

/// One decoded context-dependent pronunciation option.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LexiconOption<'data> {
    /// Borrows the context key from the lexicon POS table.
    pub key: &'data str,
    /// Stores the decoded pronunciation or an explicit null.
    pub pronunciation: Option<LexiconText>,
}

/// Iterates over validated context-dependent pronunciation options.
#[derive(Clone, Debug)]
pub struct LexiconOptionIter<'data> {
    lexicon: &'data PackedLexicon,
    remaining: &'data [u8],
    count: usize,
}

impl<'data> Iterator for LexiconOptionIter<'data> {
    type Item = LexiconOption<'data>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.count == 0 {
            return None;
        }
        let pos_id = self.remaining[0];
        let opt_len = self.remaining[1];
        let key = self.lexicon.pos_tag(pos_id);
        let (pronunciation, advance) = if opt_len == MAP_NULL_LEN {
            (None, 2)
        } else {
            let n_phones = usize::from(opt_len);
            let n_bytes = packed6_bytes(n_phones);
            let mut ids = [0_u8; MAXIMUM_PHONE_LEN];
            unpack6(&self.remaining[2..2 + n_bytes], n_phones, &mut ids[..n_phones]);
            let text = LexiconText::from_phone_ids(&ids[..n_phones], &self.lexicon.phone_alphabet);
            (Some(text), 2 + n_bytes)
        };
        self.remaining = &self.remaining[advance..];
        self.count -= 1;
        Some(LexiconOption { key, pronunciation })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.count, Some(self.count))
    }
}

impl ExactSizeIterator for LexiconOptionIter<'_> {}

/// Input value for encoding one entry into `GOSLEX2\0`.
#[derive(Clone, Debug)]
pub enum LexiconValueInput<'a> {
    /// Unambiguous pronunciation string.
    String(&'a str),
    /// Context-dependent `(pos_tag, optional_pronunciation)` options.
    Map(Vec<(&'a str, Option<&'a str>)>),
}

/// Input entry for encoding into `GOSLEX2\0`.
#[derive(Clone, Debug)]
pub struct LexiconEntryInput<'a> {
    /// Strictly unique UTF-8 lookup key (`1..=255` bytes).
    pub key: &'a str,
    /// Associated pronunciation or POS option map.
    pub value: LexiconValueInput<'a>,
}

/// Encodes sorted lexicon entries into the canonical lossless `GOSLEX2\0` binary format.
///
/// Entries must be strictly sorted by UTF-8 key bytes. All phone characters across entries
/// must fit in `<= 64` unique symbols and all POS tag names in `<= 127` unique tags.
///
/// # Errors
///
/// Returns an error if keys are empty, oversized, unsorted, or exceed symbol-table bounds.
#[allow(clippy::too_many_lines, clippy::missing_panics_doc)]
pub fn encode_lexicon_v2(
    entries: &[LexiconEntryInput<'_>],
    block_size: u16,
) -> Result<Vec<u8>, FrontendFormatError> {
    if entries.is_empty() || entries.len() > MAXIMUM_LEXICON_ENTRIES {
        return Err(FrontendFormatError::new(
            "packed lexicon entry count is invalid",
        ));
    }
    let bsize = usize::from(block_size);
    if bsize == 0 || bsize > MAXIMUM_BLOCK_SIZE {
        return Err(FrontendFormatError::new("packed lexicon block size is invalid"));
    }

    // Collect unique phone symbols and POS tags in canonical deterministic sorted order.
    let mut phone_set = BTreeMap::<char, u8>::new();
    let mut pos_set = BTreeMap::<&str, u8>::new();
    let mut prev_key: Option<&[u8]> = None;

    for entry in entries {
        let kb = entry.key.as_bytes();
        if kb.is_empty() || kb.len() > MAXIMUM_KEY_BYTES {
            return Err(FrontendFormatError::new("packed lexicon key length is invalid"));
        }
        if prev_key.is_some_and(|p| p >= kb) {
            return Err(FrontendFormatError::new(
                "packed lexicon keys are not strictly ordered",
            ));
        }
        prev_key = Some(kb);
        match &entry.value {
            LexiconValueInput::String(s) => {
                if s.chars().count() > MAXIMUM_PHONE_LEN {
                    return Err(FrontendFormatError::new(
                        "packed lexicon pronunciation exceeds max phone length",
                    ));
                }
                for ch in s.chars() {
                    phone_set.entry(ch).or_insert(0);
                }
            }
            LexiconValueInput::Map(opts) => {
                if opts.is_empty() || opts.len() > MAXIMUM_POS_TAGS {
                    return Err(FrontendFormatError::new(
                        "packed lexicon map option count is invalid",
                    ));
                }
                for (pos_key, val) in opts {
                    if pos_key.is_empty() || pos_key.len() > 32 {
                        return Err(FrontendFormatError::new("packed lexicon POS tag is invalid"));
                    }
                    pos_set.entry(pos_key).or_insert(0);
                    if let Some(s) = val {
                        if s.chars().count() > MAXIMUM_PHONE_LEN {
                            return Err(FrontendFormatError::new(
                                "packed lexicon pronunciation exceeds max phone length",
                            ));
                        }
                        for ch in s.chars() {
                            phone_set.entry(ch).or_insert(0);
                        }
                    }
                }
            }
        }
    }

    if phone_set.is_empty() || phone_set.len() > MAXIMUM_PHONE_ALPHABET {
        return Err(FrontendFormatError::new(
            "packed lexicon phone alphabet exceeds 64 symbols",
        ));
    }
    if pos_set.len() > MAXIMUM_POS_TAGS {
        return Err(FrontendFormatError::new(
            "packed lexicon POS tag table exceeds 127 entries",
        ));
    }

    let mut phone_chars = Vec::with_capacity(phone_set.len());
    for (idx, (ch, slot)) in phone_set.iter_mut().enumerate() {
        *slot = u8::try_from(idx).expect("phone count <= 64");
        phone_chars.push(*ch);
    }
    let mut pos_names = Vec::with_capacity(pos_set.len());
    for (idx, (name, slot)) in pos_set.iter_mut().enumerate() {
        *slot = u8::try_from(idx).expect("pos count <= 127");
        pos_names.push(*name);
    }

    let block_count = entries.len().div_ceil(bsize);
    let mut block_offsets = Vec::with_capacity(block_count + 1);
    let mut payload = Vec::with_capacity(entries.len() * 12);

    let mut phone_tmp = [0_u8; MAXIMUM_PHONE_LEN];
    let mut prev_phones = [0_u8; MAXIMUM_PHONE_LEN];

    for bi in 0..block_count {
        block_offsets.push(
            u32::try_from(payload.len())
                .map_err(|_| FrontendFormatError::new("packed lexicon payload exceeds u32"))?,
        );
        let start = bi * bsize;
        let end = (start + bsize).min(entries.len());
        let mut prev_k: &[u8] = b"";
        let mut prev_phones_len = 0_usize;

        for (j, entry) in entries[start..end].iter().enumerate() {
            let kb = entry.key.as_bytes();
            if j == 0 {
                payload.push(u8::try_from(kb.len()).expect("key len <= 255"));
                payload.extend_from_slice(kb);
            } else {
                let lcp = common_prefix_len(prev_k, kb);
                let suf = kb.len() - lcp;
                if lcp < 15 && suf < 16 {
                    let b = u8::try_from((lcp << 4) | suf).expect("fits u8");
                    payload.push(b);
                } else {
                    payload.push(KEY_ESCAPE);
                    payload.push(u8::try_from(lcp).expect("lcp <= 255"));
                    payload.push(u8::try_from(suf).expect("suf <= 255"));
                }
                payload.extend_from_slice(&kb[lcp..]);
            }
            prev_k = kb;

            match &entry.value {
                LexiconValueInput::String(s) => {
                    let n_phones = encode_chars_to_ids(s, &phone_set, &mut phone_tmp);
                    let vlcp = if j == 0 {
                        0
                    } else {
                        common_prefix_len(&prev_phones[..prev_phones_len], &phone_tmp[..n_phones])
                    };
                    let vsuf = n_phones - vlcp;
                    if vlcp < 8 && vsuf < 16 && !(vlcp == 7 && vsuf == 15) {
                        let tag = u8::try_from((vlcp << 4) | vsuf).expect("fits 7 bits");
                        payload.push(tag);
                    } else {
                        payload.push(VAL_STRING_ESCAPE);
                        payload.push(u8::try_from(vlcp).expect("vlcp <= 254"));
                        payload.push(u8::try_from(vsuf).expect("vsuf <= 254"));
                    }
                    pack6_into(&phone_tmp[vlcp..n_phones], &mut payload);
                    prev_phones[..n_phones].copy_from_slice(&phone_tmp[..n_phones]);
                    prev_phones_len = n_phones;
                }
                LexiconValueInput::Map(opts) => {
                    let tag = VAL_MAP_FLAG | u8::try_from(opts.len()).expect("opts <= 127");
                    payload.push(tag);
                    let mut seen_pos = 0_u128;
                    let mut next_default_len = 0_usize;
                    let mut next_default = [0_u8; MAXIMUM_PHONE_LEN];
                    for (pos_key, val) in opts {
                        let pid = pos_set[pos_key];
                        let bit = 1_u128 << pid;
                        if seen_pos & bit != 0 {
                            return Err(FrontendFormatError::new(
                                "packed lexicon map entry has duplicate POS tag",
                            ));
                        }
                        seen_pos |= bit;
                        payload.push(pid);
                        if let Some(s) = val {
                            let n_phones = encode_chars_to_ids(s, &phone_set, &mut phone_tmp);
                            payload.push(u8::try_from(n_phones).expect("n_phones <= 254"));
                            pack6_into(&phone_tmp[..n_phones], &mut payload);
                            if *pos_key == "DEFAULT" {
                                next_default[..n_phones].copy_from_slice(&phone_tmp[..n_phones]);
                                next_default_len = n_phones;
                            }
                        } else {
                            payload.push(MAP_NULL_LEN);
                        }
                    }
                    prev_phones[..next_default_len].copy_from_slice(&next_default[..next_default_len]);
                    prev_phones_len = next_default_len;
                }
            }
        }
    }
    block_offsets.push(
        u32::try_from(payload.len())
            .map_err(|_| FrontendFormatError::new("packed lexicon payload exceeds u32"))?,
    );

    let mut out = Vec::with_capacity(LEXICON_HEADER_BYTES + 256 + block_offsets.len() * 4 + payload.len());
    out.extend_from_slice(&LEXICON_MAGIC);
    out.extend_from_slice(
        &u32::try_from(entries.len())
            .expect("entry count fits u32")
            .to_le_bytes(),
    );
    out.extend_from_slice(&block_size.to_le_bytes());
    out.push(u8::try_from(phone_chars.len()).expect("phone count <= 64"));
    out.push(u8::try_from(pos_names.len()).expect("pos count <= 127"));

    let mut char_buf = [0_u8; 4];
    for ch in phone_chars {
        let s = ch.encode_utf8(&mut char_buf).as_bytes();
        out.push(u8::try_from(s.len()).expect("utf8 len <= 4"));
        out.extend_from_slice(s);
    }
    for name in pos_names {
        let nb = name.as_bytes();
        out.push(u8::try_from(nb.len()).expect("pos len <= 32"));
        out.extend_from_slice(nb);
    }
    for off in block_offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Reports an invalid packed lexicon asset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FrontendFormatError(String);

impl FrontendFormatError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl Display for FrontendFormatError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for FrontendFormatError {}

struct ValidatedMeta {
    entry_count: usize,
    block_size: usize,
    block_count: usize,
    phone_alphabet: Box<[char]>,
    pos_tags: Box<[Box<str>]>,
    default_pos_id: Option<u8>,
    index_start: usize,
    blocks_start: usize,
}

#[allow(clippy::too_many_lines)]
fn validate_lexicon(data: &[u8]) -> Result<ValidatedMeta, FrontendFormatError> {
    if data.len() < LEXICON_HEADER_BYTES {
        return Err(FrontendFormatError::new("packed lexicon is too short"));
    }
    if data[..LEXICON_MAGIC.len()] != LEXICON_MAGIC {
        return Err(FrontendFormatError::new("packed lexicon magic is invalid"));
    }
    let entry_count = usize::try_from(read_u32(data, 8)?)
        .map_err(|_| FrontendFormatError::new("packed lexicon count exceeds usize"))?;
    if entry_count == 0 || entry_count > MAXIMUM_LEXICON_ENTRIES {
        return Err(FrontendFormatError::new(
            "packed lexicon entry count is invalid",
        ));
    }
    let block_size = usize::from(read_u16(data, 12)?);
    if block_size == 0 || block_size > MAXIMUM_BLOCK_SIZE {
        return Err(FrontendFormatError::new(
            "packed lexicon block size is invalid",
        ));
    }
    let phone_count = usize::from(data[14]);
    let pos_count = usize::from(data[15]);
    if phone_count == 0 || phone_count > MAXIMUM_PHONE_ALPHABET {
        return Err(FrontendFormatError::new(
            "packed lexicon phone alphabet count is invalid",
        ));
    }
    if pos_count > MAXIMUM_POS_TAGS {
        return Err(FrontendFormatError::new(
            "packed lexicon POS tag count is invalid",
        ));
    }

    let mut pos = LEXICON_HEADER_BYTES;
    let mut phone_alphabet = Vec::with_capacity(phone_count);
    for _ in 0..phone_count {
        let len = usize::from(*data.get(pos).ok_or_else(|| {
            FrontendFormatError::new("packed lexicon phone table is truncated")
        })?);
        pos += 1;
        if len == 0 || len > 4 {
            return Err(FrontendFormatError::new(
                "packed lexicon phone symbol length is invalid",
            ));
        }
        let slice = data.get(pos..pos + len).ok_or_else(|| {
            FrontendFormatError::new("packed lexicon phone table is truncated")
        })?;
        pos += len;
        let s = str::from_utf8(slice)
            .map_err(|_| FrontendFormatError::new("packed lexicon phone symbol is not UTF-8"))?;
        let mut chars = s.chars();
        let ch = chars.next().ok_or_else(|| {
            FrontendFormatError::new("packed lexicon phone symbol is empty")
        })?;
        if chars.next().is_some() {
            return Err(FrontendFormatError::new(
                "packed lexicon phone entry must be one scalar char",
            ));
        }
        if phone_alphabet.last().is_some_and(|&prev| ch <= prev) {
            return Err(FrontendFormatError::new(
                "packed lexicon phone alphabet must be strictly sorted and unique",
            ));
        }
        phone_alphabet.push(ch);
    }

    let mut pos_tags: Vec<Box<str>> = Vec::with_capacity(pos_count);
    let mut default_pos_id = None;
    for idx in 0..pos_count {
        let len = usize::from(*data.get(pos).ok_or_else(|| {
            FrontendFormatError::new("packed lexicon POS table is truncated")
        })?);
        pos += 1;
        if len == 0 || len > 32 {
            return Err(FrontendFormatError::new(
                "packed lexicon POS tag length is invalid",
            ));
        }
        let slice = data.get(pos..pos + len).ok_or_else(|| {
            FrontendFormatError::new("packed lexicon POS table is truncated")
        })?;
        pos += len;
        let s = str::from_utf8(slice)
            .map_err(|_| FrontendFormatError::new("packed lexicon POS tag is not UTF-8"))?;
        if pos_tags.last().is_some_and(|prev| s <= prev.as_ref()) {
            return Err(FrontendFormatError::new(
                "packed lexicon POS table must be strictly sorted and unique",
            ));
        }
        if s == "DEFAULT" {
            default_pos_id = Some(u8::try_from(idx).expect("pos idx <= 127"));
        }
        pos_tags.push(s.into());
    }

    let index_start = pos;
    let block_count = entry_count.div_ceil(block_size);
    let index_bytes = block_count
        .checked_add(1)
        .and_then(|c| c.checked_mul(LEXICON_INDEX_BYTES))
        .ok_or_else(|| FrontendFormatError::new("packed lexicon index size overflows usize"))?;
    let blocks_start = index_start
        .checked_add(index_bytes)
        .ok_or_else(|| FrontendFormatError::new("packed lexicon blocks start overflows usize"))?;
    if blocks_start > data.len() {
        return Err(FrontendFormatError::new(
            "packed lexicon block index exceeds asset",
        ));
    }

    let mut offsets = Vec::with_capacity(block_count + 1);
    for i in 0..=block_count {
        let off = usize::try_from(read_u32(data, index_start + i * LEXICON_INDEX_BYTES)?)
            .map_err(|_| FrontendFormatError::new("packed lexicon block offset exceeds usize"))?;
        offsets.push(off);
    }
    if offsets[0] != 0 || offsets.windows(2).any(|w| w[0] >= w[1]) {
        return Err(FrontendFormatError::new(
            "packed lexicon block offsets are invalid",
        ));
    }
    let payload_len = data.len() - blocks_start;
    if offsets.last().copied() != Some(payload_len) {
        return Err(FrontendFormatError::new(
            "packed lexicon payload size differs from block index",
        ));
    }

    // Exhaustively validate every block, entry ordering, prefix bounds, and 6-bit phone payloads.
    let mut prev_global_key = [0_u8; MAXIMUM_KEY_BYTES];
    let mut prev_global_len = 0_usize;
    let mut has_prev_global = false;
    let mut key_buf = [0_u8; MAXIMUM_KEY_BYTES];
    let mut prev_phones = [0_u8; MAXIMUM_PHONE_LEN];

    for (bi, pair) in offsets.windows(2).enumerate() {
        let block = &data[blocks_start + pair[0]..blocks_start + pair[1]];
        let count = (entry_count - bi * block_size).min(block_size);
        let mut cursor = 0_usize;
        let mut key_len = 0_usize;
        let mut prev_phones_len = 0_usize;

        for j in 0..count {
            if j == 0 {
                let len = usize::from(*block.get(cursor).ok_or_else(|| {
                    FrontendFormatError::new("packed lexicon block key is truncated")
                })?);
                cursor += 1;
                if len == 0 {
                    return Err(FrontendFormatError::new("packed lexicon anchor key is empty"));
                }
                let slice = block.get(cursor..cursor + len).ok_or_else(|| {
                    FrontendFormatError::new("packed lexicon block anchor key is truncated")
                })?;
                cursor += len;
                key_buf[..len].copy_from_slice(slice);
                key_len = len;
            } else {
                let hdr = *block.get(cursor).ok_or_else(|| {
                    FrontendFormatError::new("packed lexicon front-coded key header is truncated")
                })?;
                cursor += 1;
                let (lcp, suf) = if hdr == KEY_ESCAPE {
                    let lcp = usize::from(*block.get(cursor).ok_or_else(|| {
                        FrontendFormatError::new("packed lexicon escaped key lcp is truncated")
                    })?);
                    let suf = usize::from(*block.get(cursor + 1).ok_or_else(|| {
                        FrontendFormatError::new("packed lexicon escaped key suf is truncated")
                    })?);
                    cursor += 2;
                    (lcp, suf)
                } else {
                    (usize::from(hdr >> 4), usize::from(hdr & 0x0F))
                };
                if lcp > key_len || lcp + suf == 0 || lcp + suf > MAXIMUM_KEY_BYTES {
                    return Err(FrontendFormatError::new(
                        "packed lexicon front-coded key lengths are out of bounds",
                    ));
                }
                let slice = block.get(cursor..cursor + suf).ok_or_else(|| {
                    FrontendFormatError::new("packed lexicon key suffix is truncated")
                })?;
                cursor += suf;
                key_buf[lcp..lcp + suf].copy_from_slice(slice);
                key_len = lcp + suf;
            }

            let cur_key = &key_buf[..key_len];
            if str::from_utf8(cur_key).is_err() {
                return Err(FrontendFormatError::new("packed lexicon key is not valid UTF-8"));
            }
            if has_prev_global && &prev_global_key[..prev_global_len] >= cur_key {
                return Err(FrontendFormatError::new(
                    "packed lexicon keys are not strictly ordered",
                ));
            }
            prev_global_key[..key_len].copy_from_slice(cur_key);
            prev_global_len = key_len;
            has_prev_global = true;

            // Validate value payload
            let tag = *block.get(cursor).ok_or_else(|| {
                FrontendFormatError::new("packed lexicon value header is truncated")
            })?;
            cursor += 1;
            if (tag & VAL_MAP_FLAG) == 0 {
                let (vlcp, vsuf) = if tag == VAL_STRING_ESCAPE {
                    let vlcp = usize::from(*block.get(cursor).ok_or_else(|| {
                        FrontendFormatError::new("packed lexicon escaped value lcp is truncated")
                    })?);
                    let vsuf = usize::from(*block.get(cursor + 1).ok_or_else(|| {
                        FrontendFormatError::new("packed lexicon escaped value suf is truncated")
                    })?);
                    cursor += 2;
                    (vlcp, vsuf)
                } else {
                    (usize::from((tag >> 4) & 0x07), usize::from(tag & 0x0F))
                };
                if vlcp > prev_phones_len || vlcp + vsuf > MAXIMUM_PHONE_LEN {
                    return Err(FrontendFormatError::new(
                        "packed lexicon front-coded value prefix exceeds bounds",
                    ));
                }
                let n_bytes = packed6_bytes(vsuf);
                let packed = block.get(cursor..cursor + n_bytes).ok_or_else(|| {
                    FrontendFormatError::new("packed lexicon phone payload is truncated")
                })?;
                cursor += n_bytes;
                validate_and_unpack6(
                    packed,
                    vsuf,
                    phone_count,
                    &mut prev_phones[vlcp..vlcp + vsuf],
                )?;
                prev_phones_len = vlcp + vsuf;
            } else {
                let opt_count = usize::from(tag & !VAL_MAP_FLAG);
                if opt_count == 0 {
                    return Err(FrontendFormatError::new(
                        "packed lexicon map entry has zero options",
                    ));
                }
                let mut seen_pos = 0_u128;
                let mut next_default_len = 0_usize;
                let mut next_default = [0_u8; MAXIMUM_PHONE_LEN];
                for _ in 0..opt_count {
                    let pos_id = *block.get(cursor).ok_or_else(|| {
                        FrontendFormatError::new("packed lexicon map option POS ID is truncated")
                    })?;
                    let opt_len = *block.get(cursor + 1).ok_or_else(|| {
                        FrontendFormatError::new("packed lexicon map option length is truncated")
                    })?;
                    cursor += 2;
                    if usize::from(pos_id) >= pos_count {
                        return Err(FrontendFormatError::new(
                            "packed lexicon map option POS ID out of range",
                        ));
                    }
                    let bit = 1_u128 << pos_id;
                    if seen_pos & bit != 0 {
                        return Err(FrontendFormatError::new(
                            "packed lexicon map entry has duplicate POS ID",
                        ));
                    }
                    seen_pos |= bit;
                    if opt_len != MAP_NULL_LEN {
                        let n_phones = usize::from(opt_len);
                        let n_bytes = packed6_bytes(n_phones);
                        let packed = block.get(cursor..cursor + n_bytes).ok_or_else(|| {
                            FrontendFormatError::new(
                                "packed lexicon map option payload is truncated",
                            )
                        })?;
                        cursor += n_bytes;
                        let mut tmp = [0_u8; MAXIMUM_PHONE_LEN];
                        validate_and_unpack6(packed, n_phones, phone_count, &mut tmp[..n_phones])?;
                        if default_pos_id == Some(pos_id) {
                            next_default[..n_phones].copy_from_slice(&tmp[..n_phones]);
                            next_default_len = n_phones;
                        }
                    }
                }
                prev_phones[..next_default_len].copy_from_slice(&next_default[..next_default_len]);
                prev_phones_len = next_default_len;
            }
        }
        if cursor != block.len() {
            return Err(FrontendFormatError::new(
                "packed lexicon block has trailing bytes",
            ));
        }
    }

    Ok(ValidatedMeta {
        entry_count,
        block_size,
        block_count,
        phone_alphabet: phone_alphabet.into_boxed_slice(),
        pos_tags: pos_tags.into_boxed_slice(),
        default_pos_id,
        index_start,
        blocks_start,
    })
}

#[inline]
const fn packed6_bytes(n_phones: usize) -> usize {
    (n_phones * 6).div_ceil(8)
}

fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let limit = a.len().min(b.len());
    let mut i = 0_usize;
    while i < limit && a[i] == b[i] {
        i += 1;
    }
    i
}

fn encode_chars_to_ids(s: &str, phone_map: &BTreeMap<char, u8>, dst: &mut [u8]) -> usize {
    let mut n = 0_usize;
    for ch in s.chars() {
        dst[n] = phone_map[&ch];
        n += 1;
    }
    n
}

fn pack6_into(ids: &[u8], out: &mut Vec<u8>) {
    let mut bit_buf = 0_u32;
    let mut bit_len = 0_u32;
    for &id in ids {
        bit_buf |= u32::from(id & 0x3F) << bit_len;
        bit_len += 6;
        while bit_len >= 8 {
            #[allow(clippy::cast_possible_truncation)]
            out.push((bit_buf & 0xFF) as u8);
            bit_buf >>= 8;
            bit_len -= 8;
        }
    }
    if bit_len > 0 {
        #[allow(clippy::cast_possible_truncation)]
        out.push((bit_buf & 0xFF) as u8);
    }
}

fn unpack6(packed: &[u8], count: usize, dst: &mut [u8]) {
    let mut bit_buf = 0_u32;
    let mut bit_len = 0_u32;
    let mut src_idx = 0_usize;
    for slot in dst.iter_mut().take(count) {
        while bit_len < 6 {
            bit_buf |= u32::from(packed[src_idx]) << bit_len;
            src_idx += 1;
            bit_len += 8;
        }
        #[allow(clippy::cast_possible_truncation)]
        {
            *slot = (bit_buf & 0x3F) as u8;
        }
        bit_buf >>= 6;
        bit_len -= 6;
    }
}

fn validate_and_unpack6(
    packed: &[u8],
    count: usize,
    phone_count: usize,
    dst: &mut [u8],
) -> Result<(), FrontendFormatError> {
    let mut bit_buf = 0_u32;
    let mut bit_len = 0_u32;
    let mut src_idx = 0_usize;
    for slot in dst.iter_mut().take(count) {
        while bit_len < 6 {
            bit_buf |= u32::from(packed[src_idx]) << bit_len;
            src_idx += 1;
            bit_len += 8;
        }
        #[allow(clippy::cast_possible_truncation)]
        let id = (bit_buf & 0x3F) as u8;
        if usize::from(id) >= phone_count {
            return Err(FrontendFormatError::new(
                "packed lexicon 6-bit phone ID exceeds alphabet",
            ));
        }
        *slot = id;
        bit_buf >>= 6;
        bit_len -= 6;
    }
    if src_idx != packed.len() || bit_buf != 0 {
        return Err(FrontendFormatError::new(
            "packed lexicon 6-bit payload has non-zero padding bits",
        ));
    }
    Ok(())
}

#[inline]
fn decode_block_key(
    block: &[u8],
    mut pos: usize,
    is_first: bool,
    key_buf: &mut [u8; MAXIMUM_KEY_BYTES],
    key_len: &mut usize,
) -> usize {
    if is_first {
        let len = usize::from(block[pos]);
        pos += 1;
        key_buf[..len].copy_from_slice(&block[pos..pos + len]);
        *key_len = len;
        pos + len
    } else {
        let hdr = block[pos];
        pos += 1;
        let (lcp, suf) = if hdr == KEY_ESCAPE {
            let lcp = usize::from(block[pos]);
            let suf = usize::from(block[pos + 1]);
            pos += 2;
            (lcp, suf)
        } else {
            (usize::from(hdr >> 4), usize::from(hdr & 0x0F))
        };
        key_buf[lcp..lcp + suf].copy_from_slice(&block[pos..pos + suf]);
        *key_len = lcp + suf;
        pos + suf
    }
}

#[inline]
fn decode_string_phones(
    block: &[u8],
    mut pos: usize,
    prev_phones: &mut [u8; MAXIMUM_PHONE_LEN],
    prev_phones_len: &mut usize,
) -> usize {
    let tag = block[pos];
    pos += 1;
    let (vlcp, vsuf) = if tag == VAL_STRING_ESCAPE {
        let vlcp = usize::from(block[pos]);
        let vsuf = usize::from(block[pos + 1]);
        pos += 2;
        (vlcp, vsuf)
    } else {
        (usize::from((tag >> 4) & 0x07), usize::from(tag & 0x0F))
    };
    let n_bytes = packed6_bytes(vsuf);
    unpack6(
        &block[pos..pos + n_bytes],
        vsuf,
        &mut prev_phones[vlcp..vlcp + vsuf],
    );
    *prev_phones_len = vlcp + vsuf;
    pos + n_bytes
}

#[inline]
fn skip_block_value(block: &[u8], mut pos: usize) -> usize {
    let tag = block[pos];
    pos += 1;
    if (tag & VAL_MAP_FLAG) == 0 {
        let vsuf = if tag == VAL_STRING_ESCAPE {
            let s = usize::from(block[pos + 1]);
            pos += 2;
            s
        } else {
            usize::from(tag & 0x0F)
        };
        pos + packed6_bytes(vsuf)
    } else {
        let opt_count = usize::from(tag & !VAL_MAP_FLAG);
        skip_map_options(block, pos, opt_count)
    }
}

#[inline]
fn skip_map_options(block: &[u8], mut pos: usize, opt_count: usize) -> usize {
    for _ in 0..opt_count {
        let opt_len = block[pos + 1];
        pos += 2;
        if opt_len != MAP_NULL_LEN {
            pos += packed6_bytes(usize::from(opt_len));
        }
    }
    pos
}

#[inline]
fn update_prev_phones_from_map(
    block: &[u8],
    mut pos: usize,
    opt_count: usize,
    default_pos_id: Option<u8>,
    prev_phones: &mut [u8; MAXIMUM_PHONE_LEN],
    prev_phones_len: &mut usize,
) -> usize {
    *prev_phones_len = 0;
    for _ in 0..opt_count {
        let pos_id = block[pos];
        let opt_len = block[pos + 1];
        pos += 2;
        if opt_len != MAP_NULL_LEN {
            let n_phones = usize::from(opt_len);
            let n_bytes = packed6_bytes(n_phones);
            if default_pos_id == Some(pos_id) {
                unpack6(
                    &block[pos..pos + n_bytes],
                    n_phones,
                    &mut prev_phones[..n_phones],
                );
                *prev_phones_len = n_phones;
            }
            pos += n_bytes;
        }
    }
    pos
}

fn read_u16(data: &[u8], position: usize) -> Result<u16, FrontendFormatError> {
    let bytes = data
        .get(position..position + size_of::<u16>())
        .ok_or_else(|| FrontendFormatError::new("packed lexicon header is truncated"))?;
    Ok(u16::from_le_bytes(
        bytes.try_into().expect("u16 field has fixed width"),
    ))
}

fn read_u32(data: &[u8], position: usize) -> Result<u32, FrontendFormatError> {
    let bytes = data
        .get(position..position + size_of::<u32>())
        .ok_or_else(|| FrontendFormatError::new("packed lexicon index is truncated"))?;
    Ok(u32::from_le_bytes(
        bytes.try_into().expect("u32 field has fixed width"),
    ))
}

#[cfg(test)]
mod tests {
    //! Verifies `GOSLEX2\0` encoding, validation, binary search, and acoustic phone symbol order.

    use std::collections::HashSet;

    use super::{
        DEFAULT_LEXICON_BLOCK_SIZE, LexiconEntryInput, LexiconValue, LexiconValueInput,
        PHONE_SYMBOLS, PackedLexicon, encode_lexicon_v2,
    };

    const SYMBOL_COUNT: usize = 179;

    /// Resolves unambiguous, contextual, null, and absent pronunciations across front-coded blocks.
    #[test]
    fn lexicon_looks_up_values_without_allocation() {
        let lexicon = lexicon_fixture();
        assert!(lexicon.contains_key("alpha"));
        assert!(lexicon.contains_key("alphabet"));
        assert!(lexicon.contains_key("record"));
        assert!(!lexicon.contains_key("missing"));
        assert!(!lexicon.contains_key(""));

        let Some(LexiconValue::String(alpha)) = lexicon.get("alpha") else {
            panic!("alpha must resolve to a string");
        };
        assert_eq!(alpha, "ˈælfə");

        let Some(LexiconValue::String(alphabet)) = lexicon.get("alphabet") else {
            panic!("alphabet must resolve to a string");
        };
        assert_eq!(alphabet, "ˈælfəbɛt");

        let Some(LexiconValue::Map(options)) = lexicon.get("record") else {
            panic!("record must have context options");
        };
        assert_eq!(
            options.get("NOUN").map(|v| v.as_deref().map(str::to_owned)),
            Some(Some("ɹˈɛkɚd".to_owned()))
        );
        assert_eq!(options.get("X"), Some(None));
        assert_eq!(options.get("ADJ"), None);
        assert!(lexicon.get("missing").is_none());
    }

    /// Keeps the acoustic embedding ABI and its deliberate apostrophe alias identical.
    #[test]
    fn phone_symbols_are_unique_and_complete() {
        let symbols = PHONE_SYMBOLS.chars().collect::<Vec<_>>();
        assert_eq!(symbols.len(), SYMBOL_COUNT);
        assert_eq!(
            symbols.iter().collect::<HashSet<_>>().len(),
            SYMBOL_COUNT - 1
        );
        assert_eq!(symbols[0], '_');
        assert_eq!(symbols[1], ';');
        assert_eq!(symbols[174], '\'');
        assert_eq!(symbols[176], '\'');
        assert_eq!(symbols[178], 'ᵊ');
    }

    /// Rejects lexicons whose binary-search order is ambiguous.
    #[test]
    fn lexicon_rejects_unsorted_keys() {
        let entries = vec![
            LexiconEntryInput {
                key: "record",
                value: LexiconValueInput::String("first"),
            },
            LexiconEntryInput {
                key: "alpha",
                value: LexiconValueInput::String("second"),
            },
        ];
        let error = encode_lexicon_v2(&entries, DEFAULT_LEXICON_BLOCK_SIZE)
            .expect_err("unsorted keys must be rejected");
        assert!(error.to_string().contains("strictly ordered"));
    }

    /// Verifies multi-block front-coding, escaped long prefixes, and corrupt padding rejection.
    #[test]
    fn lexicon_multi_block_round_trip_and_corruption_checks() {
        let long_key_a = "electroencephalographically";
        let long_key_b = "electroencephalographicallys";
        let entries = vec![
            LexiconEntryInput {
                key: "abandon",
                value: LexiconValueInput::String("əbˈændən"),
            },
            LexiconEntryInput {
                key: "abandoned",
                value: LexiconValueInput::String("əbˈændənd"),
            },
            LexiconEntryInput {
                key: "abandoning",
                value: LexiconValueInput::String("əbˈændənɪŋ"),
            },
            LexiconEntryInput {
                key: long_key_a,
                value: LexiconValueInput::String("ɪlˌɛktɹOɛnsˌɛfələɡɹˈæfɪkli"),
            },
            LexiconEntryInput {
                key: long_key_b,
                value: LexiconValueInput::String("ɪlˌɛktɹOɛnsˌɛfələɡɹˈæfɪkliz"),
            },
        ];
        // Force 2-entry blocks so block boundaries & escaped >15-byte LCP are both exercised.
        let encoded = encode_lexicon_v2(&entries, 2).expect("encode multi-block");
        let lex = PackedLexicon::new(encoded.clone()).expect("validate multi-block");
        assert_eq!(lex.len(), entries.len());
        for e in &entries {
            let LexiconValueInput::String(exp) = e.value else {
                unreachable!()
            };
            let Some(LexiconValue::String(got)) = lex.get(e.key) else {
                panic!("missing key {}", e.key);
            };
            assert_eq!(got, exp);
        }

        // Flip non-zero padding bits or truncate and ensure validation rejects it.
        let mut truncated = encoded.clone();
        truncated.pop();
        assert!(PackedLexicon::new(truncated).is_err());

        let mut bad_magic = encoded.clone();
        bad_magic[6] = b'1';
        assert!(PackedLexicon::new(bad_magic).is_err());

        // Encoder must reject duplicate POS tags inside one map entry.
        let dup_pos = vec![LexiconEntryInput {
            key: "read",
            value: LexiconValueInput::Map(vec![
                ("DEFAULT", Some("ɹˈid")),
                ("DEFAULT", Some("ɹˈɛd")),
            ]),
        }];
        assert!(encode_lexicon_v2(&dup_pos, 32).is_err());

        // Validator must reject unsorted phone or POS symbol tables.
        let map_entries = vec![LexiconEntryInput {
            key: "read",
            value: LexiconValueInput::Map(vec![
                ("DEFAULT", Some("ab")),
                ("VERB", Some("ba")),
            ]),
        }];
        let mut unsorted_phone = encode_lexicon_v2(&map_entries, 32).expect("encode map");
        // Header (16 bytes), then phone_alphabet: [1, b'a', 1, b'b']. Swap 'a' and 'b'.
        assert_eq!(&unsorted_phone[16..20], &[1, b'a', 1, b'b']);
        unsorted_phone[17] = b'b';
        unsorted_phone[19] = b'a';
        assert!(PackedLexicon::new(unsorted_phone).is_err());

        // Validator must reject duplicate POS IDs inside a crafted binary block.
        let mut dup_bin = encode_lexicon_v2(&map_entries, 32).expect("encode map");
        // Locate the map entry in the block: tag = 0x82, followed by (pos_id=0, len=2, 2B), (pos_id=1, len=2, 2B).
        let tag_pos = dup_bin
            .iter()
            .rposition(|&b| b == (super::VAL_MAP_FLAG | 2))
            .expect("find map tag");
        assert_eq!(dup_bin[tag_pos + 1], 0); // DEFAULT
        assert_eq!(dup_bin[tag_pos + 5], 1); // VERB
        dup_bin[tag_pos + 5] = 0; // Corrupt second option POS ID to duplicate DEFAULT
        assert!(PackedLexicon::new(dup_bin).is_err());
    }

    fn lexicon_fixture() -> PackedLexicon {
        let entries = vec![
            LexiconEntryInput {
                key: "alpha",
                value: LexiconValueInput::String("ˈælfə"),
            },
            LexiconEntryInput {
                key: "alphabet",
                value: LexiconValueInput::String("ˈælfəbɛt"),
            },
            LexiconEntryInput {
                key: "record",
                value: LexiconValueInput::Map(vec![
                    ("DEFAULT", Some("ɹˈɛkɚd")),
                    ("NOUN", Some("ɹˈɛkɚd")),
                    ("VERB", Some("ɹᵻkˈoɹd")),
                    ("X", None),
                ]),
            },
        ];
        let encoded =
            encode_lexicon_v2(&entries, DEFAULT_LEXICON_BLOCK_SIZE).expect("encode fixture");
        PackedLexicon::new(encoded).expect("lexicon fixture must validate")
    }
}
