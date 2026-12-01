//! Runs the packed pronunciation dictionary and acoustic phone-ID stages.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use runevox_model::text_frontend::{PHONE_SYMBOLS, PackedLexicon};

/// Owns the native pronunciation dictionary and acoustic phone-ID encoder.
pub struct TextFrontend {
    lexicon: PackedLexicon,
    phone_tokenizer: PhoneTokenizer,
}

impl TextFrontend {
    /// Loads a packed pronunciation dictionary (`GOSLEX2\0`).
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid packed pronunciation dictionary.
    pub fn from_lexicon_bytes(encoded: &[u8]) -> Result<Self, TextFrontendError> {
        Self::from_owned_lexicon_bytes(encoded.to_vec())
    }

    /// Loads an owned packed pronunciation dictionary (`GOSLEX2\0`) without copying.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid packed pronunciation dictionary.
    pub fn from_owned_lexicon_bytes(encoded: Vec<u8>) -> Result<Self, TextFrontendError> {
        Ok(Self {
            lexicon: PackedLexicon::new(encoded).map_err(TextFrontendError::from_error)?,
            phone_tokenizer: PhoneTokenizer::new(),
        })
    }

    /// Returns the validated pronunciation lexicon.
    #[must_use]
    pub const fn lexicon(&self) -> &PackedLexicon {
        &self.lexicon
    }

    /// Encodes known phoneme characters to unpadded acoustic-model IDs.
    #[must_use]
    pub fn encode_phone_ids(&self, phonemes: &str) -> Vec<i64> {
        self.phone_tokenizer.encode(phonemes)
    }

    /// Replaces a reusable buffer with known acoustic-model phone IDs.
    pub fn encode_phone_ids_into(&self, phonemes: &str, phone_ids: &mut Vec<i64>) {
        self.phone_tokenizer.encode_into(phonemes, phone_ids);
    }
}

/// Zero-allocation fixed phoneme-character to embedding-ID mapper matching `PHONE_SYMBOLS`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PhoneTokenizer;

impl PhoneTokenizer {
    /// Creates the accepted mapping (preserving the later duplicate apostrophe ID 176).
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Looks up the exact acoustic embedding ID for one character in `PHONE_SYMBOLS`.
    #[must_use]
    pub fn symbol_id(symbol: char) -> Option<i64> {
        // Scan all symbols so duplicate `'` resolves to the later ID (176), matching the HashMap overwrite.
        let mut found = None;
        for (idx, ch) in PHONE_SYMBOLS.chars().enumerate() {
            if ch == symbol {
                found = i64::try_from(idx).ok();
            }
        }
        found
    }

    /// Encodes known symbols and skips unknown characters.
    #[must_use]
    pub fn encode(&self, phonemes: &str) -> Vec<i64> {
        let mut phone_ids = Vec::with_capacity(phonemes.chars().count());
        self.encode_into(phonemes, &mut phone_ids);
        phone_ids
    }

    /// Replaces a reusable buffer with known symbol IDs.
    pub fn encode_into(&self, phonemes: &str, phone_ids: &mut Vec<i64>) {
        phone_ids.clear();
        phone_ids.extend(phonemes.chars().filter_map(Self::symbol_id));
    }
}

/// Reports invalid frontend assets or inference state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TextFrontendError(String);

impl TextFrontendError {
    fn from_error(error: impl Display) -> Self {
        Self(error.to_string())
    }
}

impl Display for TextFrontendError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for TextFrontendError {}

#[cfg(test)]
mod tests {
    use super::{PhoneTokenizer, TextFrontend};

    #[test]
    fn encodes_phone_ids_preserving_duplicate_apostrophe() {
        let tok = PhoneTokenizer::new();
        assert_eq!(tok.encode(" "), [16]);
        assert_eq!(tok.encode("'"), [176]);
        assert_eq!(tok.encode("_"), [0]);
    }

    #[test]
    fn from_lexicon_bytes_rejects_empty() {
        assert!(TextFrontend::from_lexicon_bytes(&[]).is_err());
    }
}
