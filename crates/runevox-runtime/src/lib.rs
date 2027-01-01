//! Executes the `RuneVox` English text-to-phoneme frontend, G2P v2 transducer, phrase splitter,
//! and Sonic rate/pitch processor.

#![forbid(unsafe_code)]

mod dynamic_matrix;
mod english;
mod english_numbers;
mod g2p;
mod g2p_v2;
mod phrase_split;
mod sonic;
mod text_frontend;

pub use english::{
    AlignedPhonemization, EnglishFrontend, EnglishFrontendError, EnglishG2pFallback,
    EnglishPhonemization, EnglishPhonemizationTrace, EnglishResolvedToken, EnglishTokenTrace,
    G2pCache, SlashDateOrder, WordByteAnchor,
};
pub use g2p::{G2pError, GraphemeToPhoneme};
pub use phrase_split::{
    MAX_CONTINUATION_PHRASE_UTF16, MAX_FIRST_PHRASE_UTF16, MarkdownLinkMap, PhraseBoundary,
    PhraseSpan, mini_phrases, sentence_spans, split_phrase_to_limit, streaming_phrase_spans,
    strip_markdown_links, strip_markdown_links_mapped, take_next_phrase_piece,
};
pub use sonic::{SonicError, SonicProcessor};
pub use text_frontend::{PhoneTokenizer, TextFrontend, TextFrontendError};
