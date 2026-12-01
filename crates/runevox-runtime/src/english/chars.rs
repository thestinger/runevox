//! Zero-dependency Unicode character folding, digit normalization, and emoji scanning.

/// Maximum combining marks kept per base scalar to bound Zalgo text.
pub(crate) const MAX_COMBINING_PER_BASE: usize = 2;

/// Reports whether one UTF-16 code unit matches Java's `Character.isWhitespace`.
#[must_use]
pub(crate) const fn is_java_whitespace(unit: u16) -> bool {
    matches!(
        unit,
        0x0009..=0x000D
            | 0x001C..=0x0020
            | 0x1680
            | 0x2000..=0x2006
            | 0x2008..=0x200A
            | 0x2028..=0x2029
            | 0x205F
            | 0x3000
    )
}

/// Reports whether a character is a zero-width, bidi, or variation-selector control to strip.
#[must_use]
pub(crate) const fn is_invisible_control(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x00AD
            | 0x034F
            | 0x061C
            | 0x180E
            | 0x200B..=0x200C
            | 0x200E..=0x200F
            | 0x202A..=0x202E
            | 0x2060..=0x2069
            | 0xFE00..=0xFE0F
            | 0xFEFF
            | 0xE0020..=0xE007F
    )
}

/// Reports whether a character is an emoji skin-tone modifier (`U+1F3FB..=U+1F3FF`).
#[must_use]
pub(crate) const fn is_skin_tone_modifier(c: char) -> bool {
    matches!(c as u32, 0x1F3FB..=0x1F3FF)
}

/// Reports whether a character is a common Unicode combining mark (`Mn` blocks).
#[must_use]
pub(crate) const fn is_combining_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE20..=0xFE2F
    )
}

/// Converts any Unicode decimal digit (`Nd`) to its numeric value `0..=9`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn unicode_decimal_digit(c: char) -> Option<u8> {
    const ZERO_BASES: [u32; 34] = [
        0x0660, // Arabic-Indic
        0x06F0, // Extended Arabic-Indic
        0x07C0, // NKo
        0x0966, // Devanagari
        0x09E6, // Bengali
        0x0A66, // Gurmukhi
        0x0AE6, // Gujarati
        0x0B66, // Oriya
        0x0BE6, // Tamil
        0x0C66, // Telugu
        0x0CE6, // Kannada
        0x0D66, // Malayalam
        0x0DE6, // Sinhala Lith
        0x0E50, // Thai
        0x0ED0, // Lao
        0x0F20, // Tibetan
        0x1040, // Myanmar
        0x1090, // Myanmar Shan
        0x17E0, // Khmer
        0x1810, // Mongolian
        0x1946, // Limbu
        0x19D0, // New Tai Lue
        0x1A80, // Tai Tham Hora
        0x1A90, // Tai Tham Tham
        0x1B50, // Balinese
        0x1BB0, // Sundanese
        0x1C40, // Lepcha
        0x1C50, // Ol Chiki
        0xA620, // Vai
        0xA8D0, // Saurashtra
        0xA900, // Kayah Li
        0xA9D0, // Javanese
        0xFF10, // Fullwidth
        0x1D7CE, // Mathematical Bold (followed by sans/mono handled below)
    ];
    let cp = c as u32;
    if cp >= b'0' as u32 && cp <= b'9' as u32 {
        return Some((cp - b'0' as u32) as u8);
    }
    let mut i = 0;
    while i < ZERO_BASES.len() {
        let base = ZERO_BASES[i];
        if cp >= base && cp < base + 10 {
            return Some((cp - base) as u8);
        }
        i += 1;
    }
    // Mathematical styled digits (5 contiguous blocks of 10 from U+1D7CE..=U+1D7FF)
    if cp >= 0x1D7CE && cp <= 0x1D7FF {
        return Some(((cp - 0x1D7CE) % 10) as u8);
    }
    None
}

/// Maps subscript ASCII digits (`₀`..=`₉`) to `'0'..='9'` (e.g. `H₂O` -> `H2O`).
#[must_use]
pub(crate) const fn subscript_digit(c: char) -> Option<char> {
    match c {
        '₀' => Some('0'),
        '₁' => Some('1'),
        '₂' => Some('2'),
        '₃' => Some('3'),
        '₄' => Some('4'),
        '₅' => Some('5'),
        '₆' => Some('6'),
        '₇' => Some('7'),
        '₈' => Some('8'),
        '₉' => Some('9'),
        _ => None,
    }
}

/// Maps superscript ASCII digits (`⁰`..=`⁹`) to their numeric value `0..=9`.
#[must_use]
pub(crate) const fn superscript_digit(c: char) -> Option<u8> {
    match c {
        '⁰' => Some(0),
        '¹' => Some(1),
        '²' => Some(2),
        '³' => Some(3),
        '⁴' => Some(4),
        '⁵' => Some(5),
        '⁶' => Some(6),
        '⁷' => Some(7),
        '⁸' => Some(8),
        '⁹' => Some(9),
        _ => None,
    }
}

/// Maps Unicode vulgar fractions to `(numerator, denominator)`.
#[must_use]
pub(crate) const fn vulgar_fraction(c: char) -> Option<(u32, u32)> {
    match c {
        '¼' => Some((1, 4)),
        '½' => Some((1, 2)),
        '¾' => Some((3, 4)),
        '⅐' => Some((1, 7)),
        '⅑' => Some((1, 9)),
        '⅒' => Some((1, 10)),
        '⅓' => Some((1, 3)),
        '⅔' => Some((2, 3)),
        '⅕' => Some((1, 5)),
        '⅖' => Some((2, 5)),
        '⅗' => Some((3, 5)),
        '⅘' => Some((4, 5)),
        '⅙' => Some((1, 6)),
        '⅚' => Some((5, 6)),
        '⅛' => Some((1, 8)),
        '⅜' => Some((3, 8)),
        '⅝' => Some((5, 8)),
        '⅞' => Some((7, 8)),
        _ => None,
    }
}

/// Maps a fullwidth ASCII character (`U+FF01..=U+FF5E`) to its ASCII equivalent.
#[must_use]
pub(crate) const fn fold_fullwidth(c: char) -> Option<char> {
    let cp = c as u32;
    if cp >= 0xFF01 && cp <= 0xFF5E {
        char::from_u32(cp - 0xFEE0)
    } else {
        None
    }
}

/// Folds accented Latin characters and common typographic ligatures to ASCII strings.
#[must_use]
pub(crate) const fn fold_latin_to_ascii(c: char) -> Option<&'static str> {
    match c {
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' | 'Ā' | 'Ă' | 'Ą' => Some("A"),
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => Some("a"),
        'Æ' => Some("AE"),
        'æ' => Some("ae"),
        'Ç' | 'Ć' | 'Ĉ' | 'Ċ' | 'Č' => Some("C"),
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => Some("c"),
        'Ð' | 'Ď' | 'Đ' => Some("D"),
        'ð' | 'ď' | 'đ' => Some("d"),
        'È' | 'É' | 'Ê' | 'Ë' | 'Ē' | 'Ĕ' | 'Ė' | 'Ę' | 'Ě' => Some("E"),
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' => Some("e"),
        'Ĝ' | 'Ğ' | 'Ġ' | 'Ģ' => Some("G"),
        'ĝ' | 'ğ' | 'ġ' | 'ģ' => Some("g"),
        'Ĥ' | 'Ħ' => Some("H"),
        'ĥ' | 'ħ' => Some("h"),
        'Ì' | 'Í' | 'Î' | 'Ï' | 'Ĩ' | 'Ī' | 'Ĭ' | 'Į' | 'İ' => Some("I"),
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' => Some("i"),
        'Ĳ' => Some("IJ"),
        'ĳ' => Some("ij"),
        'Ĵ' => Some("J"),
        'ĵ' => Some("j"),
        'Ķ' => Some("K"),
        'ķ' | 'ĸ' => Some("k"),
        'Ĺ' | 'Ļ' | 'Ľ' | 'Ŀ' | 'Ł' => Some("L"),
        'ĺ' | 'ļ' | 'ľ' | 'ŀ' | 'ł' => Some("l"),
        'Ñ' | 'Ń' | 'Ņ' | 'Ň' => Some("N"),
        'ñ' | 'ń' | 'ņ' | 'ň' | 'ŉ' => Some("n"),
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' | 'Ō' | 'Ŏ' | 'Ő' => Some("O"),
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' => Some("o"),
        'Œ' => Some("OE"),
        'œ' => Some("oe"),
        'Ŕ' | 'Ŗ' | 'Ř' => Some("R"),
        'ŕ' | 'ŗ' | 'ř' => Some("r"),
        'Ś' | 'Ŝ' | 'Ş' | 'Š' | 'Ș' => Some("S"),
        'ś' | 'ŝ' | 'ş' | 'š' | 'ș' | 'ſ' => Some("s"),
        'ß' => Some("ss"),
        'ẞ' => Some("SS"),
        'Ţ' | 'Ť' | 'Ŧ' | 'Ț' => Some("T"),
        'ţ' | 'ť' | 'ŧ' | 'ț' => Some("t"),
        'Þ' => Some("Th"),
        'þ' => Some("th"),
        'Ù' | 'Ú' | 'Û' | 'Ü' | 'Ũ' | 'Ū' | 'Ŭ' | 'Ů' | 'Ű' | 'Ų' => Some("U"),
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' => Some("u"),
        'Ŵ' => Some("W"),
        'ŵ' => Some("w"),
        'Ý' | 'Ÿ' | 'Ŷ' => Some("Y"),
        'ý' | 'ÿ' | 'ŷ' => Some("y"),
        'Ź' | 'Ż' | 'Ž' => Some("Z"),
        'ź' | 'ż' | 'ž' => Some("z"),
        'ﬀ' => Some("ff"),
        'ﬁ' => Some("fi"),
        'ﬂ' => Some("fl"),
        'ﬃ' => Some("ffi"),
        'ﬄ' => Some("ffl"),
        'ﬅ' | 'ﬆ' => Some("st"),
        _ => None,
    }
}

/// Reports whether a character is a Greek script letter (Greek and Coptic or Greek Extended,
/// excluding the Latin-script micro sign `µ`).
#[must_use]
pub(crate) fn is_greek_letter(c: char) -> bool {
    matches!(c as u32, 0x0370..=0x03FF | 0x1F00..=0x1FFF) && c.is_alphabetic()
}

/// Reports whether `mark` on Greek letter `base` is a Greek monotonic or polytonic accent/diacritic
/// (as opposed to mathematical combining symbols such as vector arrows `U+20D7` or time-derivative
/// double-dots `U+0308` on non-`ι`/`υ` symbols like `θ̈`).
#[must_use]
pub(crate) const fn is_greek_prose_combining_mark(base: char, mark: char) -> bool {
    match mark as u32 {
        0x0300 | 0x0301 | 0x0313 | 0x0314 | 0x0342..=0x0345 => true,
        0x0308 => matches!(base, 'ι' | 'Ι' | 'υ' | 'Υ'),
        _ => false,
    }
}

/// Maps Greek letters to spoken English names.
#[must_use]
pub(crate) const fn greek_letter_name(c: char) -> Option<&'static str> {
    match c {
        'Α' | 'α' => Some("alpha"),
        'Β' | 'β' => Some("beta"),
        'Γ' | 'γ' => Some("gamma"),
        'Δ' | 'δ' => Some("delta"),
        'Ε' | 'ε' => Some("epsilon"),
        'Ζ' | 'ζ' => Some("zeta"),
        'Η' | 'η' => Some("eta"),
        'Θ' | 'θ' => Some("theta"),
        'Ι' | 'ι' => Some("iota"),
        'Κ' | 'κ' => Some("kappa"),
        'Λ' | 'λ' => Some("lambda"),
        'Μ' | 'μ' | 'µ' => Some("mu"),
        'Ν' | 'ν' => Some("nu"),
        'Ξ' | 'ξ' => Some("xi"),
        'Ο' | 'ο' => Some("omicron"),
        'Π' | 'π' => Some("pi"),
        'Ρ' | 'ρ' => Some("rho"),
        'Σ' | 'σ' | 'ς' => Some("sigma"),
        'Τ' | 'τ' => Some("tau"),
        'Υ' | 'υ' => Some("upsilon"),
        'Φ' | 'φ' => Some("phi"),
        'Χ' | 'χ' => Some("chi"),
        'Ψ' | 'ψ' => Some("psi"),
        'Ω' | 'ω' => Some("omega"),
        _ => None,
    }
}

/// Reports whether a character is a regional indicator (`🇦`..=`🇿`).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub(crate) const fn regional_indicator_letter(c: char) -> Option<char> {
    let cp = c as u32;
    if cp >= 0x1F1E6 && cp <= 0x1F1FF {
        let offset = (cp - 0x1F1E6) as u8;
        Some((b'A' + offset) as char)
    } else {
        None
    }
}

/// Reports whether a scalar falls inside common Unicode emoji/pictograph ranges.
#[must_use]
pub(crate) const fn is_emoji_base(c: char) -> bool {
    matches!(
        c as u32,
        0x231A..=0x231B
            | 0x23E9..=0x23F3
            | 0x23F8..=0x23FA
            | 0x2600..=0x27BF
            | 0x2B50..=0x2B55
            | 0x1F000..=0x1FAFF
    )
}

/// Curated spoken names for common Android / `TalkBack` / messaging emoji.
#[must_use]
#[allow(clippy::too_many_lines)]
pub(crate) const fn emoji_name(c: char) -> Option<&'static str> {
    match c {
        '😀' => Some("grinning face"),
        '😃' | '😄' | '😁' => Some("smiling face"),
        '😅' => Some("grinning face with sweat"),
        '😂' | '🤣' => Some("face with tears of joy"),
        '🙂' | '😊' => Some("slightly smiling face"),
        '😉' => Some("winking face"),
        '😍' => Some("heart eyes"),
        '😘' => Some("blowing a kiss"),
        '😎' => Some("smiling face with sunglasses"),
        '🤔' => Some("thinking face"),
        '😐' | '😑' => Some("neutral face"),
        '🙄' => Some("rolling eyes"),
        '😔' | '😞' | '😟' => Some("sad face"),
        '😢' | '😭' => Some("crying face"),
        '😤' | '😠' | '😡' => Some("angry face"),
        '😱' | '😨' => Some("shocked face"),
        '😴' => Some("sleeping face"),
        '🤯' => Some("exploding head"),
        '🥳' => Some("partying face"),
        '🙏' => Some("folded hands"),
        '👍' => Some("thumbs up"),
        '👎' => Some("thumbs down"),
        '👏' => Some("clapping hands"),
        '🙌' => Some("raising hands"),
        '👋' => Some("waving hand"),
        '🤝' => Some("handshake"),
        '💪' => Some("flexed biceps"),
        '❤' | '♥' | '💙' | '💚' | '💛' | '💜' | '🖤' | '🤍' | '🧡' | '🩷' | '♡' => {
            Some("heart")
        }
        '💔' => Some("broken heart"),
        '🔥' => Some("fire"),
        '✨' => Some("sparkles"),
        '⭐' | '🌟' => Some("star"),
        '🎉' | '🎊' => Some("party popper"),
        '💯' => Some("one hundred"),
        '✅' | '✔' | '☑' => Some("check mark"),
        '❌' | '✖' | '❎' => Some("cross mark"),
        '⚠' => Some("warning"),
        '🚫' | '⛔' => Some("prohibited"),
        '❗' | '❕' => Some("exclamation mark"),
        '❓' | '❔' => Some("question mark"),
        'ℹ' => Some("information"),
        '🔒' | '🔐' => Some("locked"),
        '🔓' => Some("unlocked"),
        '🔑' | '🗝' => Some("key"),
        '🛡' => Some("shield"),
        '🔋' => Some("battery"),
        '🪫' => Some("low battery"),
        '🔌' => Some("electric plug"),
        '⚡' => Some("high voltage"),
        '📶' => Some("signal"),
        '📡' => Some("satellite"),
        '📱' => Some("mobile phone"),
        '💻' => Some("laptop"),
        '🖥' => Some("desktop computer"),
        '⌨' => Some("keyboard"),
        '📞' | '☎' => Some("telephone"),
        '📧' | '✉' | '📩' => Some("email"),
        '💬' => Some("speech balloon"),
        '🔔' => Some("bell"),
        '🔕' => Some("muted bell"),
        '🔊' => Some("speaker high volume"),
        '🔉' => Some("speaker medium volume"),
        '🔈' => Some("speaker low volume"),
        '🔇' => Some("muted speaker"),
        '🎤' => Some("microphone"),
        '🎧' => Some("headphones"),
        '📷' | '📸' => Some("camera"),
        '🎥' | '📹' => Some("video camera"),
        '🎵' | '🎶' => Some("musical note"),
        '▶' => Some("play"),
        '⏸' => Some("pause"),
        '⏹' => Some("stop"),
        '⏪' => Some("rewind"),
        '⏩' => Some("fast forward"),
        '🔍' | '🔎' => Some("search"),
        '⚙' => Some("settings"),
        '🔧' | '🔨' => Some("tool"),
        '🗑' => Some("trash"),
        '📁' | '📂' => Some("folder"),
        '📄' | '📃' => Some("document"),
        '📎' => Some("paperclip"),
        '📌' | '📍' => Some("pin"),
        '🔗' => Some("link"),
        '📅' | '📆' => Some("calendar"),
        '⏰' | '⏱' | '⏲' => Some("alarm clock"),
        '⌚' | '🕒' => Some("clock"),
        '🏠' | '🏡' => Some("home"),
        '🗺' | '🧭' => Some("map"),
        '🚗' => Some("car"),
        '✈' => Some("airplane"),
        '☀' => Some("sun"),
        '☁' => Some("cloud"),
        '🌧' => Some("rain"),
        '❄' => Some("snowflake"),
        '🌙' => Some("moon"),
        '🦀' => Some("crab"),
        _ => None,
    }
}
