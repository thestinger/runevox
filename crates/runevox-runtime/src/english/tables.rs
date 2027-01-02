//! Static lookup tables for semiotic normalization, units, acronyms, brands, and abbreviations.

/// Known URL top-level domains and whether they are spoken as a word (`false`) or spelled (`true`).
pub(crate) fn tld_spell_mode(tld_lower: &str) -> Option<bool> {
    match tld_lower {
        "com" | "org" | "net" | "gov" | "mil" | "int" | "dev" | "app" | "web" | "info" | "biz"
        | "pro" | "name" | "page" | "site" | "blog" | "news" | "tech" | "cloud" | "store"
        | "shop" | "chat" | "mail" | "wiki" | "open" | "link" | "live" | "local" | "onion" => {
            Some(false)
        }
        "edu" | "io" | "ai" | "co" | "me" | "tv" | "gg" | "fm" | "am" | "pm" | "sh" | "so"
        | "to" | "cc" | "ly" | "im" | "in" | "is" | "it" | "us" | "uk" | "ca" | "de" | "fr"
        | "es" | "nl" | "se" | "no" | "fi" | "dk" | "ch" | "at" | "be" | "pl" | "cz" | "jp"
        | "kr" | "cn" | "tw" | "hk" | "sg" | "au" | "nz" | "br" | "mx" | "ar" | "za" | "ie"
        | "pt" | "gr" | "tr" | "ru" | "ua" | "eu" | "xyz" | "pdf" => Some(true),
        _ => None,
    }
}

/// Known file extensions (spelled out after `"dot"` unless naturally a word).
pub(crate) fn file_extension_spell_mode(ext_lower: &str) -> Option<bool> {
    match ext_lower {
        "apk" | "pdf" | "png" | "jpg" | "svg" | "mp3" | "mp4" | "mkv" | "mov" | "avi" | "gz"
        | "xz" | "bz2" | "xml" | "yml" | "html" | "htm" | "css" | "js" | "ts" | "jsx" | "tsx"
        | "rs" | "py" | "kt" | "kts" | "c" | "h" | "cpp" | "hpp" | "go" | "rb" | "php" | "sh"
        | "md" | "txt" | "csv" | "tsv" | "so" | "dll" | "exe" | "dmg" | "img" | "db" | "sql"
        | "cfg" | "ini" | "env" | "pem" | "crt" | "key" | "gpg" | "asc" | "sig" | "dex"
        | "aab" | "jar" | "aar" => Some(true),
        "zip" | "tar" | "wav" | "ogg" | "flac" | "webp" | "gif" | "jpeg" | "json" | "yaml"
        | "toml" | "java" | "log" | "bin" | "iso" | "conf" | "lock" | "runevox" | "tensors" => {
            Some(false)
        }
        _ => None,
    }
}

/// Measurement units expanded after a numeric quantity: `(singular, plural)`.
///
/// Single-letter ambiguous units (`in`, `m`, `s`, `a`, `l`) are intentionally omitted here or
/// gated by attached-only rules so prose like `"in 2026"` or `"Exhibit 133 A"` is never corrupted.
pub(crate) fn unit_words(unit: &str, attached: bool) -> Option<(&'static str, &'static str)> {
    match unit {
        "B" if attached => Some(("byte", "bytes")),
        "KB" | "kB" => Some(("kilobyte", "kilobytes")),
        "MB" => Some(("megabyte", "megabytes")),
        "GB" => Some(("gigabyte", "gigabytes")),
        "TB" => Some(("terabyte", "terabytes")),
        "PB" => Some(("petabyte", "petabytes")),
        "KiB" => Some(("kibibyte", "kibibytes")),
        "MiB" => Some(("mebibyte", "mebibytes")),
        "GiB" => Some(("gibibyte", "gibibytes")),
        "TiB" => Some(("tebibyte", "tebibytes")),
        "bps" => Some(("bit per second", "bits per second")),
        "kbps" | "Kbps" => Some(("kilobit per second", "kilobits per second")),
        "Mbps" => Some(("megabit per second", "megabits per second")),
        "Gbps" => Some(("gigabit per second", "gigabits per second")),
        "KB/s" | "kB/s" => Some(("kilobyte per second", "kilobytes per second")),
        "MB/s" => Some(("megabyte per second", "megabytes per second")),
        "GB/s" => Some(("gigabyte per second", "gigabytes per second")),
        "Hz" => Some(("hertz", "hertz")),
        "kHz" => Some(("kilohertz", "kilohertz")),
        "MHz" => Some(("megahertz", "megahertz")),
        "GHz" => Some(("gigahertz", "gigahertz")),
        "ns" => Some(("nanosecond", "nanoseconds")),
        "us" | "µs" | "μs" => Some(("microsecond", "microseconds")),
        "ms" => Some(("millisecond", "milliseconds")),
        "sec" | "secs" => Some(("second", "seconds")),
        "min" | "mins" => Some(("minute", "minutes")),
        "hr" | "hrs" => Some(("hour", "hours")),
        "h" if attached => Some(("hour", "hours")),
        "s" if attached => Some(("second", "seconds")),
        "nm" => Some(("nanometer", "nanometers")),
        "mm" => Some(("millimeter", "millimeters")),
        "cm" => Some(("centimeter", "centimeters")),
        "km" => Some(("kilometer", "kilometers")),
        "m" if attached => Some(("meter", "meters")),
        "mi" => Some(("mile", "miles")),
        "ft" => Some(("foot", "feet")),
        "yd" | "yds" => Some(("yard", "yards")),
        "mg" => Some(("milligram", "milligrams")),
        "kg" => Some(("kilogram", "kilograms")),
        "g" if attached => Some(("gram", "grams")),
        "lb" | "lbs" => Some(("pound", "pounds")),
        "oz" => Some(("ounce", "ounces")),
        "mL" | "ml" => Some(("milliliter", "milliliters")),
        "L" if attached => Some(("liter", "liters")),
        "tsp" => Some(("teaspoon", "teaspoons")),
        "tbsp" | "Tbsp" => Some(("tablespoon", "tablespoons")),
        "km/h" | "kph" => Some(("kilometer per hour", "kilometers per hour")),
        "mph" => Some(("mile per hour", "miles per hour")),
        "m/s" => Some(("meter per second", "meters per second")),
        "fps" => Some(("frame per second", "frames per second")),
        "dpi" | "DPI" => Some(("dot per inch", "dots per inch")),
        "ppi" | "PPI" => Some(("pixel per inch", "pixels per inch")),
        "px" => Some(("pixel", "pixels")),
        "MP" => Some(("megapixel", "megapixels")),
        "mAh" => Some(("milliamp hour", "milliamp hours")),
        "Ah" => Some(("amp hour", "amp hours")),
        "Wh" => Some(("watt hour", "watt hours")),
        "kWh" => Some(("kilowatt hour", "kilowatt hours")),
        "mW" => Some(("milliwatt", "milliwatts")),
        "kW" => Some(("kilowatt", "kilowatts")),
        "W" if attached => Some(("watt", "watts")),
        "mV" => Some(("millivolt", "millivolts")),
        "V" if attached => Some(("volt", "volts")),
        "mA" => Some(("milliamp", "milliamps")),
        "°C" | "℃" => Some(("degree Celsius", "degrees Celsius")),
        "°F" | "℉" => Some(("degree Fahrenheit", "degrees Fahrenheit")),
        "°" => Some(("degree", "degrees")),
        _ => None,
    }
}

/// Currency metadata `(singular_major, plural_major, singular_minor, plural_minor)`.
pub(crate) fn currency_info(
    symbol: &str,
) -> Option<(&'static str, &'static str, &'static str, &'static str)> {
    match symbol {
        "$" | "USD" | "US$" | "C$" | "A$" => Some(("dollar", "dollars", "cent", "cents")),
        "£" | "GBP" => Some(("pound", "pounds", "penny", "pence")),
        "€" | "EUR" => Some(("euro", "euros", "cent", "cents")),
        "¥" | "JPY" => Some(("yen", "yen", "", "")),
        "₹" | "INR" => Some(("rupee", "rupees", "paisa", "paise")),
        _ => None,
    }
}

/// Month names indexed `1..=12`.
pub(crate) const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// Resolves an abbreviated or full English month name to its canonical full name.
pub(crate) fn month_expansion(word: &str, allow_abbrev: bool) -> Option<&'static str> {
    let stripped = word.strip_suffix('.').unwrap_or(word);
    // Require capitalization so lowercase verbs like `march 10 miles` or `may 2 people` are never dates.
    if !stripped.bytes().next().is_some_and(|b| b.is_ascii_uppercase()) {
        return None;
    }
    match stripped.to_ascii_lowercase().as_str() {
        "january" => Some("January"),
        "february" => Some("February"),
        "march" => Some("March"),
        "april" => Some("April"),
        "may" => Some("May"),
        "june" => Some("June"),
        "july" => Some("July"),
        "august" => Some("August"),
        "september" => Some("September"),
        "october" => Some("October"),
        "november" => Some("November"),
        "december" => Some("December"),
        "jan" if allow_abbrev => Some("January"),
        "feb" if allow_abbrev => Some("February"),
        "mar" if allow_abbrev => Some("March"),
        "apr" if allow_abbrev => Some("April"),
        "jun" if allow_abbrev => Some("June"),
        "jul" if allow_abbrev => Some("July"),
        "aug" if allow_abbrev => Some("August"),
        "sep" | "sept" if allow_abbrev => Some("September"),
        "oct" if allow_abbrev => Some("October"),
        "nov" if allow_abbrev => Some("November"),
        "dec" if allow_abbrev => Some("December"),
        _ => None,
    }
}

/// High-frequency acronyms always spoken letter-by-letter (even in shout mode).
#[allow(clippy::too_many_lines)]
pub(crate) fn is_spelled_acronym(upper: &str) -> bool {
    matches!(
        upper,
        "HTTPS"
            | "HTTP"
            | "FTP"
            | "SSH"
            | "TLS"
            | "SSL"
            | "DNS"
            | "VPN"
            | "USB"
            | "APK"
            | "API"
            | "SDK"
            | "CLI"
            | "GUI"
            | "UI"
            | "UX"
            | "CPU"
            | "GPU"
            | "SSD"
            | "HDD"
            | "NFC"
            | "GPS"
            | "LTE"
            | "WCDMA"
            | "TDSCDMA"
            | "HSDPA"
            | "HSUPA"
            | "HSPAP"
            | "ICCID"
            | "MSISDN"
            | "AVRCP"
            | "SMS"
            | "MMS"
            | "RCS"
            | "PDF"
            | "PNG"
            | "JPG"
            | "SVG"
            | "URL"
            | "URI"
            | "HTML"
            | "CSS"
            | "SQL"
            | "XML"
            | "UTF"
            | "UUID"
            | "SHA"
            | "RSA"
            | "AES"
            | "MFA"
            | "OTP"
            | "OEM"
            | "ADB"
            | "JNI"
            | "NDK"
            | "ABI"
            | "IPC"
            | "OS"
            | "ID"
            | "IP"
            | "TV"
            | "PC"
            | "CD"
            | "DVD"
            | "HD"
            | "HDR"
            | "LED"
            | "LCD"
            | "HDMI"
            | "UTC"
            | "GMT"
            | "PST"
            | "PDT"
            | "MST"
            | "MDT"
            | "CST"
            | "CDT"
            | "EST"
            | "EDT"
            | "CET"
            | "CEST"
            | "BST"
            | "IST"
            | "JST"
            | "FBI"
            | "CIA"
            | "NSA"
            | "BBC"
            | "CNN"
            | "EU"
            | "UK"
            | "UN"
            | "FAQ"
            | "CEO"
            | "ATM"
            | "PRS"
            | "FPCC"
            | "MVD"
            | "BBL"
            | "AI"
            | "IQ"
            | "OK"
            | "AOSP"
            | "TTS"
            | "GOS"
            | "GMS"
            | "CTS"
            | "IKE"
    )
}

/// Unambiguous lowercase CLI and technical acronyms spoken letter-by-letter.
///
/// Only called on all-lowercase tokens so Title-case proper names (`Uri`, `Abi`) are unaffected.
pub(crate) fn is_lowercase_spelled_acronym(lower: &str) -> bool {
    matches!(
        lower,
        "adb"
            | "ssh"
            | "tls"
            | "ssl"
            | "vpn"
            | "dns"
            | "apk"
            | "api"
            | "sdk"
            | "cli"
            | "gui"
            | "cpu"
            | "gpu"
            | "usb"
            | "nfc"
            | "gps"
            | "lte"
            | "sms"
            | "mms"
            | "rcs"
            | "url"
            | "uri"
            | "sha"
            | "rsa"
            | "aes"
            | "mfa"
            | "otp"
            | "oem"
            | "jni"
            | "ndk"
            | "abi"
            | "ipc"
            | "tts"
            | "aosp"
            | "gms"
            | "cts"
    )
}

/// One spoken piece of a case-sensitive mixed-case technical acronym.
#[derive(Clone, Copy)]
pub(crate) struct TechAcronymPart {
    pub(crate) text: &'static str,
    pub(crate) is_spell: bool,
    pub(crate) plural: bool,
    pub(crate) owned_ipa: Option<&'static str>,
}

const fn spell_part(text: &'static str, plural: bool) -> TechAcronymPart {
    TechAcronymPart {
        text,
        is_spell: true,
        plural,
        owned_ipa: None,
    }
}

const fn owned_part(text: &'static str, ipa: &'static str) -> TechAcronymPart {
    TechAcronymPart {
        text,
        is_spell: false,
        plural: false,
        owned_ipa: Some(ipa),
    }
}

/// Case-sensitive mixed-case technical acronyms (`SoC`, `DoH`, `DoT`, `VoLTE`, `VoWiFi`, `VoNR`).
pub(crate) fn mixed_case_tech_acronym(word: &str) -> Option<&'static [TechAcronymPart]> {
    const SOC: &[TechAcronymPart] = &[spell_part("SOC", false)];
    const SOCS: &[TechAcronymPart] = &[spell_part("SOC", true)];
    const DOH: &[TechAcronymPart] = &[spell_part("DOH", false)];
    const DOT: &[TechAcronymPart] = &[spell_part("DOT", false)];
    const EVDO: &[TechAcronymPart] = &[spell_part("EVDO", false)];
    const VOLTE: &[TechAcronymPart] = &[owned_part("Vo", "vˈO"), spell_part("LTE", false)];
    const VOWIFI: &[TechAcronymPart] = &[owned_part("Vo", "vˈO"), owned_part("Wi-Fi", "wˈIfˈI")];
    const VONR: &[TechAcronymPart] = &[owned_part("Vo", "vˈO"), spell_part("NR", false)];
    match word {
        "SoC" => Some(SOC),
        "SoCs" | "SoC's" => Some(SOCS),
        "DoH" => Some(DOH),
        "DoT" => Some(DOT),
        "EvDo" => Some(EVDO),
        "VoLTE" => Some(VOLTE),
        "VoWiFi" | "VoWi-Fi" => Some(VOWIFI),
        "VoNR" => Some(VONR),
        _ => None,
    }
}

/// Short vowelless English interjections/ordinals that should NOT be spelled letter-by-letter.
pub(crate) fn is_vowelless_interjection(lower: &str) -> bool {
    matches!(
        lower,
        "shh" | "hmm" | "hm" | "mm" | "brr" | "grr" | "tsk" | "psst" | "nth" | "pfft"
    )
}

/// Acronyms pronounced as ordinary words rather than spelled letter-by-letter.
pub(crate) fn is_word_acronym(upper: &str) -> bool {
    matches!(
        upper,
        "NASA"
            | "NATO"
            | "MAC"
            | "RAM"
            | "ROM"
            | "PIN"
            | "SIM"
            | "OLED"
            | "AMOLED"
            | "GIF"
            | "JPEG"
            | "JSON"
            | "YAML"
            | "ASCII"
            | "LASER"
            | "RADAR"
            | "SCUBA"
            | "WIFI"
            | "COVID"
            | "ARM"
            | "CAPTCHA"
            | "POSIX"
            | "ANSI"
    )
}

/// Short (2-3 letter) English words that should be read as words even in ALL-CAPS.
#[allow(clippy::too_many_lines)]
pub(crate) fn is_short_english_word(upper: &str) -> bool {
    matches!(
        upper,
        "LOW"
            | "NOW"
            | "NEW"
            | "OFF"
            | "ON"
            | "OUT"
            | "ALL"
            | "AND"
            | "THE"
            | "FOR"
            | "NOT"
            | "BUT"
            | "YOU"
            | "ARE"
            | "WAS"
            | "ONE"
            | "TWO"
            | "SIX"
            | "TEN"
            | "TOP"
            | "END"
            | "ADD"
            | "BIG"
            | "HOT"
            | "RED"
            | "OLD"
            | "BAD"
            | "RUN"
            | "SET"
            | "GET"
            | "GOT"
            | "PUT"
            | "USE"
            | "TRY"
            | "TAP"
            | "YES"
            | "NO"
            | "BUY"
            | "PAY"
            | "DAY"
            | "WAY"
            | "MAY"
            | "CAN"
            | "HAS"
            | "HAD"
            | "DID"
            | "HOW"
            | "WHY"
            | "WHO"
            | "ANY"
            | "OUR"
            | "HIS"
            | "HER"
            | "ITS"
            | "TOO"
            | "FAR"
            | "FEW"
            | "OWN"
            | "BOX"
            | "KEY"
            | "APP"
            | "LOG"
            | "NET"
            | "WEB"
            | "MAP"
            | "TAB"
            | "BAR"
            | "CAR"
            | "BUS"
            | "CUP"
            | "DOG"
            | "CAT"
            | "MAN"
            | "MEN"
            | "BOY"
            | "SUN"
            | "AIR"
            | "ICE"
            | "OIL"
            | "GAS"
            | "TAX"
            | "FEE"
            | "JOB"
            | "LAW"
            | "WAR"
            | "ART"
            | "ACT"
            | "AGE"
            | "EAR"
            | "EYE"
            | "LEG"
            | "FIT"
            | "HIT"
            | "CUT"
            | "FIX"
            | "MIX"
            | "WIN"
            | "WON"
            | "AGO"
            | "DUE"
            | "PER"
            | "VIA"
            | "PRO"
            | "RAW"
            | "DRY"
            | "WET"
            | "DIM"
            | "MAX"
            | "MIN"
            | "SUM"
            | "HEY"
            | "BYE"
            | "HI"
            | "GO"
            | "DO"
            | "BE"
            | "ME"
            | "MY"
            | "WE"
            | "HE"
            | "SO"
            | "UP"
            | "AT"
            | "BY"
            | "IN"
            | "OF"
            | "OR"
            | "TO"
            | "IF"
            | "AS"
            | "IS"
            | "IT"
            | "AN"
    )
}

/// Curated tech/brand label splits used in URLs, emails, and compound words.
///
/// Each item is `(text, is_spell_letters)`.
pub(crate) fn brand_split(lower: &str) -> Option<&'static [(&'static str, bool)]> {
    match lower {
        "grapheneos" => Some(&[("graphene", false), ("OS", true)]),
        "macos" => Some(&[("mac", false), ("OS", true)]),
        "ios" => Some(&[("I", true), ("OS", true)]),
        "ipados" => Some(&[("I", true), ("pad", false), ("OS", true)]),
        "watchos" => Some(&[("watch", false), ("OS", true)]),
        "chromeos" => Some(&[("chrome", false), ("OS", true)]),
        "talkback" => Some(&[("talk", false), ("back", false)]),
        "speechservices" => Some(&[("speech", false), ("services", false)]),
        "runevox" => Some(&[("rune", false), ("vox", false)]),
        "github" => Some(&[("git", false), ("hub", false)]),
        "gitlab" => Some(&[("git", false), ("lab", false)]),
        "gmail" => Some(&[("G", true), ("mail", false)]),
        "youtube" => Some(&[("you", false), ("tube", false)]),
        "whatsapp" => Some(&[("whats", false), ("app", false)]),
        "bluetooth" => Some(&[("blue", false), ("tooth", false)]),
        "passkey" => Some(&[("pass", false), ("key", false)]),
        "passkeys" => Some(&[("pass", false), ("keys", false)]),
        "bootloader" => Some(&[("boot", false), ("loader", false)]),
        "iphone" => Some(&[("I", true), ("phone", false)]),
        "ipad" => Some(&[("I", true), ("pad", false)]),
        "esim" => Some(&[("E", true), ("sim", false)]),
        "t-mobile" => Some(&[("T", true), ("mobile", false)]),
        _ => None,
    }
}

/// Owned IPA pronunciations (strictly within `PHONE_SYMBOLS`) for entries absent from `lexicon.bin`
/// or pinned by the acoustic regression suite.
pub(crate) fn owned_ipa(lower: &str) -> Option<&'static str> {
    match lower {
        "carlos" => Some("kˈɑɹlOs"),
        "caslon" => Some("kˈæzlən"),
        "darius" => Some("dəɹˈIəs"),
        "hystaspes" => Some("hɪstˈæspəs"),
        "ings" => Some("ˈɪŋz"),
        "messrs" => Some("mˈɛsəɹz"),
        "moto" => Some("mˈOtO"),
        "motos" => Some("mˈOtOz"),
        // The v8 planner collapses the secondary-stressed ending to one frame per phone.
        "underscore" => Some("ˈʌndəɹskɔɹ"),
        "short-lived" => Some("ʃˌɔɹtlˈɪvd"),
        "wi-fi" | "wifi" => Some("wˈIfˈI"),
        "celsius" => Some("sˈɛlsiəs"),
        "fahrenheit" => Some("fˈɛɹənhˌIt"),
        "gov" => Some("ɡˈʌv"),
        "org" => Some("ˈɔɹɡ"),
        "com" => Some("kˈɑm"),
        "dev" => Some("dˈɛv"),
        "emoji" => Some("ɪmˈOʤi"),
        "emojis" => Some("ɪmˈOʤiz"),
        "kibibyte" => Some("kˈɪbibˌIt"),
        "kibibytes" => Some("kˈɪbibˌIts"),
        "mebibyte" => Some("mˈɛbibˌIt"),
        "mebibytes" => Some("mˈɛbibˌIts"),
        "gibibyte" => Some("ɡˈɪbibˌIt"),
        "gibibytes" => Some("ɡˈɪbibˌIts"),
        "tebibyte" => Some("tˈɛbibˌIt"),
        "tebibytes" => Some("tˈɛbibˌIts"),
        "milliamp" => Some("mˈɪliˌæmp"),
        "milliamps" => Some("mˈɪliˌæmps"),
        "milliwatt" => Some("mˈɪliwˌɑt"),
        "milliwatts" => Some("mˈɪliwˌɑts"),
        "millivolt" => Some("mˈɪlivˌOlt"),
        "millivolts" => Some("mˈɪlivˌOlts"),
        "kilobit" => Some("kˈɪləbˌɪt"),
        "kilobits" => Some("kˈɪləbˌɪts"),
        "megabit" => Some("mˈɛɡəbˌɪt"),
        "megabits" => Some("mˈɛɡəbˌɪts"),
        "gigabit" => Some("ɡˈɪɡəbˌɪt"),
        "gigabits" => Some("ɡˈɪɡəbˌɪts"),
        "oled" => Some("ˈOlˌɛd"),
        "amoled" => Some("ˈæməlˌɛd"),
        "json" => Some("ʤˈAsən"),
        "yaml" => Some("jˈæməl"),
        "covid" => Some("kˈOvɪd"),
        "captcha" => Some("kˈæpʧə"),
        "now-a-days" => Some("nˈWədˌAz"),
        "half-a-dozen" => Some("hˌæfɐdˈʌzᵊn"),
        _ => None,
    }
}

/// Abbreviations whose trailing period is silent (kept from sending a sentence pause).
pub(crate) fn is_silent_period_abbreviation(lower: &str) -> bool {
    matches!(
        lower,
        "capt"
            | "co"
            | "col"
            | "dr"
            | "gen"
            | "gov"
            | "hon"
            | "jr"
            | "lt"
            | "maj"
            | "messrs"
            | "mr"
            | "mrs"
            | "ms"
            | "mt"
            | "pres"
            | "prof"
            | "rep"
            | "rev"
            | "sen"
            | "sgt"
            | "sr"
            | "st"
            | "vs"
    )
}

/// Unambiguous abbreviation expansions when a trailing period (or title context) is present.
pub(crate) fn abbreviation_expansion(lower: &str) -> Option<&'static str> {
    match lower {
        "mr" => Some("Mr"),
        "mrs" => Some("Mrs"),
        "ms" => Some("miz"),
        "prof" => Some("professor"),
        "maj" => Some("major"),
        "gen" => Some("general"),
        "col" => Some("colonel"),
        "lt" => Some("lieutenant"),
        "sgt" => Some("sergeant"),
        "capt" => Some("captain"),
        "gov" => Some("governor"),
        "pres" => Some("president"),
        "sen" => Some("senator"),
        "rep" => Some("representative"),
        "rev" => Some("reverend"),
        "jr" => Some("junior"),
        "sr" => Some("senior"),
        "mt" => Some("mount"),
        "ave" => Some("avenue"),
        "blvd" => Some("boulevard"),
        "hwy" => Some("highway"),
        "pkwy" => Some("parkway"),
        "rd" => Some("road"),
        "ln" => Some("lane"),
        "ct" => Some("court"),
        "cir" => Some("circle"),
        "pl" => Some("place"),
        "trl" => Some("trail"),
        "sq" => Some("square"),
        "expy" => Some("expressway"),
        "fwy" => Some("freeway"),
        "tpke" => Some("turnpike"),
        "bldg" => Some("building"),
        "co" => Some("company"),
        "inc" => Some("incorporated"),
        "ltd" => Some("limited"),
        "corp" => Some("corporation"),
        "dept" => Some("department"),
        "approx" => Some("approximately"),
        "vs" => Some("versus"),
        "etc" => Some("et cetera"),
        "e.g" => Some("for example"),
        "i.e" => Some("that is"),
        _ => None,
    }
}

/// Standalone symbol spoken names (used when a symbol is not consumed by a larger semiotic class).
pub(crate) fn standalone_symbol_name(c: char) -> Option<&'static str> {
    match c {
        '&' => Some("and"),
        '@' => Some("at"),
        '#' => Some("hash"),
        '%' => Some("percent"),
        '‰' => Some("per mille"),
        '+' => Some("plus"),
        '=' => Some("equals"),
        '*' | '★' => Some("star"),
        '/' => Some("slash"),
        '\\' => Some("backslash"),
        '|' => Some("bar"),
        '~' => Some("tilde"),
        '^' => Some("caret"),
        '_' => Some("underscore"),
        '<' => Some("less than"),
        '>' => Some("greater than"),
        '≤' => Some("less than or equal to"),
        '≥' => Some("greater than or equal to"),
        '≠' => Some("not equal to"),
        '±' => Some("plus or minus"),
        '×' => Some("times"),
        '÷' => Some("divided by"),
        '≈' => Some("approximately"),
        '©' => Some("copyright"),
        '®' => Some("registered"),
        '™' => Some("trademark"),
        '°' => Some("degrees"),
        '§' => Some("section"),
        '¶' => Some("paragraph"),
        '✓' | '✔' => Some("check mark"),
        '✗' | '✘' => Some("cross mark"),
        '$' => Some("dollars"),
        '£' => Some("pounds"),
        '€' => Some("euros"),
        '¥' => Some("yen"),
        '₹' => Some("rupees"),
        '¢' => Some("cents"),
        _ => None,
    }
}

/// Spatial, transit, or unit identifier cues before which an attached `"B"` suffix
/// (`Exit 12B`, `Gate 4B`, `Apt. 3B`, `Room 101B`) is an alphanumeric designator
/// rather than the byte unit (`bytes`).
pub(crate) fn is_designator_cue(lower: &str) -> bool {
    matches!(
        lower,
        "exit"
            | "gate"
            | "room"
            | "suite"
            | "ste"
            | "apt"
            | "apartment"
            | "building"
            | "bldg"
            | "floor"
            | "platform"
            | "terminal"
            | "track"
            | "pier"
            | "dock"
            | "bay"
            | "row"
            | "seat"
            | "aisle"
            | "route"
            | "highway"
            | "hwy"
            | "interstate"
            | "bus"
            | "train"
            | "flight"
            | "zone"
            | "lot"
            | "ward"
            | "district"
            | "vitamin"
    )
}

/// Code cues that cause a following 4-12 digit bare integer to be read digit-by-digit.
pub(crate) fn is_digit_code_cue(lower: &str) -> bool {
    matches!(
        lower,
        "code" | "pin" | "otp" | "passcode" | "id" | "ext" | "extension" | "confirmation"
    )
}

/// Version cues that cause a following `N.M` or `N.M.P.Q` to be read with `"point"`.
pub(crate) fn is_version_cue(lower: &str) -> bool {
    matches!(
        lower,
        "version"
            | "ver"
            | "v"
            | "android"
            | "ios"
            | "macos"
            | "linux"
            | "kernel"
            | "chrome"
            | "firefox"
            | "release"
            | "build"
            | "api"
            | "sdk"
            | "grapheneos"
            | "runevox"
    )
}
