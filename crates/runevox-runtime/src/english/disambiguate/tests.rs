//! Controls paired with prose for the opposite reading. Mirror the shipped
//! lexicon's asymmetric maps (e.g. "record" has VERB, but "use" has NOUN).

use runevox_model::text_frontend::{
    DEFAULT_LEXICON_BLOCK_SIZE, LexiconEntryInput, LexiconValueInput, encode_lexicon_v2,
};

use crate::EnglishFrontend;
use crate::g2p::tests::v2_blank_fixture;

fn check(
    word: &str,
    default: &str,
    other_key: &str,
    other: &str,
    default_examples: &[&str],
    other_examples: &[&str],
) {
    let mut options = vec![("DEFAULT", Some(default)), (other_key, Some(other))];
    if word == "read" {
        options.push(("VBN", Some(other)));
    }
    let entry = LexiconEntryInput {
        key: word,
        value: LexiconValueInput::Map(options),
    };
    let lex = encode_lexicon_v2(&[entry], DEFAULT_LEXICON_BLOCK_SIZE).unwrap();
    let mut frontend = EnglishFrontend::from_lexicon_bytes(&lex, &v2_blank_fixture()).unwrap();
    for (expected, examples) in [(default, default_examples), (other, other_examples)] {
        for text in examples {
            let trace = frontend.phonemize_with_token_trace(text).unwrap();
            let token = trace
                .tokens()
                .iter()
                .find(|t| {
                    // A slash-separated permission is a single source token.
                    t.text()
                        .split('/')
                        .next()
                        .unwrap()
                        .trim_matches(['.', ',', '?', ':'])
                        .eq_ignore_ascii_case(word)
                })
                .unwrap_or_else(|| panic!("missing {word} in {text}"));
            assert!(!token.used_g2p_fallback(), "{text}");
            assert_eq!(
                token
                    .phonemes()
                    .split_whitespace()
                    .next()
                    .unwrap()
                    .trim_matches(['.', ',', '?', ':']),
                expected,
                "{text}"
            );
        }
    }
}

#[test]
fn information_and_state_of_mind() {
    check(
        "content",
        "kəntˈɛnt",
        "NOUN",
        "kˈɑntɛnt",
        &[
            "Are you content?",
            "Are you ever content?",
            "I became content with my life.",
            "I am no longer content.",
            "Are you really content?",
            "She is feeling content.",
            "He was tired but content.",
            "Art thou content?",
            "Is she angry or content?",
            "He seemed sadly content to drift.",
            "Play to your heart's content.",
            "They sang to their hearts’ content.",
            "She was no longer content to wait.",
            "We must rest content with what we have.",
            "He was just content to watch.",
            "The child looked sunny and content.",
            "That ought to content him.",
            "That does not content me.",
            "Were they content with the result?",
            "The decision made her content.",
            "He is more content than before.",
            "I'm quite content with this.",
            "He was never content to wait.",
            "They feel content.",
            "They shared a sense of content.",
            "We must content ourselves with less.",
            "The children looked happy and content.",
        ],
        &[
            "Content",
            "Select family content to share",
            "Access to content you share",
            "Listen to content you like",
            "Show sensitive content",
            "Notification content hidden",
            "Send content to another device",
            "Apps can share content with friends.",
            "There is content on the page.",
            "Show her content",
            "Check the content itself.",
            "Add more content to the page.",
            "Select content to download",
            "The salt content was high.",
            "Review a page of content.",
            "She seems happy. Content is ready.",
        ],
    );
    check(
        "contents",
        "kəntˈɛnts",
        "NOUN",
        "kˈɑntɛnts",
        &["He contents himself with a walk."],
        &[
            "Clipboard contents",
            "Contents unavailable",
            "The bag spilled its contents.",
            "The contents themselves were intact.",
        ],
    );
}

#[test]
fn commands_with_bare_objects() {
    check(
        "record",
        "ɹˈɛkəɹd",
        "VERB",
        "ɹəkˈɔɹd",
        &[
            "Record player",
            "Record sales were reported.",
            "Record of payments",
            "Record temperatures are expected.",
            "Record ID",
            "Record 12",
            "Record 21",
            "Record 21 selected",
            "Record ID now required",
            "Record 1 of 100",
            "Record ID is required",
            "View medical record",
            "She set a world record.",
            "The record was broken.",
        ],
        &[
            "Record",
            "Record call",
            "Record screen",
            "Record now",
            "Record one app",
            "Record 21 calls",
            "Record HD video",
            "Record CPU profile",
            "Automatically record calls",
            "Record selected area",
            "Take photos and record videos",
            "Screen record",
            "The sensors record what happens.",
        ],
    );
    check(
        "records",
        "ɹˈɛkəɹdz",
        "VERB",
        "ɹəkˈɔɹdz",
        &["View health records"],
        &["A tool that records events."],
    );
    check(
        "separate",
        "sˈɛpəɹət",
        "VERB",
        "sˈɛpəɹˌAt",
        &[
            "Separate accounts",
            "We keep work and home separate.",
            "Separate teams came from abroad.",
        ],
        &[
            "Separate work from personal",
            "Separate photos from videos",
            "Separate work files from personal files",
            "Separate overlapping colors",
        ],
    );
    check(
        "project",
        "pɹˈɑʤˌɛkt",
        "VERB",
        "pɹəʤˈɛkt",
        &["Project settings", "The project media folder is empty."],
        &["Project media", "Please project slides"],
    );
    check(
        "permit",
        "pˈɜɹmɪt",
        "VERB",
        "pəɹmˈɪt",
        &["Permit number", "A permit is required."],
        &["Permit access to files"],
    );
    check(
        "decrease",
        "dˈikɹˌis",
        "VERB",
        "dəkɹˈis",
        &["Decrease in demand", "A decrease was expected."],
        &["Decrease font size", "Decrease volume"],
    );
}

#[test]
fn resource_use_and_reporting_abuse() {
    check(
        "use",
        "jˈuz",
        "NOUN",
        "jˈus",
        &[
            "Use less battery",
            "Apps that use the microphone",
            "Calls over this network use data.",
            "Let the app use this device.",
            "How much power does the app use?",
            "How much data does the mobile app use?",
            "Which network does the streaming app use?",
            "How much memory does GrapheneOS Camera use?",
            "How much data does the Google Play Store app use?",
            "We use case studies.",
            "Can this device use less power?",
        ],
        &[
            "High battery use",
            "Memory use",
            "Data use limit",
            "Storage use",
            "Recent app use",
            "Monitor power use",
            "Is that use allowed?",
            "How do I limit app use?",
            "A common use case",
            "That use of force was excessive.",
        ],
    );
    check(
        "uses",
        "jˈuzᵻz",
        "NOUN",
        "jˈusᵻz",
        &["An app that uses Bluetooth"],
        &["The uses of glass"],
    );
    check(
        "abuse",
        "əbjˈuz",
        "NOUN",
        "əbjˈus",
        &[
            "Do not abuse this privilege.",
            "They abuse their authority.",
        ],
        &[
            "Report abuse",
            "How to prevent abuse",
            "Report suspected abuse",
            "Flag spam or abuse",
        ],
    );
}

#[test]
fn message_status_and_access_modes() {
    check(
        "read",
        "ɹˈid",
        "VBD",
        "ɹˈɛd",
        &[
            "Read messages",
            "Choose an option • Read the next chapter",
            "Background read",
            "Request history read",
            "Grant read permission",
            "Open as read/write",
            "Open as read and write.",
            "NFC read error.",
            "Mount as read/write",
            "This app has read access.",
            "You can no longer read or write files.",
            "I read every day.",
        ],
        &[
            "Mark as read",
            "Mark as read and write a reply.",
            "Mark all messages as read",
            "She read the letter.",
            "Alex read access logs yesterday.",
            "It has been read.",
            "We read it yesterday.",
        ],
    );
}

#[test]
fn settings_and_errors() {
    check(
        "invalid",
        "ɪnvˈælɪd",
        "NOUN",
        "ˈɪnvəlɪd",
        &[
            "An invalid date",
            "Remove the invalid character.",
            "You entered an invalid recovery code.",
            "An invalid token",
            "An invalid setting",
            "An invalid or expired password",
            "An invalid PIN",
            "An invalid signing key",
            "A profile is invalid.",
        ],
        &[
            "He was an invalid.",
            "The invalid was resting.",
            "The invalid rested quietly.",
            "We helped an invalid aunt.",
        ],
    );
    check(
        "affects",
        "ˈæfˌɛkts",
        "VERB",
        "əfˈɛkts",
        &["These affects are distinct."],
        &["This affects all users."],
    );
    check(
        "estimate",
        "ˈɛstəmˌAt",
        "NOUN",
        "ˈɛstəmət",
        &["Apps that estimate location"],
        &[
            "Estimate may change.",
            "Is that estimate accurate?",
            "Does that estimate include tax?",
        ],
    );
}
