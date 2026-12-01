//! Stage 2: Targeted coarse POS tagging and contextual homograph disambiguation.

use runevox_model::text_frontend::{LexiconValue, PackedLexicon};

use super::pronounce::{PronounceMode, SpokenItem};

// Stable indices into `runevox_model::text_frontend::POS_OUTCOMES`.
pub(crate) const TAG_PROPN: u8 = 0;
pub(crate) const TAG_PUNCT: u8 = 1;
pub(crate) const TAG_ADJ: u8 = 2;
pub(crate) const TAG_NOUN: u8 = 3;
pub(crate) const TAG_VERB: u8 = 4;
pub(crate) const TAG_DET: u8 = 5;
pub(crate) const TAG_ADP: u8 = 6;
pub(crate) const TAG_AUX: u8 = 7;
pub(crate) const TAG_PRON: u8 = 8;
pub(crate) const TAG_PART: u8 = 9;
pub(crate) const TAG_SCONJ: u8 = 10;
pub(crate) const TAG_NUM: u8 = 11;
pub(crate) const TAG_ADV: u8 = 12;
pub(crate) const TAG_CCONJ: u8 = 13;
pub(crate) const TAG_INTJ: u8 = 21;

/// Targeted grammatical role used to pick the right pronunciation for homographs & function words.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HomographRole {
    Verb,
    Noun,
    Adjective,
    PresentVerb,
    PastTense,
    Participle,
    HabitualPast,
    Determiner,
    LetterName,
    StrongForm,
    SpellLetters,
    LeadMetal,
    BassMusic,
}

/// Annotates `SpokenItem`s in place with coarse POS tags and targeted homograph roles.
#[allow(clippy::too_many_lines)]
pub(crate) fn disambiguate(items: &mut [SpokenItem], lexicon: &PackedLexicon) {
    // Pass 1: Assign initial coarse POS tags from closed-class tables, morphology, and lexicon maps.
    let lowers: Vec<String> = items
        .iter()
        .map(|it| it.text.to_ascii_lowercase())
        .collect();

    for i in 0..items.len() {
        if items[i].mode == PronounceMode::Prosody('—')
            || matches!(items[i].mode, PronounceMode::Prosody(_))
        {
            items[i].tag_id = TAG_PUNCT;
            continue;
        }
        if items[i].mode == PronounceMode::Spell {
            items[i].tag_id = TAG_PROPN;
            continue;
        }
        if items[i].tag_id != TAG_NUM {
            items[i].tag_id = coarse_tag(&items[i].text, &lowers[i], i == 0);
        }
    }

    // Pass 2: Contextual POS refinement + priority homograph disambiguation.
    let len = items.len();
    for i in 0..len {
        if items[i].mode != PronounceMode::Lexical {
            continue;
        }
        let w = lowers[i].as_str();

        // Preserve any explicit role already set by Stage 1 (e.g. `LetterName` from `Exhibit A`).
        if items[i].role.is_some() {
            continue;
        }

        match w {
            "a" => {
                items[i].role = Some(classify_a(items, &lowers, i));
            }
            "live" | "lives" => {
                let role = classify_live(items, &lowers, i);
                if role == HomographRole::Verb {
                    items[i].tag_id = TAG_VERB;
                } else {
                    items[i].tag_id = TAG_ADJ;
                }
                items[i].role = Some(role);
            }
            "read" => {
                let role = classify_read(items, &lowers, i);
                items[i].tag_id = TAG_VERB;
                items[i].role = Some(role);
            }
            "used" => {
                let role = classify_used(items, &lowers, i);
                items[i].tag_id = TAG_VERB;
                items[i].role = Some(role);
            }
            "close" => {
                let role = classify_close(items, &lowers, i);
                items[i].tag_id = match role {
                    HomographRole::Verb => TAG_VERB,
                    HomographRole::Noun => TAG_NOUN,
                    _ => TAG_ADJ,
                };
                items[i].role = Some(role);
            }
            "use" => {
                let role = classify_use(items, &lowers, i);
                items[i].tag_id = if role == HomographRole::Noun {
                    TAG_NOUN
                } else {
                    TAG_VERB
                };
                items[i].role = Some(role);
            }
            "ragged" => {
                let role = classify_ragged(items, &lowers, i);
                items[i].tag_id = if role == HomographRole::Verb {
                    TAG_VERB
                } else {
                    TAG_ADJ
                };
                items[i].role = Some(role);
            }
            "in" => {
                if is_strong_in(items, &lowers, i) {
                    items[i].role = Some(HomographRole::StrongForm);
                }
            }
            "lead" => {
                if is_lead_metal(items, &lowers, i) {
                    items[i].tag_id = TAG_NOUN;
                    items[i].role = Some(HomographRole::LeadMetal);
                }
            }
            "bass" => {
                if is_bass_music(items, &lowers, i) {
                    items[i].tag_id = TAG_ADJ;
                    items[i].role = Some(HomographRole::BassMusic);
                }
            }
            "minute" => {
                let role = classify_minute(items, &lowers, i);
                items[i].tag_id = if role == HomographRole::Adjective {
                    TAG_ADJ
                } else {
                    TAG_NOUN
                };
                items[i].role = Some(role);
            }
            "that" => {
                if is_determiner_that(items, &lowers, i) {
                    items[i].tag_id = TAG_DET;
                    items[i].role = Some(HomographRole::Determiner);
                }
            }
            _ => {
                // Generic constraint grammar for all remaining 789 MAP entries in `lexicon.bin`
                // (record, present, object, project, produce, progress, permit, refuse, contract,
                // content, wind, tear, bow, invalid, separate, duplicate, estimate, etc.).
                if let Some(LexiconValue::Map(opts)) = lexicon.get(w)
                    && let Some(role) = classify_generic_map_word(items, &lowers, i, opts)
                {
                    items[i].tag_id = match role {
                        HomographRole::Verb => TAG_VERB,
                        HomographRole::Noun => TAG_NOUN,
                        HomographRole::Adjective => TAG_ADJ,
                        _ => items[i].tag_id,
                    };
                    items[i].role = Some(role);
                }
            }
        }
    }
}

fn coarse_tag(orig: &str, lower: &str, is_first: bool) -> u8 {
    match lower {
        "a" | "an" | "the" | "this" | "that" | "these" | "those" | "each" | "every" | "some"
        | "any" | "no" | "neither" | "either" => TAG_DET,
        "i" | "you" | "he" | "she" | "it" | "we" | "they" | "me" | "him" | "her" | "us"
        | "them" | "my" | "your" | "our" | "their" | "its" | "his" | "who" | "whom" | "whose"
        | "which" | "what" | "myself" | "yourself" | "himself" | "herself" | "itself"
        | "ourselves" | "themselves" => TAG_PRON,
        "am" | "is" | "are" | "was" | "were" | "be" | "been" | "being" | "have" | "has" | "had"
        | "do" | "does" | "did" | "can" | "could" | "may" | "might" | "will" | "would"
        | "shall" | "should" | "must" | "don't" | "doesn't" | "didn't" | "won't" | "wouldn't"
        | "can't" | "couldn't" | "shouldn't" | "mustn't" | "isn't" | "aren't" | "wasn't"
        | "weren't" | "haven't" | "hasn't" | "hadn't" => TAG_AUX,
        "and" | "or" | "but" | "nor" | "yet" => TAG_CCONJ,
        "if" | "although" | "though" | "because" | "unless" | "while" | "since" | "until"
        | "whether" | "before" | "after" | "when" | "where" => TAG_SCONJ,
        "to" | "not" | "n't" => TAG_PART,
        "in" | "on" | "at" | "by" | "for" | "from" | "with" | "without" | "of" | "as" | "into"
        | "onto" | "over" | "under" | "through" | "during" | "near" | "between" | "among"
        | "against" | "beside" | "across" | "about" | "around" | "above" | "below" | "upon"
        | "within" | "toward" | "towards" | "behind" | "beneath" | "beyond" => TAG_ADP,
        "never" | "always" | "often" | "still" | "already" | "just" | "also" | "only"
        | "really" | "very" | "too" | "soon" | "now" | "then" | "here" | "there" | "together"
        | "aloud" | "almost" | "perhaps" | "sometimes" | "instantly" => TAG_ADV,
        "yes" | "oh" | "hey" | "hello" | "hi" | "ok" | "okay" | "please" | "thanks" => TAG_INTJ,
        "new" | "old" | "good" | "bad" | "great" | "small" | "large" | "big" | "little"
        | "long" | "short" | "high" | "low" | "right" | "left" | "next" | "last" | "first"
        | "second" | "third" | "other" | "same" | "different" | "further" | "available"
        | "current" | "latest" | "recent" | "default" | "automatic" | "private" | "public"
        | "open" | "free" | "full" | "empty" | "ready" | "active" | "calm" | "white"
        | "remarkable" | "russian" => TAG_ADJ,
        _ if lower.ends_with("ly") && lower.len() > 3 && !matches!(lower, "only" | "early") => {
            TAG_ADV
        }
        _ if lower.ends_with("ing") && lower.len() > 4 => TAG_VERB,
        _ if lower.ends_with("ed") && lower.len() > 3 => TAG_VERB,
        _ if !is_first
            && orig.chars().next().is_some_and(char::is_uppercase)
            && orig.chars().skip(1).any(char::is_lowercase) =>
        {
            TAG_PROPN
        }
        _ => TAG_NOUN,
    }
}

/// Returns the nearest non-prosody word index to the left (stopping at sentence/clause boundary).
fn prev_word(items: &[SpokenItem], idx: usize) -> Option<usize> {
    let prev = idx.checked_sub(1)?;
    if matches!(items[prev].mode, PronounceMode::Prosody(_)) {
        None
    } else {
        Some(prev)
    }
}

/// Returns the nearest non-prosody word index to the left, skipping intervening adverbs (`also`,
/// `never`, `just`, `not`, `still`, `really`, `instantly`, `-ly`).
fn prev_non_adv(items: &[SpokenItem], lowers: &[String], idx: usize) -> Option<usize> {
    let mut cur = idx;
    for _ in 0..3 {
        let p = prev_word(items, cur)?;
        if items[p].tag_id == TAG_ADV || lowers[p] == "not" {
            cur = p;
            continue;
        }
        return Some(p);
    }
    None
}

/// Returns the nearest non-prosody word index to the right (stopping at prosody punctuation).
fn next_word(items: &[SpokenItem], idx: usize) -> Option<usize> {
    let n = idx + 1;
    if n < items.len() && !matches!(items[n].mode, PronounceMode::Prosody(_)) {
        Some(n)
    } else {
        None
    }
}

fn is_det_or_poss_at(items: &[SpokenItem], lowers: &[String], idx: usize) -> bool {
    items[idx].mode == PronounceMode::Lexical && is_det_or_poss(&lowers[idx])
}

fn is_det_or_poss(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "this"
            | "that"
            | "these"
            | "those"
            | "my"
            | "your"
            | "his"
            | "her"
            | "its"
            | "our"
            | "their"
            | "no"
            | "some"
            | "any"
            | "every"
            | "each"
            | "another"
            | "such"
    )
}

fn is_modal_or_do(w: &str) -> bool {
    matches!(
        w,
        "will"
            | "would"
            | "can"
            | "could"
            | "shall"
            | "should"
            | "may"
            | "might"
            | "must"
            | "do"
            | "does"
            | "did"
            | "don't"
            | "doesn't"
            | "didn't"
            | "won't"
            | "wouldn't"
            | "can't"
            | "couldn't"
            | "shouldn't"
            | "mustn't"
    )
}

fn is_be_form(w: &str) -> bool {
    matches!(w, "am" | "is" | "are" | "was" | "were" | "be" | "been" | "being")
}

fn is_have_form(w: &str) -> bool {
    matches!(w, "have" | "has" | "had")
}

fn is_subject_pronoun(w: &str) -> bool {
    matches!(w, "i" | "you" | "we" | "they" | "he" | "she" | "it" | "who")
}

fn is_non_3sg_subject_pronoun(w: &str) -> bool {
    matches!(w, "i" | "you" | "we" | "they")
}

fn is_object_pronoun(w: &str) -> bool {
    matches!(
        w,
        "me" | "you" | "him" | "her" | "it" | "us" | "them" | "himself" | "herself" | "itself"
            | "myself" | "yourself" | "themselves"
    )
}

fn classify_a(items: &[SpokenItem], lowers: &[String], idx: usize) -> HomographRole {
    // Sentence/clause-final or followed directly by `.` / `,` / `:` / `)` -> letter name (`a. Employees`, `the a`).
    if idx + 1 >= items.len()
        || matches!(
            items[idx + 1].mode,
            PronounceMode::Prosody('.' | ',' | ';' | ':' | '!' | '?')
        )
    {
        return HomographRole::LetterName;
    }
    // Preceded by `the` (`the a`), or preceded by a number (`Exhibit Number one thirty-three A`, `Section seven a`).
    if let Some(p) = prev_word(items, idx)
        && (lowers[p] == "the" || items[p].tag_id == TAG_NUM)
    {
        return HomographRole::LetterName;
    }
    // Capital `A` directly followed by a 3sg/finite verb (`A represents the choice`, `A is ...`).
    if items[idx].text == "A"
        && let Some(n) = next_word(items, idx)
        && (is_be_form(&lowers[n])
            || is_modal_or_do(&lowers[n])
            || is_have_form(&lowers[n])
            || matches!(
                lowers[n].as_str(),
                "represents" | "equals" | "means" | "stands" | "denotes" | "indicates"
            ))
    {
        return HomographRole::LetterName;
    }
    HomographRole::Determiner
}

fn classify_live(items: &[SpokenItem], lowers: &[String], idx: usize) -> HomographRole {
    let w = lowers[idx].as_str();
    if let Some(p) = prev_non_adv(items, lowers, idx) {
        let pw = lowers[p].as_str();
        // `a live feed`, `the live stream`, `his lives` (plural noun), `my live ...`
        if is_det_or_poss(pw) {
            return if w == "lives" {
                HomographRole::Noun
            } else {
                HomographRole::Adjective
            };
        }
        // `is live`, `go live`, `going live`, `went live`, `stay live`, `broadcast live`
        if is_be_form(pw) || matches!(pw, "go" | "goes" | "going" | "went" | "stay" | "broadcast") {
            return HomographRole::Adjective;
        }
        // `I live`, `we live`, `you live`, `they live`, `to live`, `will live`, `he lives`, `she lives`
        if pw == "to"
            || is_modal_or_do(pw)
            || is_subject_pronoun(pw)
            || matches!(pw, "where" | "still")
        {
            return HomographRole::Verb;
        }
        // `many lives`, `two lives`, `their lives`, `save lives`
        if w == "lives"
            && (items[p].tag_id == TAG_NUM
                || items[p].tag_id == TAG_ADJ
                || matches!(pw, "many" | "more" | "save" | "saved" | "lost" | "human"))
        {
            return HomographRole::Noun;
        }
    }
    // `live in`, `live near`, `live at`, `live on`, `live with`, `live for`, `live by`, `live here/there`
    if let Some(n) = next_word(items, idx)
        && matches!(
            lowers[n].as_str(),
            "in" | "near" | "at" | "on" | "with" | "for" | "by" | "here" | "there" | "alone"
                | "together" | "through"
        )
    {
        return HomographRole::Verb;
    }
    if w == "lives" {
        // Default for bare `lives` after a singular noun/propn (`Alex lives here`) is verb if followed by prep.
        return HomographRole::Noun;
    }
    HomographRole::Adjective
}

fn classify_read(items: &[SpokenItem], lowers: &[String], idx: usize) -> HomographRole {
    // 1. Preceded by `to`, modal, or `do/does/did` -> base/present `ɹˈid`.
    if let Some(p) = prev_non_adv(items, lowers, idx) {
        let pw = lowers[p].as_str();
        if pw == "to" || is_modal_or_do(pw) {
            return HomographRole::PresentVerb;
        }
        // 2. Preceded by `be` or `have` -> past participle `ɹˈɛd` (`was read`, `has read`).
        if is_be_form(pw) || is_have_form(pw) {
            return HomographRole::Participle;
        }
        // 3. `Did you read` / `Will you read` (auxiliary before subject pronoun).
        if is_subject_pronoun(pw) {
            if let Some(p2) = prev_word(items, p)
                && is_modal_or_do(&lowers[p2])
            {
                return HomographRole::PresentVerb;
            }
            if is_non_3sg_subject_pronoun(pw) {
                // `you read and you hear` -> present; `I/you/we/they read` defaults to present
                // unless a past-time marker exists within the same sentence/clause.
                let (sent_start, sent_end) = sentence_bounds(items, idx);
                let has_past_cue = lowers[sent_start..sent_end].iter().any(|tok| {
                    matches!(
                        tok.as_str(),
                        "yesterday" | "ago" | "earlier" | "last" | "studied" | "seemed" | "wrote"
                    )
                });
                return if has_past_cue {
                    HomographRole::PastTense
                } else {
                    HomographRole::PresentVerb
                };
            }
            // `he/she/it read` (uninflected 3sg!) MUST be past tense `ɹˈɛd`!
            return HomographRole::PastTense;
        }
        // 4. Proper noun or singular noun subject (`Oswald read the letter`) -> past tense `ɹˈɛd`!
        if matches!(items[p].tag_id, TAG_PROPN | TAG_NOUN) && !pw.ends_with('s') {
            return HomographRole::PastTense;
        }
    }
    // 5. After comma/parenthetical (`He studied ..., read a ...`, `The ordinary, in a calm voice, read aloud.`)
    // Scope tense and subject checks to the enclosing sentence.
    if idx > 0 && matches!(items[idx - 1].mode, PronounceMode::Prosody(',')) {
        let (sent_start, sent_end) = sentence_bounds(items, idx);
        let has_past_earlier = lowers[sent_start..idx]
            .iter()
            .any(|t| (t.ends_with("ed") && t.len() > 3) || matches!(t.as_str(), "was" | "were" | "had"));
        let has_past_later = lowers[idx + 1..sent_end]
            .iter()
            .any(|t| (t.ends_with("ed") && t.len() > 3) || matches!(t.as_str(), "was" | "were" | "had"));
        let starts_with_singular_det = lowers
            .get(sent_start)
            .is_some_and(|w| matches!(w.as_str(), "the" | "a" | "an" | "he" | "she"));
        if has_past_earlier || has_past_later || starts_with_singular_det {
            return HomographRole::PastTense;
        }
    }
    HomographRole::PresentVerb
}

fn sentence_bounds(items: &[SpokenItem], idx: usize) -> (usize, usize) {
    let mut start = idx;
    while start > 0 {
        if matches!(
            items[start - 1].mode,
            PronounceMode::Prosody('.' | '!' | '?' | ';')
        ) {
            break;
        }
        start -= 1;
    }
    let mut end = idx + 1;
    while end < items.len() {
        if matches!(
            items[end].mode,
            PronounceMode::Prosody('.' | '!' | '?' | ';')
        ) {
            break;
        }
        end += 1;
    }
    (start, end)
}

fn classify_used(items: &[SpokenItem], lowers: &[String], idx: usize) -> HomographRole {
    // Only `used to` can be habitual `/just/`.
    let followed_by_to = next_word(items, idx).is_some_and(|n| lowers[n] == "to");
    if !followed_by_to {
        return HomographRole::Participle;
    }
    // `was used to`, `is used to`, `were used to`, `be used to`, `been used to`, `get used to` -> `jˈuzd`
    if let Some(p) = prev_non_adv(items, lowers, idx) {
        let pw = lowers[p].as_str();
        if is_be_form(pw) || matches!(pw, "get" | "gets" | "got" | "getting" | "gotten") {
            return HomographRole::Participle;
        }
        // `he used to justify his use` — if preceded by pronoun + `used to` followed by transitive verb + object,
        // check if the clause has a head noun before the pronoun (`The arguments he used to justify...`).
        if is_subject_pronoun(pw) {
            if let Some(p2) = prev_word(items, p)
                && matches!(items[p2].tag_id, TAG_NOUN | TAG_PROPN)
            {
                return HomographRole::Participle;
            }
            return HomographRole::HabitualPast;
        }
        // Relative pronoun `which`/`who`/`what` (`what used to be called`, `tribes which used to roam`) -> habitual!
        if matches!(pw, "which" | "who" | "what" | "that") {
            return HomographRole::HabitualPast;
        }
        // Passive reduced relative clauses (`term used to denote`, `Materials used to make`, `money used to assist`)
        // vs habitual (`masonry used to project`).
        if let Some(to_idx) = next_word(items, idx)
            && let Some(v_idx) = next_word(items, to_idx)
        {
            let v = lowers[v_idx].as_str();
            if matches!(
                v,
                "denote"
                    | "make"
                    | "justify"
                    | "assist"
                    | "build"
                    | "create"
                    | "measure"
                    | "describe"
                    | "represent"
                    | "define"
                    | "test"
                    | "verify"
                    | "store"
                    | "send"
                    | "run"
                    | "open"
                    | "close"
                    | "control"
                    | "protect"
                    | "encrypt"
            ) {
                return HomographRole::Participle;
            }
        }
    }
    // Clause-initial `used to walk` or animate/habitual subject -> habitual `/just/`.
    HomographRole::HabitualPast
}

fn classify_close(items: &[SpokenItem], lowers: &[String], idx: usize) -> HomographRole {
    // `draw to a close`, `to a close`, `at the close` -> noun `/kloz/`.
    if let Some(p) = prev_word(items, idx) {
        let pw = lowers[p].as_str();
        if matches!(pw, "a" | "the")
            && next_word(items, idx).is_none_or(|n| lowers[n] == "of")
        {
            return HomographRole::Noun;
        }
    }
    // Preceded by `to` / modal / `do` (`will close on Tuesday`, `to close`) -> verb `/kloz/`.
    if let Some(p) = prev_non_adv(items, lowers, idx)
        && (lowers[p] == "to" || is_modal_or_do(&lowers[p]))
    {
        return HomographRole::Verb;
    }
    // Followed by `DET`/`POSS`/`OBJ_PRON` (`close the shutters`, `close it`, `close your eyes`) -> verb `/kloz/`.
    if let Some(n) = next_word(items, idx) {
        let nw = lowers[n].as_str();
        if is_det_or_poss(nw) || is_object_pronoun(nw) {
            return HomographRole::Verb;
        }
        // `close on`, `close by`, `close to` -> adjective `/klos/`.
        if matches!(nw, "on" | "by" | "to") {
            return HomographRole::Adjective;
        }
        // Clause-initial imperative control label (`Close app`, `Close tab`, `Close settings`, `Close all`)
        // unless it's an adjective collocation (`Close call`, `Close friend`) or subject NP (`Close friends are...`).
        let is_clause_initial = prev_word(items, idx)
            .is_none_or(|p| matches!(lowers[p].as_str(), "please" | "to"));
        if is_clause_initial
            && !matches!(
                nw,
                "enough" | "behind" | "up" | "down" | "in" | "out" | "off" | "at" | "from" | "with"
                    | "call" | "friend" | "friends" | "range" | "match" | "look" | "eye"
                    | "quarter" | "quarters" | "relative" | "relatives" | "tie" | "race"
                    | "vote" | "game" | "contest" | "shave" | "attention" | "contact"
                    | "proximity" | "relationship" | "connection" | "resemblance"
                    | "inspection" | "scrutiny" | "watch" | "second" | "third" | "together"
            )
            && !next_word(items, n).is_some_and(|n2| {
                matches!(
                    lowers[n2].as_str(),
                    "is" | "are" | "was" | "were" | "be" | "have" | "has" | "had" | "will" | "can"
                )
            })
        {
            return HomographRole::Verb;
        }
        // `close together`: adjective after `be`/posture verb (`They are close together`, `Stand close together`),
        // verb otherwise (`They close together`, `the lobes instantly close together`).
        if nw == "together" {
            if let Some(p) = prev_non_adv(items, lowers, idx) {
                let pw = lowers[p].as_str();
                if is_be_form(pw)
                    || matches!(
                        pw,
                        "stand" | "stood" | "sit" | "sat" | "stay" | "keep" | "kept" | "get"
                            | "got" | "live" | "lived" | "come" | "came" | "packed" | "crowded"
                    )
                {
                    return HomographRole::Adjective;
                }
            }
            return HomographRole::Verb;
        }
    }
    // Preceded by `to` / modal -> verb `/kloz/`.
    if let Some(p) = prev_non_adv(items, lowers, idx) {
        let pw = lowers[p].as_str();
        if pw == "to" || is_modal_or_do(pw) {
            return HomographRole::Verb;
        }
        if pw == "please" && next_word(items, idx).is_none() {
            return HomographRole::Verb;
        }
        if is_be_form(pw) || matches!(pw, "very" | "too" | "so" | "quite" | "pretty" | "fairly") {
            return HomographRole::Adjective;
        }
    } else if prev_word(items, idx).is_none() && next_word(items, idx).is_none() {
        // Standalone control button label (`Close`, `Close.`) -> imperative verb `/kloz/`,
        // excluding adverb-modified phrases like `Very close!` / `Too close.`.
        return HomographRole::Verb;
    }
    HomographRole::Adjective
}

fn classify_use(items: &[SpokenItem], lowers: &[String], idx: usize) -> HomographRole {
    if let Some(p) = prev_word(items, idx) {
        let pw = lowers[p].as_str();
        if is_det_or_poss(pw)
            || items[p].tag_id == TAG_ADJ
            || matches!(pw, "in" | "of" | "for" | "out" | "good" | "full" | "further" | "no")
        {
            return HomographRole::Noun;
        }
    }
    if let Some(n) = next_word(items, idx)
        && lowers[n] == "of"
    {
        return HomographRole::Noun;
    }
    HomographRole::Verb
}

fn classify_ragged(items: &[SpokenItem], lowers: &[String], idx: usize) -> HomographRole {
    if let Some(n) = next_word(items, idx)
        && lowers[n] == "on"
    {
        return HomographRole::Verb;
    }
    if let Some(p) = prev_word(items, idx)
        && is_have_form(&lowers[p])
    {
        return HomographRole::Verb;
    }
    HomographRole::Adjective
}

fn is_strong_in(items: &[SpokenItem], lowers: &[String], idx: usize) -> bool {
    // `vehicle in use in Dallas` -> first `in` before `use` followed by `in` carries stress.
    if let Some(n) = next_word(items, idx)
        && lowers[n] == "use"
        && next_word(items, n).is_some_and(|n2| lowers[n2] == "in")
    {
        return true;
    }
    false
}

fn is_lead_metal(items: &[SpokenItem], lowers: &[String], idx: usize) -> bool {
    if let Some(n) = next_word(items, idx)
        && matches!(
            lowers[n].as_str(),
            "pipe" | "pipes" | "paint" | "poisoning" | "acid" | "bullet" | "bullets" | "weight"
                | "weights" | "shield" | "shielding" | "pencil" | "solder"
        )
    {
        return true;
    }
    if let Some(p) = prev_word(items, idx)
        && matches!(lowers[p].as_str(), "of" | "heavy" | "pure" | "molten")
    {
        return true;
    }
    false
}

fn is_bass_music(items: &[SpokenItem], lowers: &[String], idx: usize) -> bool {
    if let Some(n) = next_word(items, idx)
        && matches!(
            lowers[n].as_str(),
            "guitar" | "drum" | "drums" | "line" | "notes" | "note" | "voice" | "clef" | "boost"
                | "player" | "singer" | "sound" | "frequency" | "speaker"
        )
    {
        return true;
    }
    if let Some(p) = prev_word(items, idx)
        && matches!(
            lowers[p].as_str(),
            "double" | "upright" | "electric" | "deep" | "heavy" | "sub" | "treble"
        )
    {
        return true;
    }
    false
}

fn classify_minute(items: &[SpokenItem], lowers: &[String], idx: usize) -> HomographRole {
    if let Some(n) = next_word(items, idx)
        && matches!(
            lowers[n].as_str(),
            "detail" | "details" | "amount" | "amounts" | "difference" | "differences"
                | "fraction" | "fractions" | "particle" | "particles" | "trace" | "traces"
                | "quantity" | "quantities" | "scale" | "changes" | "change"
        )
    {
        return HomographRole::Adjective;
    }
    HomographRole::Noun
}

fn is_determiner_that(items: &[SpokenItem], lowers: &[String], idx: usize) -> bool {
    if let Some(n) = next_word(items, idx)
        && matches!(items[n].tag_id, TAG_NOUN | TAG_ADJ)
        && !is_subject_pronoun(&lowers[n])
    {
        return true;
    }
    false
}

fn classify_generic_map_word(
    items: &[SpokenItem],
    lowers: &[String],
    idx: usize,
    opts: runevox_model::text_frontend::LexiconOptions<'_>,
) -> Option<HomographRole> {
    let has_verb = opts.get("VERB").is_some();
    let has_noun = opts.get("NOUN").is_some();
    let has_adj = opts.get("ADJ").is_some();

    if let Some(p) = prev_non_adv(items, lowers, idx) {
        let pw = lowers[p].as_str();
        // `to <word>`, `will <word>`, `can <word>` -> VERB
        if (pw == "to" || is_modal_or_do(pw)) && has_verb {
            return Some(HomographRole::Verb);
        }
        // `I/you/we/they/he/she/it <word>` -> VERB (for verb-capable homographs like `presents`, `records`)
        if is_subject_pronoun(pw) && has_verb {
            return Some(HomographRole::Verb);
        }
        // `the/a/an/my/your/this/no/some <word>` -> NOUN or ADJ
        if is_det_or_poss_at(items, lowers, p) || items[p].tag_id == TAG_NUM {
            if has_noun {
                return Some(HomographRole::Noun);
            }
            if has_adj {
                return Some(HomographRole::Adjective);
            }
        }
        // `is/are/was/were <word>` -> ADJ (e.g. `person present`, `is invalid`, `is content`)
        if is_be_form(pw) && has_adj {
            return Some(HomographRole::Adjective);
        }
    }

    // `<word> of` -> NOUN (`objects of affection`, `record of`)
    if let Some(n) = next_word(items, idx) {
        let nw = lowers[n].as_str();
        if nw == "of" && has_noun {
            return Some(HomographRole::Noun);
        }
        // `<word> the/a/him/himself/it` -> VERB (`presents the histologist`, `present himself`, `record a video`)
        if (is_det_or_poss(nw) || is_object_pronoun(nw))
            && has_verb
            && prev_word(items, idx).is_none_or(|p| !is_det_or_poss(&lowers[p]))
        {
            return Some(HomographRole::Verb);
        }
    }

    None
}
