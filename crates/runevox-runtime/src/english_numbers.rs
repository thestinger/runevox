//! Spells the English number forms consumed by the accepted lexicon policy.

const SMALL_CARDINALS: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const SMALL_ORDINALS: [&str; 20] = [
    "zeroth",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
];
const TENS_CARDINALS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const TENS_ORDINALS: [&str; 10] = [
    "",
    "",
    "twentieth",
    "thirtieth",
    "fortieth",
    "fiftieth",
    "sixtieth",
    "seventieth",
    "eightieth",
    "ninetieth",
];
const SCALES: [(u64, &str); 5] = [
    (1_000_000_000_000_000, "quadrillion"),
    (1_000_000_000_000, "trillion"),
    (1_000_000_000, "billion"),
    (1_000_000, "million"),
    (1_000, "thousand"),
];

/// Selects one accepted English rule-set behavior.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum NumberStyle {
    Cardinal,
    Ordinal,
    Year,
}

/// Spells one integer or ordinary decimal with accepted English forms.
pub(crate) fn number_to_words(number: &str, style: NumberStyle) -> Option<String> {
    if let Ok(integer) = number.parse::<i64>() {
        return Some(match style {
            NumberStyle::Cardinal => signed_cardinal(integer),
            NumberStyle::Ordinal => signed_ordinal(integer),
            NumberStyle::Year => signed_year(integer),
        });
    }
    if style != NumberStyle::Cardinal {
        return None;
    }
    decimal_cardinal(number)
}

/// Spells one signed cardinal integer.
fn signed_cardinal(number: i64) -> String {
    if number < 0 {
        format!("minus {}", cardinal(number.unsigned_abs()))
    } else {
        cardinal(number.unsigned_abs())
    }
}

/// Spells one signed ordinal integer.
fn signed_ordinal(number: i64) -> String {
    if number < 0 {
        format!("minus {}", ordinal(number.unsigned_abs()))
    } else {
        ordinal(number.unsigned_abs())
    }
}

/// Spells one signed year-style integer.
fn signed_year(number: i64) -> String {
    if number < 0 {
        format!("minus {}", year(number.unsigned_abs()))
    } else {
        year(number.unsigned_abs())
    }
}

/// Spells one nonnegative cardinal integer.
fn cardinal(number: u64) -> String {
    if number < 20 {
        return SMALL_CARDINALS[usize::try_from(number).expect("small cardinal fits usize")]
            .to_owned();
    }
    if number < 100 {
        let tens = TENS_CARDINALS[usize::try_from(number / 10).expect("tens fit usize")];
        return if number.is_multiple_of(10) {
            tens.to_owned()
        } else {
            format!("{tens}-{}", cardinal(number % 10))
        };
    }
    if number < 1_000 {
        let prefix = format!("{} hundred", cardinal(number / 100));
        return join_remainder(prefix, number % 100, cardinal);
    }
    for (scale, name) in SCALES {
        if number >= scale {
            let prefix = format!("{} {name}", cardinal(number / scale));
            return join_remainder(prefix, number % scale, cardinal);
        }
    }
    unreachable!("every u64 above one thousand matches a scale")
}

/// Spells one nonnegative ordinal integer.
fn ordinal(number: u64) -> String {
    if number < 20 {
        return SMALL_ORDINALS[usize::try_from(number).expect("small ordinal fits usize")]
            .to_owned();
    }
    if number < 100 {
        let tens = usize::try_from(number / 10).expect("tens fit usize");
        return if number.is_multiple_of(10) {
            TENS_ORDINALS[tens].to_owned()
        } else {
            format!("{}-{}", TENS_CARDINALS[tens], ordinal(number % 10))
        };
    }
    if number < 1_000 {
        return if number.is_multiple_of(100) {
            format!("{} hundredth", cardinal(number / 100))
        } else {
            format!(
                "{} hundred {}",
                cardinal(number / 100),
                ordinal(number % 100)
            )
        };
    }
    for (scale, name) in SCALES {
        if number >= scale {
            return if number.is_multiple_of(scale) {
                format!("{} {name}th", cardinal(number / scale))
            } else {
                format!(
                    "{} {name} {}",
                    cardinal(number / scale),
                    ordinal(number % scale)
                )
            };
        }
    }
    unreachable!("every u64 above one thousand matches a scale")
}

/// Spells one nonnegative integer with ICU's English year grouping.
fn year(number: u64) -> String {
    if number < 1_000 || number % 1_000 < 10 {
        return cardinal(number);
    }
    let high = number / 100;
    let low = number % 100;
    if low == 0 {
        format!("{} hundred", cardinal(high))
    } else if low < 10 {
        format!("{} oh-{}", cardinal(high), cardinal(low))
    } else {
        format!("{} {}", cardinal(high), cardinal(low))
    }
}

/// Spells one ordinary finite decimal while preserving significant digits.
fn decimal_cardinal(number: &str) -> Option<String> {
    let parsed = number.parse::<f64>().ok()?;
    if !parsed.is_finite() {
        return None;
    }
    let negative = number.starts_with('-');
    let unsigned = number.trim_start_matches(['-', '+']);
    let (integer, fraction) = unsigned.split_once('.')?;
    if integer.is_empty() && fraction.is_empty() {
        return None;
    }
    let integer = if integer.is_empty() { "0" } else { integer };
    let integer = integer.parse::<u64>().ok()?;
    let fraction = fraction.trim_end_matches('0');
    let mut result = if negative {
        format!("minus {}", cardinal(integer))
    } else {
        cardinal(integer)
    };
    if !fraction.is_empty() {
        result.push_str(" point");
        for digit in fraction.bytes() {
            if !digit.is_ascii_digit() {
                return None;
            }
            result.push(' ');
            result.push_str(SMALL_CARDINALS[usize::from(digit - b'0')]);
        }
    }
    Some(result)
}

/// Joins a scale prefix to an optional cardinal remainder.
fn join_remainder(prefix: String, remainder: u64, spell: fn(u64) -> String) -> String {
    if remainder == 0 {
        prefix
    } else {
        format!("{prefix} {}", spell(remainder))
    }
}

#[cfg(test)]
mod tests {
    //! Verifies representative ICU English cardinal, ordinal, and year forms.

    use super::{NumberStyle, number_to_words};

    /// Matches accepted cardinal and decimal word forms.
    #[test]
    fn spells_cardinals() {
        assert_eq!(
            number_to_words("1234567", NumberStyle::Cardinal).as_deref(),
            Some("one million two hundred thirty-four thousand five hundred sixty-seven")
        );
        assert_eq!(
            number_to_words("42.50", NumberStyle::Cardinal).as_deref(),
            Some("forty-two point five")
        );
        assert_eq!(
            number_to_words("-42", NumberStyle::Cardinal).as_deref(),
            Some("minus forty-two")
        );
    }

    /// Matches accepted irregular and scaled ordinal forms.
    #[test]
    fn spells_ordinals() {
        assert_eq!(
            number_to_words("21", NumberStyle::Ordinal).as_deref(),
            Some("twenty-first")
        );
        assert_eq!(
            number_to_words("1001", NumberStyle::Ordinal).as_deref(),
            Some("one thousand first")
        );
    }

    /// Matches accepted special grouping for four-digit years.
    #[test]
    fn spells_years() {
        assert_eq!(
            number_to_words("1905", NumberStyle::Year).as_deref(),
            Some("nineteen oh-five")
        );
        assert_eq!(
            number_to_words("2001", NumberStyle::Year).as_deref(),
            Some("two thousand one")
        );
        assert_eq!(
            number_to_words("2010", NumberStyle::Year).as_deref(),
            Some("twenty ten")
        );
    }
}
