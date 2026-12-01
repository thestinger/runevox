//! Implements the archive's dependency-free XXH64 checksum.

const PRIME_1: u64 = 11_400_714_785_074_694_791;
const PRIME_2: u64 = 14_029_467_366_897_019_727;
const PRIME_3: u64 = 1_609_587_929_392_839_161;
const PRIME_4: u64 = 9_650_029_242_287_828_579;
const PRIME_5: u64 = 2_870_177_450_012_600_261;

/// Returns the XXH64 digest with a zero seed.
pub(crate) fn xxh64(input: &[u8]) -> u64 {
    let mut offset = 0;
    let mut hash = if input.len() >= 32 {
        let mut lane_1 = PRIME_1.wrapping_add(PRIME_2);
        let mut lane_2 = PRIME_2;
        let mut lane_3 = 0;
        let mut lane_4 = 0_u64.wrapping_sub(PRIME_1);
        while offset <= input.len() - 32 {
            lane_1 = round(lane_1, read_u64(input, offset));
            lane_2 = round(lane_2, read_u64(input, offset + 8));
            lane_3 = round(lane_3, read_u64(input, offset + 16));
            lane_4 = round(lane_4, read_u64(input, offset + 24));
            offset += 32;
        }
        let merged = lane_1
            .rotate_left(1)
            .wrapping_add(lane_2.rotate_left(7))
            .wrapping_add(lane_3.rotate_left(12))
            .wrapping_add(lane_4.rotate_left(18));
        merge_round(
            merge_round(merge_round(merge_round(merged, lane_1), lane_2), lane_3),
            lane_4,
        )
    } else {
        PRIME_5
    };

    hash = hash.wrapping_add(input.len() as u64);
    while input.len() - offset >= 8 {
        hash ^= round(0, read_u64(input, offset));
        hash = hash
            .rotate_left(27)
            .wrapping_mul(PRIME_1)
            .wrapping_add(PRIME_4);
        offset += 8;
    }
    if input.len() - offset >= 4 {
        hash ^= u64::from(read_u32(input, offset)).wrapping_mul(PRIME_1);
        hash = hash
            .rotate_left(23)
            .wrapping_mul(PRIME_2)
            .wrapping_add(PRIME_3);
        offset += 4;
    }
    while offset < input.len() {
        hash ^= u64::from(input[offset]).wrapping_mul(PRIME_5);
        hash = hash.rotate_left(11).wrapping_mul(PRIME_1);
        offset += 1;
    }
    avalanche(hash)
}

/// Mixes one eight-byte lane into an XXH64 accumulator.
fn round(accumulator: u64, lane: u64) -> u64 {
    accumulator
        .wrapping_add(lane.wrapping_mul(PRIME_2))
        .rotate_left(31)
        .wrapping_mul(PRIME_1)
}

/// Merges one completed XXH64 lane accumulator.
fn merge_round(hash: u64, lane: u64) -> u64 {
    (hash ^ round(0, lane))
        .wrapping_mul(PRIME_1)
        .wrapping_add(PRIME_4)
}

/// Applies the final XXH64 avalanche.
fn avalanche(mut hash: u64) -> u64 {
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(PRIME_2);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(PRIME_3);
    hash ^ (hash >> 32)
}

/// Reads one little-endian 32-bit integer from a checked XXH64 lane.
fn read_u32(input: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        input[offset..offset + 4]
            .try_into()
            .expect("XXH64 lane is complete"),
    )
}

/// Reads one little-endian 64-bit integer from a checked XXH64 lane.
fn read_u64(input: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        input[offset..offset + 8]
            .try_into()
            .expect("XXH64 lane is complete"),
    )
}

#[cfg(test)]
mod tests {
    //! Verifies XXH64 against published zero-seed vectors.

    use super::xxh64;

    /// Checks the empty-input digest.
    #[test]
    fn hashes_empty_input() {
        assert_eq!(xxh64(b""), 0xef46_db37_51d8_e999);
    }

    /// Checks short-input digests that exercise the tail paths.
    #[test]
    fn hashes_short_inputs() {
        assert_eq!(xxh64(b"a"), 0xd24e_c4f1_a98c_6e5b);
        assert_eq!(xxh64(b"abc"), 0x44bc_2cf5_ad77_0999);
    }
}
