"""Deterministic SplitMix64 permutation helper retained for frozen research scripts."""


def permutation(n, seed):
    """Fisher-Yates; SplitMix64; rejection rather than biased modulo draws."""
    mask = (1 << 64) - 1
    state = seed
    rows = list(range(n))
    for i in range(n - 1, 0, -1):
        limit = (1 << 64) - ((1 << 64) % (i + 1))
        while True:
            state = (state + 0x9E3779B97F4A7C15) & mask
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            z ^= z >> 31
            if z < limit:
                break
        j = z % (i + 1)
        rows[i], rows[j] = rows[j], rows[i]
    return rows
