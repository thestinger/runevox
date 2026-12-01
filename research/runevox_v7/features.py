"""RuneVox v7 prosody features, phonological classes, unified voicing morphology, and A = S*L shared-knot operator.

Design guarantees:
- Exact parity with `PHONE_SYMBOLS` in `crates/runevox-model/src/text_frontend.rs`.
- Never modifies frozen `research/stage2_v3/` or `research/vocos_v4/`.
- Stress tokens (#156, #157) keep d=1 for alignment/timestamp stability but own NO F0/voicing/RMS knots;
  their single frame inherits smoothly from the adjacent acoustic phone via `A = S*L`.
- Shared boundary + midpoint knots `k in R^{2N+1}` over N acoustic phones make phone-boundary jumps
  and voicing-bleed spikes mathematically impossible.
"""
from __future__ import annotations

import math
import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F

from research.stage2_v3.features import (
    COMB_ST_MAX,
    COMB_ST_MIN,
    F0_MAX_HZ,
    F0_MIN_HZ,
    F0_REF_HZ,
    HOP_LENGTH,
    MAX_DURATION,
    PUNCT_IDS,
    SAMPLE_RATE,
    SPACE_ID,
    STRESS_IDS,
    VOCAB_SIZE,
    extract_phone_side_features as extract_base10_side_features,
    extract_word_spans,
    is_separator_phone,
    is_stress_phone,
)

# Exact copy of `PHONE_SYMBOLS` from `crates/runevox-model/src/text_frontend.rs` (index 0..177).
PHONE_SYMBOLS: str = (
    "_"
    + ";:,.!?¡¿—…\"«»“” "
    + "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    + "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘ"
    + "ɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞"
    + "↓↑→↗↘'̩'ᵻ"
    + "ᵊ"
)

# Phonological class IDs (8 classes, 0..7):
#   0 = pad, 1 = sep (space/punct), 2 = stress (#156, #157),
#   3 = vowel/diphthong/length, 4 = nasal, 5 = liquid/glide,
#   6 = voiced obstruent, 7 = voiceless obstruent / other
PCLASS_PAD = 0
PCLASS_SEP = 1
PCLASS_STRESS = 2
PCLASS_VOWEL = 3
PCLASS_NASAL = 4
PCLASS_SONORANT = 5
PCLASS_VOICED_OBST = 6
PCLASS_UNVOICED_OBST = 7
NUM_PHONE_CLASSES = 8

_VOWEL_CHARS = set("AEIOUaeiouɑɐɒæɔəɘɚɛɜɝɞɨɪøɵœɶʉʊʌɤᵻᵊːˑ˞")
_NASAL_CHARS = set("MNmnɱŋɳɲɴ")
_SONORANT_CHARS = set("LRWJYlrwjyɥɭɫɮʟɰɹɺɾɻʀʁɽʋʎ")
_VOICED_OBST_CHARS = set("BDGVZbdfgvzɓʙβɗɖðʤɡɠɢʛɦʝⱱɣʑʐʒʕʢ") - set("f")  # f is voiceless!
_STRESS_CHARS = set("ˈˌ")

# Punctuation group mapping for clause-final broadcast (6 classes):
#   0 = period/ellipsis (., …), 1 = comma (,), 2 = question (?, ¿),
#   3 = exclamation (!, ¡), 4 = colon/semicolon/dash (:, ;, —), 5 = quote/other/EOS
_PUNCT_PERIOD = set(".…")
_PUNCT_COMMA = set(",")
_PUNCT_QUESTION = set("?¿")
_PUNCT_EXCLAIM = set("!¡")
_PUNCT_COLON_SEMI = set(":;—")


def _build_phone_class_lut() -> np.ndarray:
    lut = np.full((VOCAB_SIZE,), PCLASS_UNVOICED_OBST, dtype=np.int64)
    lut[0] = PCLASS_PAD
    for idx, ch in enumerate(PHONE_SYMBOLS):
        if idx == 0:
            lut[idx] = PCLASS_PAD
        elif idx == SPACE_ID or idx in PUNCT_IDS:
            lut[idx] = PCLASS_SEP
        elif idx in STRESS_IDS or ch in _STRESS_CHARS:
            lut[idx] = PCLASS_STRESS
        elif ch in _VOWEL_CHARS:
            lut[idx] = PCLASS_VOWEL
        elif ch in _NASAL_CHARS:
            lut[idx] = PCLASS_NASAL
        elif ch in _SONORANT_CHARS:
            lut[idx] = PCLASS_SONORANT
        elif ch in _VOICED_OBST_CHARS:
            lut[idx] = PCLASS_VOICED_OBST
        else:
            lut[idx] = PCLASS_UNVOICED_OBST
    return lut


def _build_punct_group_lut() -> np.ndarray:
    """Map token id -> punctuation group in 0..5, or -1 if not punctuation."""
    lut = np.full((VOCAB_SIZE,), -1, dtype=np.int64)
    for idx in PUNCT_IDS:
        if idx < len(PHONE_SYMBOLS):
            ch = PHONE_SYMBOLS[idx]
            if ch in _PUNCT_PERIOD:
                lut[idx] = 0
            elif ch in _PUNCT_COMMA:
                lut[idx] = 1
            elif ch in _PUNCT_QUESTION:
                lut[idx] = 2
            elif ch in _PUNCT_EXCLAIM:
                lut[idx] = 3
            elif ch in _PUNCT_COLON_SEMI:
                lut[idx] = 4
            else:
                lut[idx] = 5
    return lut


PHONE_CLASS_LUT: np.ndarray = _build_phone_class_lut()
PUNCT_GROUP_LUT: np.ndarray = _build_punct_group_lut()

SIDE_FEAT_DIM_V7 = 22


def phone_classes_np(phone_ids: np.ndarray) -> np.ndarray:
    ids = np.clip(np.asarray(phone_ids, dtype=np.int64), 0, VOCAB_SIZE - 1)
    return PHONE_CLASS_LUT[ids]


def is_plain_space_phone_np(phone_ids: np.ndarray | list[int]) -> np.ndarray:
    """Inter-word space (#16) NOT immediately preceded by punctuation (1..15)."""
    ids = np.asarray(phone_ids, dtype=np.int64)
    out = ids == SPACE_ID
    if len(ids) > 1:
        prev_punct = (ids[:-1] >= 1) & (ids[:-1] <= 15)
        out[1:] &= ~prev_punct
    return out


def is_pause_sep_phone_np(phone_ids: np.ndarray | list[int]) -> np.ndarray:
    """True prosodic pause separator: punctuation (1..15) or space (#16) immediately after punctuation."""
    ids = np.asarray(phone_ids, dtype=np.int64)
    is_punct = (ids >= 1) & (ids <= 15)
    out = is_punct.copy()
    if len(ids) > 1:
        out[1:] |= (ids[1:] == SPACE_ID) & is_punct[:-1]
    return out


def is_plain_space_phone_torch(phones: torch.Tensor) -> torch.Tensor:
    """Batched torch version of `is_plain_space_phone_np` (`[B, P]` bool)."""
    out = phones == SPACE_ID
    if phones.shape[1] > 1:
        prev_punct = (phones[:, :-1] >= 1) & (phones[:, :-1] <= 15)
        out = out.clone()
        out[:, 1:] = out[:, 1:] & (~prev_punct)
    return out


def is_pause_sep_phone_torch(phones: torch.Tensor) -> torch.Tensor:
    """Batched torch version of `is_pause_sep_phone_np` (`[B, P]` bool)."""
    is_punct = (phones >= 1) & (phones <= 15)
    out = is_punct.clone()
    if phones.shape[1] > 1:
        out[:, 1:] = out[:, 1:] | ((phones[:, 1:] == SPACE_ID) & is_punct[:, :-1])
    return out


def extract_phone_side_features_v7(phone_ids: list[int] | np.ndarray) -> np.ndarray:
    """Compute 22 deterministic linguistic/prosodic features [P, 22] purely from `phone_ids`.

    Features 0..9: identical to Stage2V3 `extract_phone_side_features` (base 10).
    Features 10..21 (12 new prosodic structure features):
      10: normalized word index within utterance `(w_idx + 0.5) / n_words` (0 on sep)
      11: log1p(words since previous punctuation or start) / log1p(64)
      12: log1p(words to next punctuation or end) / log1p(64)
      13..18 (6-dim): following clause-ending punctuation class one-hot broadcast to every phone
                      in the clause: [period/…, comma, question, exclaim, colon/semi/dash, quote/EOS]
      19: word_has_primary_stress (1.0 for every phone in a word containing #156 — content vs function word proxy!)
      20: normalized vowel/syllable position within current word (0..1)
      21: is_pitch_bearing (1.0 for vowel/nasal/liquid/glide, 0.5 for voiced obst, 0.0 otherwise)
    """
    ids = np.asarray(phone_ids, dtype=np.int64)
    P = len(ids)
    out = np.zeros((P, SIDE_FEAT_DIM_V7), dtype=np.float32)
    if P == 0:
        return out

    out[:, :10] = extract_base10_side_features(ids)
    pcls = phone_classes_np(ids)
    spans = extract_word_spans(ids)
    n_words = len(spans)
    inv_log65 = 1.0 / math.log1p(64.0)

    # Identify punctuation token indices and their groups
    punct_groups = PUNCT_GROUP_LUT[np.clip(ids, 0, VOCAB_SIZE - 1)]

    # Broadcast following clause-ending punctuation group backwards across every phone
    cur_pgrp = 5  # EOS default
    for i in range(P - 1, -1, -1):
        if punct_groups[i] >= 0:
            cur_pgrp = int(punct_groups[i])
        out[i, 13 + cur_pgrp] = 1.0

    # Word-level position, words-since/to-punct, primary stress flag, syllable position
    if n_words > 0:
        # Map each word to whether a punctuation separates word w-1 and w
        punct_before_word = [False] * n_words
        for w_idx in range(1, n_words):
            prev_e = spans[w_idx - 1][1]
            cur_s = spans[w_idx][0]
            if (punct_groups[prev_e:cur_s] >= 0).any():
                punct_before_word[w_idx] = True

        words_since = [0] * n_words
        c = 0
        for w_idx in range(n_words):
            if w_idx == 0 or punct_before_word[w_idx]:
                c = 0
            else:
                c += 1
            words_since[w_idx] = c

        words_to = [0] * n_words
        c = 0
        for w_idx in range(n_words - 1, -1, -1):
            if w_idx == n_words - 1 or punct_before_word[w_idx + 1]:
                c = 0
            else:
                c += 1
            words_to[w_idx] = c

        for w_idx, (s, e) in enumerate(spans):
            out[s:e, 10] = (float(w_idx) + 0.5) / float(n_words)
            out[s:e, 11] = math.log1p(float(words_since[w_idx])) * inv_log65
            out[s:e, 12] = math.log1p(float(words_to[w_idx])) * inv_log65
            if (ids[s:e] == 156).any():
                out[s:e, 19] = 1.0
            # Syllable index within word (increment at each vowel cluster start)
            syl_idx = np.zeros(e - s, dtype=np.float32)
            cur_syl = 0
            in_v = False
            for j in range(e - s):
                is_v = pcls[s + j] == PCLASS_VOWEL
                if is_v and not in_v:
                    cur_syl += 1
                in_v = is_v
                syl_idx[j] = float(max(cur_syl, 1))
            n_syl = float(max(cur_syl, 1))
            out[s:e, 20] = (syl_idx - 0.5) / n_syl

    # Pitch-bearing indicator
    out[:, 21] = np.where(
        (pcls == PCLASS_VOWEL) | (pcls == PCLASS_NASAL) | (pcls == PCLASS_SONORANT),
        1.0,
        np.where(pcls == PCLASS_VOICED_OBST, 0.5, 0.0),
    ).astype(np.float32)
    return out


def apply_voicing_morphology_np(
    v_bool: np.ndarray,
    min_voiced_run: int = 2,
    max_uv_gap: int = 2,
) -> np.ndarray:
    """Unified voicing morphology M(.) used identically on training targets and inference predictions.

    1. Drop isolated voiced islands shorter than `min_voiced_run` frames (kills 0-1-0 voicing spikes!).
    2. Fill interior unvoiced gaps <= `max_uv_gap` frames flanked by voiced runs (kills 1-0-1/1-00-1 cracks!).
    """
    v = np.asarray(v_bool, dtype=np.bool_).copy()
    T = len(v)
    if T == 0:
        return v

    # 1. Fill 1..max_uv_gap unvoiced holes strictly inside voiced speech first?
    # Better: drop isolated 1-frame voiced spikes FIRST so they don't bridge across gaps, then fill gaps!
    i = 0
    while i < T:
        if v[i]:
            j = i
            while j < T and v[j]:
                j += 1
            if (j - i) < min_voiced_run:
                v[i:j] = False
            i = j
        else:
            i += 1

    i = 0
    while i < T:
        if not v[i]:
            j = i
            while j < T and not v[j]:
                j += 1
            if 1 <= (j - i) <= max_uv_gap and i > 0 and j < T and v[i - 1] and v[j]:
                v[i:j] = True
            i = j
        else:
            i += 1
    return v


def build_acoustic_knot_spans(
    phones: np.ndarray,
    durations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition [0, T] into N contiguous spans for acoustic phones (excluding stress #156/#157).

    Stress tokens keep d=1 in `durations` (preserving exact frame alignment and word ranges),
    while their 1 frame is absorbed into the following acoustic phone's knot span (or preceding
    if trailing), so stress tokens NEVER emit independent F0/RMS knots.

    Returns:
      ac_indices: [N] int64 indices into original `phones` (all `~is_stress`)
      span_starts: [N] float64 start frame edge of each acoustic span (span_starts[0] == 0.0)
      span_ends:   [N] float64 end frame edge of each acoustic span (span_ends[-1] == float(T))
    """
    p = np.asarray(phones, dtype=np.int64)
    d = np.asarray(durations, dtype=np.int64)
    stress = is_stress_phone(p)
    ac_idx = np.flatnonzero(~stress)
    T = int(d.sum())
    if len(ac_idx) == 0:
        # Pathological stress-only sequence: fall back to single span
        return np.array([0], dtype=np.int64), np.array([0.0]), np.array([float(T)])

    N = len(ac_idx)
    span_d = np.zeros(N, dtype=np.int64)
    # Assign each phone i to nearest following acoustic phone (or last acoustic phone if trailing)
    ac_pos = 0
    for i in range(len(p)):
        while ac_pos < N - 1 and ac_idx[ac_pos] < i:
            ac_pos += 1
        span_d[ac_pos] += int(d[i])
    ends = np.cumsum(span_d, dtype=np.float64)
    starts = np.concatenate([[0.0], ends[:-1]])
    return ac_idx, starts, ends


def build_knot_render_matrix_np(
    phones: np.ndarray,
    durations: np.ndarray,
    smooth: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact linear rendering matrix A = S @ L of shape [T, 2*N + 1] and acoustic phone indices [N].

    Knot times over N acoustic spans [s_i, e_i]:
      tau_{2i}   = s_i               (shared phone start boundary)
      tau_{2i+1} = 0.5 * (s_i + e_i) (acoustic phone midpoint)
      tau_{2N}   = T                 (final utterance boundary)

    `L` linearly interpolates these `2N+1` knots at frame centers `t + 0.5`.
    `S` applies binomial `[1, 4, 6, 4, 1] / 16` smoothing with edge replication (sigma ~ 1 frame).
    """
    ac_idx, starts, ends = build_acoustic_knot_spans(phones, durations)
    N = len(ac_idx)
    T = int(round(float(ends[-1])))
    K = 2 * N + 1
    if T == 0:
        return np.zeros((0, K), dtype=np.float64), ac_idx

    taus = np.empty(K, dtype=np.float64)
    taus[0 : 2 * N : 2] = starts
    taus[1 : 2 * N : 2] = 0.5 * (starts + ends)
    taus[2 * N] = float(T)

    centers = np.arange(T, dtype=np.float64) + 0.5
    # Piecewise linear interpolation matrix L [T, K]
    L = np.zeros((T, K), dtype=np.float64)
    right = np.searchsorted(taus, centers, side="right")
    right = np.clip(right, 1, K - 1)
    left = right - 1
    denom = np.maximum(taus[right] - taus[left], 1e-9)
    alpha = np.clip((centers - taus[left]) / denom, 0.0, 1.0)
    rows = np.arange(T)
    L[rows, left] = 1.0 - alpha
    L[rows, right] += alpha

    if not smooth or T < 3:
        return L, ac_idx

    # Binomial [1, 4, 6, 4, 1] / 16 with edge replication
    ker = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
    pad_L = np.pad(L, ((2, 2), (0, 0)), mode="edge")
    A = (
        ker[0] * pad_L[0:T]
        + ker[1] * pad_L[1 : T + 1]
        + ker[2] * pad_L[2 : T + 2]
        + ker[3] * pad_L[3 : T + 3]
        + ker[4] * pad_L[4 : T + 4]
    )
    return A, ac_idx


def render_shared_knots_np(
    knots_k: np.ndarray,
    phones: np.ndarray,
    durations: np.ndarray,
    smooth: bool = True,
) -> np.ndarray:
    """Fast O(T) NumPy renderer matching `A @ knots_k` to <= 1e-6 (identical to Rust runtime!)."""
    ac_idx, starts, ends = build_acoustic_knot_spans(phones, durations)
    N = len(ac_idx)
    T = int(round(float(ends[-1])))
    K = 2 * N + 1
    k = np.asarray(knots_k, dtype=np.float64)
    assert len(k) == K, f"Expected {K} knots, got {len(k)}"
    if T == 0:
        return np.zeros((0,), dtype=np.float32)

    taus = np.empty(K, dtype=np.float64)
    taus[0 : 2 * N : 2] = starts
    taus[1 : 2 * N : 2] = 0.5 * (starts + ends)
    taus[2 * N] = float(T)

    centers = np.arange(T, dtype=np.float64) + 0.5
    y = np.interp(centers, taus, k)
    if smooth and T >= 3:
        yp = np.pad(y, (2, 2), mode="edge")
        y = (yp[0:T] + 4.0 * yp[1 : T + 1] + 6.0 * yp[2 : T + 2] + 4.0 * yp[3 : T + 3] + yp[4 : T + 4]) / 16.0
    return y.astype(np.float32)


def render_shared_knots_torch(
    knots_k: torch.Tensor,
    phones_np: np.ndarray,
    durations_np: np.ndarray,
    smooth: bool = True,
) -> torch.Tensor:
    """Differentiable O(T) PyTorch renderer for 1 utterance (`knots_k: [2N+1] -> [T]`)."""
    ac_idx, starts, ends = build_acoustic_knot_spans(phones_np, durations_np)
    N = len(ac_idx)
    T = int(round(float(ends[-1])))
    K = 2 * N + 1
    if T == 0:
        return knots_k.new_zeros((0,))
    taus = np.empty(K, dtype=np.float64)
    taus[0 : 2 * N : 2] = starts
    taus[1 : 2 * N : 2] = 0.5 * (starts + ends)
    taus[2 * N] = float(T)
    centers = np.arange(T, dtype=np.float64) + 0.5
    right = np.clip(np.searchsorted(taus, centers, side="right"), 1, K - 1)
    left = right - 1
    alpha = np.clip((centers - taus[left]) / np.maximum(taus[right] - taus[left], 1e-9), 0.0, 1.0)
    dev = knots_k.device
    li = torch.from_numpy(left).to(dev)
    ri = torch.from_numpy(right).to(dev)
    al = torch.from_numpy(alpha.astype(np.float32)).to(dev)
    y = (1.0 - al) * knots_k[li].float() + al * knots_k[ri].float()
    if smooth and T >= 3:
        yp = F.pad(y[None, None, :], (2, 2), mode="replicate")[0, 0]
        y = (yp[0:T] + 4.0 * yp[1 : T + 1] + 6.0 * yp[2 : T + 2] + 4.0 * yp[3 : T + 3] + yp[4 : T + 4]) / 16.0
    return y


def make_continuous_f0_target_np(
    f0_st: np.ndarray,
    voiced: np.ndarray,
    conf: np.ndarray,
    max_bridge_gap: int = 25,
    gap_weight: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build continuous frame F0 target `f_tilde[T]` + confidence weights `w[T]` + utterance median `mu_u`.

    - Voiced frames: `f_tilde = f0_st`, `w = conf` (clamped >= 0).
    - Short interior unvoiced gaps (<= max_bridge_gap): linear semitone bridge, `w = gap_weight`.
    - Long pauses & outer unvoiced margins: held at nearest voiced F0 (or `mu_u`), `w = 0.0`.
    """
    f = np.asarray(f0_st, dtype=np.float64)
    v = np.asarray(voiced, dtype=np.bool_)
    c = np.asarray(conf, dtype=np.float64)
    T = len(f)
    v_idx = np.flatnonzero(v & (c > 0.05))
    if len(v_idx) == 0:
        v_idx = np.flatnonzero(v)
    if len(v_idx) == 0:
        return np.full((T,), 22.5, dtype=np.float64), np.zeros((T,), dtype=np.float64), 22.5

    mu_u = float(np.median(f[v_idx]))
    f_tilde = np.interp(np.arange(T, dtype=np.float64), v_idx.astype(np.float64), f[v_idx])
    w = np.zeros(T, dtype=np.float64)
    w[v] = np.clip(c[v], 0.0, 1.0)

    # Mark interior gaps <= max_bridge_gap with small positive weight so knots bridge smoothly
    i = 0
    while i < T:
        if not v[i]:
            j = i
            while j < T and not v[j]:
                j += 1
            if i > 0 and j < T and (j - i) <= max_bridge_gap:
                w[i:j] = float(gap_weight)
            i = j
        else:
            i += 1
    return f_tilde, w, mu_u


def fit_shared_knots_ls_np(
    target_frame: np.ndarray,
    weights_frame: np.ndarray,
    phones: np.ndarray,
    durations: np.ndarray,
    prior_val: float,
    lambda_d2: float = 0.05,
    lambda_0: float = 1e-4,
    smooth: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact banded ridge least-squares fit of shared boundary+midpoint knots `k* in R^{2N+1}`.

    Minimizes: sum_t w_t ((A k)_t - y_t)^2 + lambda_d2 ||D_2 k||^2 + lambda_0 ||k - prior_val||^2.
    Returns:
      k_star:   [2N+1] float32 optimal knot values
      knot_w:   [2N+1] float32 per-knot effective observation mass (`A^T w`)
      ac_idx:   [N] int64 acoustic phone indices
    """
    A, ac_idx = build_knot_render_matrix_np(phones, durations, smooth=smooth)
    T, K = A.shape
    y = np.asarray(target_frame, dtype=np.float64)[:T]
    w = np.asarray(weights_frame, dtype=np.float64)[:T]

    Aw = A * w[:, None]
    H = A.T @ Aw  # [K, K] symmetric positive semidefinite
    rhs = Aw.T @ y + float(lambda_0) * float(prior_val)
    H[np.arange(K), np.arange(K)] += float(lambda_0)

    if K >= 3 and lambda_d2 > 0.0:
        D2 = np.zeros((K - 2, K), dtype=np.float64)
        idx = np.arange(K - 2)
        D2[idx, idx] = 1.0
        D2[idx, idx + 1] = -2.0
        D2[idx, idx + 2] = 1.0
        H += float(lambda_d2) * (D2.T @ D2)

    k_star = scipy.linalg.solve(H, rhs, assume_a="pos")
    knot_w = A.T @ w
    return k_star.astype(np.float32), knot_w.astype(np.float32), ac_idx
