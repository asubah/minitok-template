"""BONUS — Byte-Pair Encoding from scratch (+2% course-total bonus).

Standard library ONLY in this module (tiktoken is for Part B comparisons,
not here). Implement:

  train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]
      Learn `num_merges` merge rules from the corpus. Start from the
      character-level vocabulary; repeatedly merge the most frequent
      adjacent pair; record rules in order. Ties: deterministic (e.g.,
      lexicographically smallest pair first).

  encode(text: str, merges: list[tuple[str, str]]) -> list[str]
      Apply merge rules in training order to `text` (start from its
      character sequence) and return the final token list.

  decode(tokens: list[str]) -> str
      Inverse of encode (concatenation).

Autograded by tests/test_bpe_bonus.py. Keep the exact signatures above.
"""

from __future__ import annotations

from collections import Counter


def _merge_pair(seq: list[str], pair: tuple[str, str]) -> list[str]:
    """Replace every non-overlapping occurrence of `pair` (left to right)
    in `seq` with the single merged token pair[0] + pair[1]."""
    first, second = pair
    merged = first + second
    out: list[str] = []
    i = 0
    while i < len(seq):
        if i + 1 < len(seq) and seq[i] == first and seq[i + 1] == second:
            out.append(merged)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]:
    """Learn up to `num_merges` merge rules, in the order they were learned.

    Each round: count adjacent token pairs, pick the most frequent one
    (ties -> lexicographically smallest pair), merge it everywhere, and
    record it. Stops early if there is nothing left to merge.
    """
    seq = list(corpus)                       # start at character level
    merges: list[tuple[str, str]] = []

    for _ in range(num_merges):
        counts = Counter(zip(seq, seq[1:]))  # adjacent pair frequencies
        if not counts:                       # fewer than 2 tokens left
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append(best)
        seq = _merge_pair(seq, best)

    return merges


def encode(text: str, merges: list[tuple[str, str]]) -> list[str]:
    """Tokenize `text` by applying each merge rule, in training order."""
    seq = list(text)
    for pair in merges:
        seq = _merge_pair(seq, pair)
    return seq


def decode(tokens: list[str]) -> str:
    """Inverse of encode: concatenate the tokens."""
    return "".join(tokens)