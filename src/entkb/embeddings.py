"""Text embedders.

The default is a deterministic feature-hashing embedder: no model download, no
network, identical vectors on every machine. That keeps the access-control
tests reproducible. It is a lexical baseline, not a semantic model - swap in a
real one through the `Embedder` protocol for production recall.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by for from has have how i in is it its of on or our that the "
    "their this to was we what when where which who will with you your do does can".split()
)


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _stem(word: str) -> str:
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOP]


class HashingEmbedder:
    """Signed feature hashing over word unigrams and bigrams, L2-normalised."""

    min_score = 0.0  # cosine is unreliable for one-word queries; see plausible()

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def plausible(self, query: str, text: str) -> bool:
        """Whether at least half of the query's words really occur in the hit.

        Two kinds of noise are removed. Hashing folds unrelated words into the
        same bucket now and then, which shows up as a match on a word the
        document never contained. And a single shared common word ("engineer")
        is enough to rank a document that has nothing to do with the question.
        Embedders without this method (semantic models) are trusted on their
        scores alone.
        """
        wanted = set(tokenize(query))
        if not wanted:
            return False
        return len(wanted & set(tokenize(text))) * 2 >= len(wanted)

    def _bump(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vec[index] += sign * weight

    def _embed_one(self, text: str) -> list[float]:
        tokens = tokenize(text)
        vec = [0.0] * self.dim
        counts: dict[str, int] = {}
        for tok in tokens:
            counts[tok] = counts.get(tok, 0) + 1
        for tok, count in counts.items():
            self._bump(vec, tok, 1.0 + math.log(count))
        for a, b in zip(tokens, tokens[1:]):
            self._bump(vec, f"{a}_{b}", 0.5)
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            # No usable tokens: a fixed unit vector keeps cosine distance defined.
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]
