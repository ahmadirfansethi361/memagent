"""Tokenising and a dependency-free embedder.

The default embedder hashes word unigrams and character trigrams into a sparse
vector. It is crude next to a neural model, but it is deterministic, fast, needs
no network, and is good enough to show what the memory layer itself adds. Any
object with ``embed(text) -> dict[int, float]`` can replace it.
"""

from __future__ import annotations

import math
import re
import zlib
from typing import Protocol

_WORD = re.compile(r"[a-z0-9']+")
STOPWORDS = frozenset(
    "a an the i me my mine you your we our is am are was were be been do does did to of in on at for with and or "
    "it this that what where who when how which there here now just so very really".split()
)


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOPWORDS]


class Embedder(Protocol):
    def embed(self, text: str) -> dict[int, float]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 1 << 18, char_n: int = 3) -> None:
        self.dim = dim
        self.char_n = char_n

    def _h(self, s: str) -> int:
        return zlib.crc32(s.encode()) % self.dim

    def embed(self, text: str) -> dict[int, float]:
        vec: dict[int, float] = {}
        toks = content_words(text)
        for t in toks:
            i = self._h("w:" + t)
            vec[i] = vec.get(i, 0.0) + 1.0
            padded = f"#{t}#"
            for j in range(len(padded) - self.char_n + 1):
                k = self._h("c:" + padded[j : j + self.char_n])
                vec[k] = vec.get(k, 0.0) + 0.3
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}


def cosine(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())
