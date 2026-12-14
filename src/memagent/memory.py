"""The memory layer: write path, read path, consolidation and forgetting.

Write path (``add``)
    message -> episodic memory -> extracted facts -> conflict resolution
    (supersede / reinforce / retract) -> semantic memory with validity windows.

Read path (``search``)
    query -> intent (which predicates it asks about) + entity graph hops
    -> candidates (active facts, summaries, episodes)
    -> score = similarity + recency decay + importance + usage + intent match.

Maintenance (``consolidate``)
    clusters old small-talk episodes into summaries, then forgets episodes whose
    retention has decayed below a threshold. Facts are never silently dropped:
    a fact only stops being active when a newer one supersedes it, and its
    history stays queryable.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from .extract import OPPOSITES, SINGLE_VALUED, Extractor, RuleExtractor
from .models import USER, AddResult, Fact, Hit, MemoryItem
from .store import SQLiteStore
from .text import Embedder, HashingEmbedder, content_words, cosine

DAY = 86_400.0

_INTENTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b(live|living|lives|based|city|town|moved|move|home)\b"), "lives_in"),
    (re.compile(r"\b(work|works|working|employer|company|job at)\b"), "works_at"),
    (re.compile(r"\b(role|title|work as|what do i do|profession)\b"), "job_title"),
    (re.compile(r"\bname\b"), "name"),
    (re.compile(r"\ballerg"), "allergic_to"),
    (re.compile(r"\b(like|likes|love|enjoy|into)\b"), "likes"),
    (re.compile(r"\b(dislike|hate|can't stand)\b"), "dislikes"),
    (re.compile(r"\b(old|age)\b"), "age"),
]
_RELATIONS = {
    "sister": "sister",
    "brother": "brother",
    "partner": "partner",
    "wife": "partner",
    "husband": "partner",
    "manager": "manager",
    "boss": "manager",
    "dog": "pet",
    "cat": "pet",
    "pet": "pet",
}
_FAV = re.compile(r"\bfav(?:ou?rite) ([a-z]+(?: [a-z]+)?)")


@dataclass
class Weights:
    similarity: float = 0.45
    recency: float = 0.15
    importance: float = 0.10
    usage: float = 0.05
    intent: float = 0.60
    graph: float = 0.70


class Memory:
    def __init__(
        self,
        path: str = ":memory:",
        embedder: Embedder | None = None,
        extractor: Extractor | None = None,
        half_life_days: float = 30.0,
        weights: Weights | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store = SQLiteStore(path)
        self.embedder = embedder or HashingEmbedder()
        self.extractor = extractor or RuleExtractor()
        self.half_life = half_life_days * DAY
        self.w = weights or Weights()
        self.clock = clock
        self._vecs: dict[str, dict[int, float]] = {}

    # ------------------------------------------------------------------ write
    def add(self, text: str, user_id: str = "default", ts: float | None = None) -> AddResult:
        now = ts if ts is not None else self.clock()
        facts = self.extractor.extract(text)
        episode = MemoryItem(user_id, "episodic", text, now, importance=0.8 if facts else _small_talk_importance(text))
        self.store.put(episode)

        added, superseded, reinforced = [], [], []
        active = [m for m in self.store.list(user_id, "semantic") if m.active]
        for f in facts:
            same = [m for m in active if m.fact and m.fact.key() == f.key()]
            if f.negated:  # retraction: close the matching active fact, store nothing new
                for m in same:
                    if m.fact.obj.lower() == f.obj.lower():
                        self._close(m, now, by=episode.id)
                        superseded.append(m)
                continue

            dup = next((m for m in same if m.fact.obj.lower() == f.obj.lower()), None)
            if dup:
                dup.access_count += 1
                dup.importance = min(1.0, dup.importance + 0.1)
                dup.source_ids.append(episode.id)
                self.store.put(dup)
                reinforced.append(dup)
                continue

            item = MemoryItem(user_id, "semantic", f.render(), now, importance=0.9, fact=f, source_ids=[episode.id])
            losers = []
            if f.predicate in SINGLE_VALUED:
                losers = same
            if f.predicate in OPPOSITES:
                opp = (f.subject.lower(), OPPOSITES[f.predicate])
                losers += [m for m in active if m.fact and m.fact.key() == opp and m.fact.obj.lower() == f.obj.lower()]
            for m in losers:
                self._close(m, now, by=item.id)
                superseded.append(m)
                active.remove(m)
            self.store.put(item)
            active.append(item)
            added.append(item)
        return AddResult(episode.id, added, superseded, reinforced)

    def _close(self, m: MemoryItem, now: float, by: str) -> None:
        m.valid_to = now
        m.superseded_by = by
        self.store.put(m)

    # ------------------------------------------------------------------- read
    def search(
        self, query: str, user_id: str = "default", k: int = 5, include_history: bool = False, touch: bool = True
    ) -> list[Hit]:
        now = self.clock()
        q = query.lower()
        qv = self.embedder.embed(query)
        intents = _intents(q)
        items = [m for m in self.store.list(user_id) if m.consolidated_into is None]
        facts = [m for m in items if m.kind == "semantic" and (m.active or include_history)]
        graph_ids, anchored = self._graph_hits(q, intents, [m for m in facts if m.active])

        hits = []
        for m in items:
            if m.kind == "semantic" and not (m.active or include_history):
                continue
            r = {
                "similarity": self.w.similarity * cosine(qv, self._vec(m)),
                "recency": self.w.recency * 0.5 ** ((now - m.created_at) / self.half_life),
                "importance": self.w.importance * m.importance,
                "usage": self.w.usage * min(1.0, math.log1p(m.access_count) / 3),
            }
            if m.fact and m.fact.subject == USER and m.fact.predicate in intents and not anchored:
                r["intent"] = self.w.intent
            if m.id in graph_ids:
                r["graph"] = self.w.graph
            if m.kind == "episodic":  # raw turns are evidence, facts are answers
                r = {key: v * 0.8 for key, v in r.items()}
            if not m.active:
                r["superseded"] = -0.3
            hits.append(Hit(m, sum(r.values()), r))

        hits.sort(key=lambda h: h.score, reverse=True)
        top = hits[:k]
        if touch:
            for h in top:
                h.item.access_count += 1
                h.item.last_access = now
                self.store.put(h.item)
        return top

    def _graph_hits(self, q: str, intents: set[str], facts: list[MemoryItem]) -> tuple[set[str], bool]:
        """One or two hops over the fact graph: 'where does my sister live' -> sister=Sarah -> Sarah lives_in."""
        out: set[str] = set()
        people: dict[str, list[MemoryItem]] = {}
        for m in facts:
            people.setdefault(m.fact.subject.lower(), []).append(m)

        anchors = []
        for word, rel in _RELATIONS.items():
            if re.search(rf"\bmy {word}\b", q):
                for m in people.get(USER, []):
                    if m.fact.predicate == rel:
                        out.add(m.id)
                        anchors.append(m.fact.obj.lower())
        anchors += [name for name in people if name != USER and re.search(rf"\b{re.escape(name)}\b", q)]
        for name in anchors:
            for m in people.get(name, []):
                if not intents or m.fact.predicate in intents:
                    out.add(m.id)
        return out, bool(anchors)

    def _vec(self, m: MemoryItem) -> dict[int, float]:
        v = self._vecs.get(m.id)
        if v is None:
            v = self._vecs[m.id] = self.embedder.embed(m.text)
        return v

    # ---------------------------------------------------------------- helpers
    def facts(self, user_id: str = "default", include_history: bool = False) -> list[MemoryItem]:
        return [m for m in self.store.list(user_id, "semantic") if m.active or include_history]

    def profile(self, user_id: str = "default") -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for m in self.facts(user_id):
            if m.fact.subject == USER:
                out.setdefault(m.fact.predicate, []).append(m.fact.obj)
        return out

    def history(self, predicate: str, user_id: str = "default", subject: str = USER) -> list[MemoryItem]:
        return [
            m
            for m in self.facts(user_id, include_history=True)
            if m.fact.predicate == predicate and m.fact.subject.lower() == subject.lower()
        ]

    def context(self, query: str, user_id: str = "default", k: int = 6, max_chars: int = 1200) -> str:
        """A compact block to paste into a system prompt."""
        lines, used = [], 0
        for h in self.search(query, user_id, k=k):
            line = f"- {h.item.text}"
            if used + len(line) > max_chars:
                break
            lines.append(line)
            used += len(line)
        return "Known about the user:\n" + "\n".join(lines) if lines else ""

    def forget(self, user_id: str, item_id: str | None = None, predicate: str | None = None) -> int:
        """Hard delete, for user requests ("forget where I work") and data-protection erasure."""
        n = 0
        for m in self.store.list(user_id):
            if (
                item_id is None
                and predicate is None
                or m.id == item_id
                or (predicate and m.fact and m.fact.predicate == predicate)
            ):
                self.store.delete(m.id)
                self._vecs.pop(m.id, None)
                n += 1
        return n

    # ------------------------------------------------------------ maintenance
    def retention(self, m: MemoryItem, now: float | None = None) -> float:
        now = now if now is not None else self.clock()
        last = max(m.created_at, m.last_access or 0)
        return m.importance * 0.5 ** ((now - last) / self.half_life) + 0.1 * math.log1p(m.access_count)

    def consolidate(
        self, user_id: str = "default", min_age_days: float = 7, cluster_sim: float = 0.3, forget_below: float = 0.05
    ) -> dict[str, int]:
        now = self.clock()
        old = [
            m
            for m in self.store.list(user_id, "episodic")
            if m.consolidated_into is None and now - m.created_at >= min_age_days * DAY
        ]
        small_talk = [m for m in old if not self.extractor.extract(m.text)]

        clusters: list[list[MemoryItem]] = []
        for m in small_talk:
            for c in clusters:
                if cosine(self._vec(m), self._vec(c[0])) >= cluster_sim:
                    c.append(m)
                    break
            else:
                clusters.append([m])

        summaries = 0
        for c in clusters:
            if len(c) < 2:
                continue
            topics = [w for w, _ in Counter(w for m in c for w in content_words(m.text)).most_common(5)]
            text = f'Talked about {", ".join(topics)} ({len(c)} messages). e.g. "{c[0].text[:120]}"'
            s = MemoryItem(user_id, "summary", text, max(m.created_at for m in c), importance=0.4)
            s.source_ids = [m.id for m in c]
            self.store.put(s)
            for m in c:
                m.consolidated_into = s.id
                self.store.put(m)
            summaries += 1

        forgotten = 0
        for m in self.store.list(user_id, "episodic"):
            if now - m.created_at >= min_age_days * DAY and self.retention(m, now) < forget_below:
                self.store.delete(m.id)
                self._vecs.pop(m.id, None)
                forgotten += 1
        return {
            "clusters": summaries,
            "consolidated": sum(len(c) for c in clusters if len(c) > 1),
            "forgotten": forgotten,
        }


def _intents(q: str) -> set[str]:
    out = {pred for pat, pred in _INTENTS if pat.search(q)}
    for m in _FAV.finditer(q):
        out.add("favourite_" + "_".join(m.group(1).split()))
    if "job_title" in out:
        out.discard("works_at")
    return out


def _small_talk_importance(text: str) -> float:
    return min(0.5, 0.15 + len(content_words(text)) / 60)


def answer_from(hits: list[Hit], query: str) -> str | None:
    """Pick the object of the best matching fact. Used by the eval and the CLI demo."""
    intents = _intents(query.lower())
    for h in hits:
        f = h.item.fact
        if f and h.item.active and (not intents or f.predicate in intents):
            return f.obj
    return None


__all__ = ["Memory", "Weights", "Fact", "answer_from"]
