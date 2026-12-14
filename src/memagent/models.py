"""Core data types."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Literal

Kind = Literal["episodic", "semantic", "summary"]

USER = "user"


@dataclass(frozen=True)
class Fact:
    """A (subject, predicate, object) triple extracted from a message."""

    subject: str
    predicate: str
    obj: str
    negated: bool = False  # e.g. "I don't work at Acme anymore"

    def key(self) -> tuple[str, str]:
        return (self.subject.lower(), self.predicate)

    def render(self) -> str:
        subj = "User" if self.subject == USER else self.subject
        pred = self.predicate.replace("_", " ")
        return f"{subj} {pred}: {self.obj}"


@dataclass
class MemoryItem:
    user_id: str
    kind: Kind
    text: str
    created_at: float
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    importance: float = 0.5
    access_count: int = 0
    last_access: float | None = None
    fact: Fact | None = None
    valid_to: float | None = None  # set when superseded or retracted
    superseded_by: str | None = None
    consolidated_into: str | None = None
    source_ids: list[str] = field(default_factory=list)

    @property
    def active(self) -> bool:
        return self.valid_to is None

    def to_row(self) -> dict:
        d = asdict(self)
        d["fact"] = asdict(self.fact) if self.fact else None
        return d

    @classmethod
    def from_row(cls, d: dict) -> MemoryItem:
        d = dict(d)
        if d.get("fact"):
            d["fact"] = Fact(**d["fact"])
        return cls(**d)


@dataclass
class Hit:
    item: MemoryItem
    score: float
    reasons: dict[str, float]


@dataclass
class AddResult:
    episode_id: str
    added: list[MemoryItem]
    superseded: list[MemoryItem]
    reinforced: list[MemoryItem]
