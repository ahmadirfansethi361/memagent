"""Turn chat messages into facts.

Two extractors share one interface:

* ``RuleExtractor``: regex patterns for common first-person statements. No
  network, deterministic, used in tests and the offline eval.
* ``LLMExtractor``: asks any OpenAI-compatible chat endpoint for JSON triples,
  then validates them. Use it when the phrasing in your traffic is too varied
  for rules.
"""

from __future__ import annotations

import json
import os
import re
from typing import Protocol

from .models import USER, Fact

# Predicates where a new value replaces the old one. Everything else can hold
# several values at once (likes, allergies, ...).
SINGLE_VALUED = frozenset(
    {"name", "lives_in", "works_at", "job_title", "age", "partner", "sister", "brother", "manager", "pet"}
)
OPPOSITES = {"likes": "dislikes", "dislikes": "likes"}

_STOP = (
    r"(?=\s+(?:and|but|because|since|so|now|these days|nowadays|anymore|as well|too|also|again|recently"
    r"|last|this|next|yesterday|today|for|on|with|from|after|before|near|in the|at the|in \d{4})\b|[.,;!?]|$)"
)
_OBJ = r"(?P<obj>[A-Za-z0-9][\w'&\- ]*?)" + _STOP
_NAME = r"(?P<name>[A-Z][a-z]+(?: [A-Z][a-z]+)?)"
_RELS = "sister|brother|partner|wife|husband|manager|dog|cat"


def _first(pred: str, pattern: str, negated: bool = False):
    return (re.compile(pattern, re.IGNORECASE), pred, negated)


FIRST_PERSON = [
    _first("name", r"\bmy name is " + _OBJ),
    _first("name", r"\bcall me " + _OBJ),
    _first("lives_in", r"\bi (?:now )?(?:live|am living|'m living) in " + _OBJ),
    _first("lives_in", r"\bi(?:'ve| have)? (?:just )?(?:moved|relocated) to " + _OBJ),
    _first("lives_in", r"\bi(?:'m| am) (?:now )?based in " + _OBJ),
    _first("lives_in", r"\bi (?:don't|do not|no longer) live in " + _OBJ, True),
    _first("works_at", r"\bi (?:now )?work (?:at|for) " + _OBJ),
    _first("works_at", r"\bi(?:'ve| have)? (?:just )?(?:joined|started at|started working at) " + _OBJ),
    _first("works_at", r"\bi (?:left|quit) " + _OBJ, True),
    _first("works_at", r"\bi (?:don't|do not|no longer) work (?:at|for) " + _OBJ, True),
    _first("job_title", r"\bi work as (?:an? )?" + _OBJ),
    _first("job_title", r"\bmy (?:job|role|title) is (?:an? )?" + _OBJ),
    _first("likes", r"\bi (?:really )?(?:like|love|enjoy) " + _OBJ),
    _first("dislikes", r"\bi (?:really )?(?:don't like|do not like|hate|dislike|can't stand) " + _OBJ),
    _first("allergic_to", r"\bi(?:'m| am) allergic to " + _OBJ),
    _first("age", r"\bi(?:'m| am) (?P<obj>\d{1,3}) (?:years old|now)\b"),
]
FAVOURITE = re.compile(r"\bmy fav(?:ou?rite) (?P<thing>[a-z ]+?) is (?:now )?" + _OBJ, re.IGNORECASE)
RELATION = re.compile(r"\bmy (?P<rel>" + _RELS + r")(?:'s name)? is (?:called |named )?" + _NAME + r"\b", re.IGNORECASE)
RELATION_INLINE = re.compile(r"\b[Mm]y (?P<rel>" + _RELS + r"),? " + _NAME + r",? ")
THIRD_PERSON = [
    (re.compile(_NAME + r" (?:now )?lives in " + _OBJ), "lives_in"),
    (re.compile(_NAME + r" (?:just )?moved to " + _OBJ), "lives_in"),
    (re.compile(_NAME + r" (?:now )?works (?:at|for) " + _OBJ), "works_at"),
]
_REL_NORMAL = {"wife": "partner", "husband": "partner", "dog": "pet", "cat": "pet"}
_NOT_NAMES = {"I", "My", "We", "The", "It", "She", "He", "They", "Today", "Yesterday"}


def _clean(obj: str) -> str:
    obj = re.sub(r"^(?:the|a|an)\s+", "", obj.strip(), flags=re.IGNORECASE)
    return obj.strip(" '\"").rstrip(".")


class Extractor(Protocol):
    def extract(self, text: str) -> list[Fact]: ...


class RuleExtractor:
    def extract(self, text: str) -> list[Fact]:
        facts: list[Fact] = []
        seen: set[tuple] = set()

        def add(f: Fact) -> None:
            k = (f.subject.lower(), f.predicate, f.obj.lower(), f.negated)
            if f.obj and k not in seen:
                seen.add(k)
                facts.append(f)

        for m in RELATION.finditer(text):
            rel = _REL_NORMAL.get(m["rel"].lower(), m["rel"].lower())
            add(Fact(USER, rel, m["name"]))
        for m in RELATION_INLINE.finditer(text):
            rel = _REL_NORMAL.get(m["rel"].lower(), m["rel"].lower())
            add(Fact(USER, rel, m["name"]))
        for pat, pred, neg in FIRST_PERSON:
            for m in pat.finditer(text):
                add(Fact(USER, pred, _clean(m["obj"]), negated=neg))
        for m in FAVOURITE.finditer(text):
            thing = "_".join(m["thing"].lower().split())
            add(Fact(USER, f"favourite_{thing}", _clean(m["obj"])))
        for pat, pred in THIRD_PERSON:
            for m in pat.finditer(text):
                if m["name"].split()[0] not in _NOT_NAMES:
                    add(Fact(m["name"], pred, _clean(m["obj"])))
        return facts


_PROMPT = """Extract durable facts about the user (and people they mention) from the message.
Return JSON: {"facts": [{"subject": "user" or a person's name, "predicate": snake_case,
"object": string, "negated": bool}]}. Use predicates like name, lives_in, works_at, job_title,
likes, dislikes, allergic_to, favourite_<thing>, sister, partner, manager. Skip small talk.
Message: """


class LLMExtractor:
    """Fact extraction with an OpenAI-compatible chat model. Falls back to rules on any error."""

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        self.model = model or os.getenv("MEMAGENT_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("MEMAGENT_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("MEMAGENT_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.fallback = RuleExtractor()

    def _call(self, text: str) -> str:
        import httpx

        r = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": _PROMPT + text}],
            },
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def extract(self, text: str) -> list[Fact]:
        try:
            return parse_llm_facts(self._call(text))
        except Exception:
            return self.fallback.extract(text)


def parse_llm_facts(raw: str) -> list[Fact]:
    data = json.loads(raw)
    out = []
    for f in data.get("facts", []):
        subj, pred, obj = str(f.get("subject", "")).strip(), str(f.get("predicate", "")), str(f.get("object", ""))
        pred = re.sub(r"[^a-z0-9_]", "_", pred.lower()).strip("_")
        if not (subj and pred and obj.strip()):
            continue
        out.append(
            Fact(USER if subj.lower() in {"user", "i", "me"} else subj, pred, _clean(obj), bool(f.get("negated")))
        )
    return out
