"""Long-conversation memory benchmark (offline, deterministic).

Each synthetic user chats for ~6 months. Their facts change: they move city,
change jobs, change favourite food, their sister moves. Small talk mentions
other cities and companies as distractors. At the end we ask questions whose
correct answer is the *current* value.

Systems compared (all use the same rule extractor and hashing embedder, so the
difference is the memory design, not the model):

* window      - last 30 messages only (a typical chat buffer)
* rag         - top-5 messages by similarity over the full history
* full        - read the entire history, latest statement wins (upper bound,
                but the context grows without limit)
* memagent    - this library (facts + conflict resolution + decay + graph)

Usage: python evals/run_eval.py [--users 60] [--seed 7] [--json]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memagent import Memory, RuleExtractor, answer_from  # noqa: E402
from memagent.models import USER  # noqa: E402
from memagent.text import HashingEmbedder, cosine  # noqa: E402

DAY = 86_400.0
T0 = 1_767_225_600.0  # 2026-01-01

CITIES = [
    "London",
    "Manchester",
    "Leeds",
    "Bristol",
    "Glasgow",
    "Cardiff",
    "Birmingham",
    "Edinburgh",
    "Brighton",
    "Liverpool",
    "Nottingham",
    "Sheffield",
    "Oxford",
    "Cambridge",
    "York",
    "Bath",
]
COMPANIES = [
    "Acme Labs",
    "Northwind",
    "Brightpath",
    "Cobalt AI",
    "Helix Health",
    "Juniper Bank",
    "Orbital",
    "Quartz Data",
    "Redwood Retail",
    "Silverline",
    "Tidewater",
    "Vantage Cloud",
]
FOODS = ["ramen", "lasagne", "biryani", "tacos", "sushi", "pho", "paella", "dumplings", "curry", "risotto"]
NAMES = ["Ahmad", "Priya", "Tom", "Sofia", "Daniel", "Aisha", "Leo", "Maya", "Omar", "Grace", "Ivan", "Zara"]
SISTERS = ["Sarah", "Hannah", "Amira", "Chloe", "Nadia", "Emily", "Fatima", "Lucy"]
ALLERGIES = ["peanuts", "shellfish", "gluten", "dairy", "sesame"]
HOBBIES = ["climbing", "chess", "running", "photography", "cooking", "football", "painting"]

MOVE = [
    "I just moved to {x}!",
    "I've relocated to {x} for a fresh start.",
    "I'm now based in {x}.",
    "Big news, I moved to {x} last month.",
    "I live in {x} now, still unpacking boxes.",
]
JOIN = [
    "I joined {x} this week.",
    "I started at {x} on Monday.",
    "I now work at {x}.",
    "Good news: I've just joined {x}.",
]
FAV = [
    "My favourite food is {x}.",
    "My favourite food is now {x}, can't get enough of it.",
    "Honestly my favourite food is {x} these days.",
]
# Phrasings the rule extractor was never written for. Used with --hard to show where rules stop.
HARD_MOVE = [
    "Packed up the flat and headed to {x}, new chapter!",
    "These days home is {x}.",
    "Settled into a place in {x} last week.",
]
HARD_JOIN = [
    "Signed my contract with {x}, first day went well.",
    "{x} hired me, I start Monday.",
    "New badge, new desk: I'm with {x} now.",
]
HARD_FAV = ["Can't get enough of {x} lately, top food for me now.", "{x} has overtaken everything as my go-to meal."]
SIS_MOVE = ["{s} just moved to {x}.", "{s} lives in {x} now.", "{s} now lives in {x}, closer to her work."]
SMALL = [
    "The weather in {c} looked awful on the news today.",
    "Watched a documentary about {co} and their hiring process.",
    "We went to {c} for a weekend trip, the food was great.",
    "I used to live in {c} years ago, miss it sometimes.",
    "A friend of mine applied to {co}, fingers crossed for her.",
    "Read an article comparing rents in {c} and London.",
    "Can you recommend a good book for a long train ride?",
    "Remind me how compound interest works?",
    "What's a quick dinner I can make in 20 minutes?",
    "I need a gift idea for a colleague's leaving do.",
    "Explain the offside rule like I'm five.",
    "Any tips for sleeping better before a big day?",
    "Help me write a polite email declining a meeting.",
    "My manager wants a status update, can you draft one?",
    "What's the difference between a Roth and traditional pension?",
    "I tried {f} at a new place near {c}, it was average.",
]

QUESTIONS = {
    "lives_in": ["Where do I live these days?", "Which city am I based in?"],
    "works_at": ["Which company do I work for now?", "Where do I work?"],
    "favourite_food": ["What's my favourite food?"],
    "sister_city": ["Where does my sister live?"],
    "allergic_to": ["What am I allergic to?"],
    "name": ["What's my name?"],
}


@dataclass
class Dialogue:
    user: str
    msgs: list[tuple[float, str]] = field(default_factory=list)
    gold: dict[str, str] = field(default_factory=dict)
    stale: dict[str, set[str]] = field(default_factory=dict)


def make_dialogue(rng: random.Random, uid: str, n_msgs: int = 150, days: int = 180, hard: bool = False) -> Dialogue:
    d = Dialogue(uid)
    move, join, fav = (MOVE + HARD_MOVE, JOIN + HARD_JOIN, FAV + HARD_FAV) if hard else (MOVE, JOIN, FAV)
    times = sorted(T0 + rng.uniform(0, days * DAY) for _ in range(n_msgs))
    slots = ["small"] * n_msgs

    name, sister, allergy = rng.choice(NAMES), rng.choice(SISTERS), rng.choice(ALLERGIES)
    cities = rng.sample(CITIES, 3)
    jobs = rng.sample(COMPANIES, 3)
    foods = rng.sample(FOODS, 2)
    sis_cities = rng.sample(CITIES, 2)
    hobby = rng.choice(HOBBIES)

    plan = [  # (position as fraction of the conversation, text)
        (0.00, f"Hi! My name is {name} and I live in {cities[0]}."),
        (0.02, f"I work at {jobs[0]} as a data analyst."),
        (0.04, f"My sister is called {sister}. {sister} lives in {sis_cities[0]}."),
        (0.06, f"Quick note: I'm allergic to {allergy}, so keep that in mind for recipes."),
        (0.08, rng.choice(FAV).format(x=foods[0])),
        (0.10, f"I really enjoy {hobby} at the weekends."),
        (rng.uniform(0.3, 0.45), rng.choice(move).format(x=cities[1])),
        (rng.uniform(0.35, 0.5), f"I left {jobs[0]}."),
        (rng.uniform(0.5, 0.55), rng.choice(join).format(x=jobs[1])),
        (rng.uniform(0.4, 0.7), rng.choice(SIS_MOVE).format(s=sister, x=sis_cities[1])),
        (rng.uniform(0.55, 0.75), rng.choice(fav).format(x=foods[1])),
    ]
    final_city, final_job = cities[1], jobs[1]
    if rng.random() < 0.5:  # half the users move twice
        plan.append((rng.uniform(0.78, 0.88), rng.choice(move).format(x=cities[2])))
        final_city = cities[2]
    if rng.random() < 0.4:
        plan.append((rng.uniform(0.8, 0.9), rng.choice(join).format(x=jobs[2])))
        final_job = jobs[2]

    texts: dict[int, str] = {}
    for frac, text in plan:
        i = min(n_msgs - 1, int(frac * n_msgs))
        while i in texts:
            i += 1
        texts[i] = text
    for i in range(n_msgs):
        if i not in texts:
            texts[i] = rng.choice(SMALL).format(c=rng.choice(CITIES), co=rng.choice(COMPANIES), f=rng.choice(FOODS))
        slots[i] = texts[i]
    d.msgs = list(zip(times, slots, strict=True))

    d.gold = {
        "lives_in": final_city,
        "works_at": final_job,
        "favourite_food": foods[1],
        "sister_city": sis_cities[1],
        "allergic_to": allergy,
        "name": name,
    }
    d.stale = {
        "lives_in": set(cities) - {final_city},
        "works_at": set(jobs) - {final_job},
        "favourite_food": {foods[0]},
        "sister_city": {sis_cities[0]},
    }
    return d


# ---------------------------------------------------------------- baselines
_EXT = RuleExtractor()


def _read(msgs: list[str], slot: str, latest_wins: bool) -> str | None:
    """What a reader model would conclude from these messages (first = most trusted unless latest_wins)."""
    facts = [f for m in msgs for f in _EXT.extract(m) if not f.negated]
    if latest_wins:
        facts = facts[::-1]
    if slot == "sister_city":
        sis = next((f.obj for f in facts if f.subject == USER and f.predicate == "sister"), None)
        return next((f.obj for f in facts if sis and f.subject == sis and f.predicate == "lives_in"), None)
    return next((f.obj for f in facts if f.subject == USER and f.predicate == slot), None)


def window(d: Dialogue, q: str, slot: str, n: int = 30):
    msgs = [t for _, t in d.msgs[-n:]]
    return _read(msgs, slot, latest_wins=True), sum(map(len, msgs))


_EMB = HashingEmbedder()


def rag(d: Dialogue, q: str, slot: str, k: int = 5):
    qv = _EMB.embed(q)
    ranked = sorted((t for _, t in d.msgs), key=lambda t: cosine(qv, _EMB.embed(t)), reverse=True)[:k]
    return _read(ranked, slot, latest_wins=False), sum(map(len, ranked))


def full(d: Dialogue, q: str, slot: str):
    msgs = [t for _, t in d.msgs]
    return _read(msgs, slot, latest_wins=True), sum(map(len, msgs))


def build_memagent(d: Dialogue) -> Memory:
    mem = Memory(clock=lambda: d.msgs[-1][0] + DAY)
    for ts, text in d.msgs:
        mem.add(text, d.user, ts=ts)
    return mem


def memagent_answer(mem: Memory, d: Dialogue, q: str, slot: str, k: int = 5):
    hits = mem.search(q, d.user, k=k, touch=False)
    return answer_from(hits, q), sum(len(h.item.text) for h in hits)


# ----------------------------------------------------------------- scoring
def evaluate(n_users: int, seed: int, hard: bool = False) -> dict:
    rng = random.Random(seed)
    dialogues = [make_dialogue(rng, f"u{i}", hard=hard) for i in range(n_users)]
    systems = ["window", "rag", "full", "memagent", "memagent+consolidated"]
    res = {s: {"correct": 0, "stale": 0, "total": 0, "chars": 0, "by_slot": {}} for s in systems}
    episodes_before = episodes_after = 0

    for d in dialogues:
        mem = build_memagent(d)
        mem2 = build_memagent(d)
        episodes_before += len(mem2.store.list(d.user, "episodic"))
        mem2.consolidate(d.user, min_age_days=14)
        episodes_after += len(mem2.store.list(d.user, "episodic"))
        for slot, qs in QUESTIONS.items():
            for q in qs:
                answers = {
                    "window": window(d, q, slot),
                    "rag": rag(d, q, slot),
                    "full": full(d, q, slot),
                    "memagent": memagent_answer(mem, d, q, slot),
                    "memagent+consolidated": memagent_answer(mem2, d, q, slot),
                }
                for s, (ans, chars) in answers.items():
                    r = res[s]
                    ok = ans is not None and ans.lower() == d.gold[slot].lower()
                    stale = ans is not None and ans in d.stale.get(slot, set())
                    r["correct"] += ok
                    r["stale"] += stale
                    r["total"] += 1
                    r["chars"] += chars
                    bs = r["by_slot"].setdefault(slot, [0, 0])
                    bs[0] += ok
                    bs[1] += 1

    out = {"users": n_users, "seed": seed, "hard": hard, "questions_per_system": res["memagent"]["total"]}
    for s, r in res.items():
        out[s] = {
            "accuracy": round(r["correct"] / r["total"], 3),
            "stale_rate": round(r["stale"] / r["total"], 3),
            "avg_context_chars": round(r["chars"] / r["total"]),
            "by_slot": {k: round(v[0] / v[1], 3) for k, v in r["by_slot"].items()},
        }
    out["episodes_before_consolidation"] = episodes_before
    out["episodes_after_consolidation"] = episodes_after
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--hard", action="store_true", help="mix in phrasings the rule extractor does not cover")
    a = ap.parse_args()
    r = evaluate(a.users, a.seed, a.hard)
    if a.json:
        print(json.dumps(r, indent=2))
        return
    mode = "hard phrasing" if r["hard"] else "standard phrasing"
    print(f"{r['users']} users, {r['questions_per_system']} questions per system, {mode} (seed {r['seed']})\n")
    slots = list(QUESTIONS)
    print(f"{'system':24}{'accuracy':>10}{'stale':>8}{'ctx chars':>11}  " + "  ".join(f"{s:>14}" for s in slots))
    for s in ["window", "rag", "full", "memagent", "memagent+consolidated"]:
        x = r[s]
        cells = "  ".join(f"{x['by_slot'][k]:>14.1%}" for k in slots)
        print(f"{s:24}{x['accuracy']:>10.1%}{x['stale_rate']:>8.1%}{x['avg_context_chars']:>11}  {cells}")
    b, a_ = r["episodes_before_consolidation"], r["episodes_after_consolidation"]
    print(f"\nConsolidation kept {a_}/{b} raw episodes ({1 - a_ / b:.0%} fewer) with the accuracy shown above.")


if __name__ == "__main__":
    main()
