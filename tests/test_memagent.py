import json

from memagent import Memory, RuleExtractor, answer_from
from memagent.extract import parse_llm_facts
from memagent.models import USER, Fact

DAY = 86_400.0


class Clock:
    def __init__(self, t: float = 1_767_225_600.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def tick(self, days: float = 1.0) -> None:
        self.t += days * DAY


def make():
    c = Clock()
    return Memory(clock=c), c


def ask(m: Memory, q: str, user: str = "u") -> str | None:
    return answer_from(m.search(q, user, k=5), q)


def test_extracts_first_person_facts():
    facts = RuleExtractor().extract("Hi, my name is Priya and I live in Leeds. I work at Orbital as well.")
    got = {(f.predicate, f.obj) for f in facts}
    assert {("name", "Priya"), ("lives_in", "Leeds"), ("works_at", "Orbital")} <= got


def test_object_stops_at_trailing_phrases():
    facts = RuleExtractor().extract("I started at Cobalt AI on Monday.")
    assert [(f.predicate, f.obj) for f in facts] == [("works_at", "Cobalt AI")]


def test_relations_and_third_person():
    facts = RuleExtractor().extract("My sister is called Sarah. Sarah lives in York now.")
    assert Fact(USER, "sister", "Sarah") in facts
    assert Fact("Sarah", "lives_in", "York") in facts


def test_update_supersedes_old_value_and_keeps_history():
    m, c = make()
    m.add("I live in London.", "u")
    c.tick(30)
    r = m.add("I just moved to Bristol!", "u")
    assert [x.fact.obj for x in r.superseded] == ["London"]
    assert ask(m, "Where do I live?") == "Bristol"
    hist = m.history("lives_in", "u")
    assert [(h.fact.obj, h.active) for h in hist] == [("London", False), ("Bristol", True)]


def test_retraction_closes_fact_without_new_value():
    m, c = make()
    m.add("I work at Northwind.", "u")
    c.tick()
    m.add("I left Northwind.", "u")
    assert "works_at" not in m.profile("u")
    assert ask(m, "Where do I work?") is None


def test_repeat_reinforces_instead_of_duplicating():
    m, c = make()
    m.add("I'm allergic to peanuts.", "u")
    c.tick()
    r = m.add("Reminder, I'm allergic to peanuts.", "u")
    assert len(r.reinforced) == 1 and not r.added
    assert m.profile("u")["allergic_to"] == ["peanuts"]


def test_multi_valued_predicates_accumulate():
    m, _ = make()
    m.add("I love climbing and I enjoy chess.", "u")
    assert sorted(m.profile("u")["likes"]) == ["chess", "climbing"]


def test_opposite_preference_supersedes():
    m, c = make()
    m.add("I like coffee.", "u")
    c.tick()
    m.add("I can't stand coffee now.", "u")
    prof = m.profile("u")
    assert "likes" not in prof and prof["dislikes"] == ["coffee"]


def test_graph_hop_answers_about_related_person():
    m, c = make()
    m.add("I live in Manchester.", "u")
    m.add("My sister is called Hannah.", "u")
    c.tick()
    m.add("Hannah just moved to Glasgow.", "u")
    assert ask(m, "Where does my sister live?") == "Glasgow"
    assert ask(m, "Where do I live?") == "Manchester"


def test_users_are_isolated():
    m, _ = make()
    m.add("My name is Omar.", "a")
    m.add("My name is Grace.", "b")
    assert ask(m, "What's my name?", "a") == "Omar"
    assert ask(m, "What's my name?", "b") == "Grace"


def test_recency_breaks_ties_between_similar_episodes():
    m, c = make()
    m.add("Planning a trip to the coast with friends.", "u")
    c.tick(60)
    m.add("Planning a trip to the coast with family.", "u")
    hits = m.search("trip to the coast", "u", k=2, touch=False)
    assert "family" in hits[0].item.text


def test_consolidation_summarises_and_forgets_old_small_talk():
    m, c = make()
    m.add("My name is Leo.", "u")
    for i in range(6):
        m.add(f"What's a quick dinner recipe with pasta number {i}?", "u")
    c.tick(400)
    report = m.consolidate("u", min_age_days=7)
    assert report["clusters"] >= 1
    assert ask(m, "What's my name?") == "Leo"  # facts survive maintenance
    summaries = m.store.list("u", "summary")
    assert summaries and "pasta" in summaries[0].text


def test_forget_by_predicate():
    m, _ = make()
    m.add("I work at Orbital and I live in Bath.", "u")
    assert m.forget("u", predicate="works_at") == 1
    assert "works_at" not in m.profile("u") and m.profile("u")["lives_in"] == ["Bath"]


def test_context_block_is_bounded():
    m, _ = make()
    m.add("My name is Zara and I live in Oxford.", "u")
    ctx = m.context("Where do I live?", "u", max_chars=60)
    assert ctx.startswith("Known about the user:") and len(ctx) < 120


def test_persistence(tmp_path):
    path = str(tmp_path / "m.sqlite3")
    m = Memory(path=path)
    m.add("My name is Ivan.", "u")
    again = Memory(path=path)
    assert again.profile("u")["name"] == ["Ivan"]


def test_parse_llm_facts_validates_output():
    raw = json.dumps(
        {
            "facts": [
                {"subject": "user", "predicate": "Lives In", "object": "Leeds"},
                {"subject": "", "predicate": "x", "object": "y"},
                {"subject": "Sam", "predicate": "works_at", "object": "the Orbital", "negated": False},
            ]
        }
    )
    facts = parse_llm_facts(raw)
    assert facts == [Fact(USER, "lives_in", "Leeds"), Fact("Sam", "works_at", "Orbital")]


def test_api_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMAGENT_DB", str(tmp_path / "api.sqlite3"))
    import importlib

    import memagent.api as api

    importlib.reload(api)
    from fastapi.testclient import TestClient

    cl = TestClient(api.app)
    assert cl.post("/memories", json={"user_id": "x", "text": "I live in Cardiff."}).status_code == 200
    cl.post("/memories", json={"user_id": "x", "text": "I moved to Leeds."})
    hits = cl.post("/search", json={"user_id": "x", "query": "Where do I live?"}).json()
    assert hits[0]["text"] == "User lives in: Leeds"
    assert cl.get("/users/x/profile").json()["lives_in"] == ["Leeds"]
    assert cl.delete("/users/x").json()["deleted"] >= 3
