# memagent

Long-term memory for LLM agents. It turns a chat history into facts that stay correct as the user's life changes, and hands the agent a small, relevant context block instead of the whole transcript.

```text
"I live in London."            ->  + User lives in: London
"I just moved to Bristol!"     ->  + User lives in: Bristol      - User lives in: London (superseded, kept in history)
"My sister is called Sarah."   ->  + User sister: Sarah
"Sarah lives in Leeds now."    ->  + Sarah lives in: Leeds

"Where does my sister live?"   ->  Leeds        (graph hop: user -> sister -> Sarah -> lives_in)
"Where do I live?"             ->  Bristol      (not London: superseded facts are inactive)
```

## Why

Two common approaches to agent memory both fail on changing facts:

- **A chat window** forgets anything older than the last N turns.
- **Vector search over past messages** finds the message that *looks* most like the question, which is often the outdated one. Ask "where do I live" and "I live in London" scores higher than "I just moved to Bristol".

memagent stores facts with validity windows and resolves conflicts when they are written, so reads return the current state.

## Results

Offline benchmark in [`evals/run_eval.py`](evals/run_eval.py): 60 synthetic users, about 6 months and 150 messages each. Users move city, change jobs, change their favourite food, and their sister moves. Small talk mentions other cities and companies as distractors. All systems use the same rule extractor and the same hashing embedder, so the gap comes from memory design, not from a better model.

**Standard phrasing** (`make eval`), 480 questions per system:

| System | Accuracy | Stale answers | Context per question |
| --- | ---: | ---: | ---: |
| Last 30 messages | 22.9% | 0.0% | 1,572 chars |
| Top-5 message RAG | 41.7% | 34.4% | 238 chars |
| Full history, latest wins | 100.0% | 0.0% | 7,768 chars |
| **memagent** | **100.0%** | **0.0%** | **194 chars** |

memagent matches reading the whole history while sending 40x less context. RAG gives a stale value (an old city or employer) for a third of questions, and fails every two-hop question about the sister.

**Held-out phrasing** (`make eval-hard`): the updates use wording the rule extractor was never written for ("These days home is Bristol", "Orbital hired me, I start Monday").

| System | Accuracy | Stale answers | Context per question |
| --- | ---: | ---: | ---: |
| Last 30 messages | 12.9% | 0.0% | 1,577 chars |
| Top-5 message RAG | 33.5% | 33.5% | 239 chars |
| Full history, latest wins | 75.0% | 14.2% | 7,789 chars |
| **memagent** | **75.0%** | **14.2%** | **207 chars** |

This is the honest limit of the offline setup: if a fact is never extracted, no memory design can recover it. The fix is `LLMExtractor`, which handles open phrasing. I have not run the benchmark with it here, because that needs an API key.

**Consolidation** turned 9,000 raw episodes into 3,724 (59% fewer) with no change in accuracy.

The benchmark is synthetic and generated from templates, so treat the numbers as a test of the memory logic, not as a claim about real conversations.

## How it works

```text
write:  message -> episode -> extract facts -> resolve conflicts -> semantic memory
                                              (supersede | reinforce | retract)

read:   query -> intents + graph hops -> candidates -> score -> top-k / context block

score = 0.45 similarity + 0.15 recency + 0.10 importance + 0.05 usage
        + 0.60 if the fact answers the asked predicate + 0.70 if reached by a graph hop
```

- **Episodic memory**: every message, with an importance estimate (messages that contain facts matter more than small talk).
- **Semantic memory**: `(subject, predicate, object)` facts with `valid_to` and `superseded_by`. Single-valued predicates (`lives_in`, `works_at`, `name`, relations) replace the old value. Multi-valued ones (`likes`, `allergic_to`) accumulate. Opposites (`likes` and `dislikes` for the same thing) cancel. Retractions ("I left Northwind") close a fact without inventing a new one. Repeats reinforce instead of duplicating.
- **Graph hops**: facts form a small entity graph, so "my sister" resolves to a name and then to that person's facts.
- **Decay**: recency halves every 30 days by default. Retention combines importance, age since last use and access count.
- **Consolidation**: old small talk is clustered into summary memories, and episodes whose retention has decayed are deleted. Facts are never dropped by maintenance; they only become inactive when superseded.
- **Forgetting on request**: `forget(user, predicate="works_at")` or erase a whole user, for "forget that" requests and data-protection erasure.

## Use it

```python
from memagent import Memory, answer_from

mem = Memory("memory.sqlite3")
mem.add("My name is Priya and I live in Leeds.", user_id="priya")
mem.add("I've relocated to Bristol for a fresh start.", user_id="priya")

hits = mem.search("Where do I live?", user_id="priya")
answer_from(hits, "Where do I live?")          # 'Bristol'
mem.history("lives_in", user_id="priya")       # Leeds (inactive) -> Bristol (active)

system_prompt = mem.context("plan my weekend", user_id="priya")
mem.consolidate("priya")                       # run nightly
```

LLM extraction for open-ended phrasing (any OpenAI-compatible endpoint, falls back to rules on error):

```python
from memagent import LLMExtractor, Memory

mem = Memory("memory.sqlite3", extractor=LLMExtractor(model="gpt-4o-mini"))
```

Set `MEMAGENT_API_KEY`, and optionally `MEMAGENT_BASE_URL` and `MEMAGENT_MODEL`. Any embedder with `embed(text) -> dict[int, float]` can replace the default hashing embedder.

### HTTP API

```bash
pip install -e ".[api]"
uvicorn memagent.api:app
```

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/memories` | add a message; returns facts added, superseded and reinforced |
| POST | `/search` | top-k memories with a per-signal score breakdown |
| GET | `/users/{id}/profile` | current facts about the user |
| GET | `/users/{id}/history/{predicate}` | how a fact changed over time |
| POST | `/users/{id}/consolidate` | summarise and prune old episodes |
| DELETE | `/users/{id}` | erase everything, one item (`item_id`) or one predicate |

### Demo

```bash
make demo
```

Type statements to store them and questions ending in `?` to query. `:history lives_in` shows how a fact changed.

## Development

```bash
make install   # editable install with dev and api extras
make test      # 17 tests
make lint      # ruff
make eval      # benchmark, standard phrasing
make eval-hard # benchmark, held-out phrasing
```

The core library has no runtime dependencies (SQLite and the standard library). FastAPI and httpx are optional extras.

## Limits

- The rule extractor covers common first-person statements in English. Use `LLMExtractor` for real traffic.
- The hashing embedder is deliberately simple. Swap in a neural embedder for paraphrase-heavy search.
- Intent detection is keyword-based, and a query matching several predicates returns facts for all of them.
- SQLite with one row per memory is fine for thousands of users per process. Move to Postgres for multi-instance deployments.

## License

MIT
