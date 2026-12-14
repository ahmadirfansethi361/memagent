"""HTTP API. Run with: uvicorn memagent.api:app"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .memory import Memory

app = FastAPI(title="memagent", version="0.1.0")
mem = Memory(path=os.getenv("MEMAGENT_DB", "memagent.sqlite3"))


class AddIn(BaseModel):
    user_id: str = "default"
    text: str = Field(min_length=1, max_length=8000)


class SearchIn(BaseModel):
    user_id: str = "default"
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=50)
    include_history: bool = False


def _item(m):
    return {
        "id": m.id,
        "kind": m.kind,
        "text": m.text,
        "active": m.active,
        "created_at": m.created_at,
        "superseded_by": m.superseded_by,
    }


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/memories")
def add(body: AddIn):
    r = mem.add(body.text, body.user_id)
    return {
        "episode_id": r.episode_id,
        "added": [_item(m) for m in r.added],
        "superseded": [_item(m) for m in r.superseded],
        "reinforced": [_item(m) for m in r.reinforced],
    }


@app.post("/search")
def search(body: SearchIn):
    hits = mem.search(body.query, body.user_id, k=body.k, include_history=body.include_history)
    return [{**_item(h.item), "score": round(h.score, 4), "reasons": h.reasons} for h in hits]


@app.get("/users/{user_id}/profile")
def profile(user_id: str):
    return mem.profile(user_id)


@app.get("/users/{user_id}/history/{predicate}")
def history(user_id: str, predicate: str):
    return [_item(m) for m in mem.history(predicate, user_id)]


@app.post("/users/{user_id}/consolidate")
def consolidate(user_id: str):
    return mem.consolidate(user_id)


@app.delete("/users/{user_id}")
def forget(user_id: str, item_id: str | None = None, predicate: str | None = None):
    n = mem.forget(user_id, item_id=item_id, predicate=predicate)
    if n == 0:
        raise HTTPException(404, "nothing matched")
    return {"deleted": n}
