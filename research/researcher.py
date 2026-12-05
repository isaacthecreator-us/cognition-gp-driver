"""The AI researcher: an LLM that reads the leaderboard and proposes experiments.

Talks to any OpenAI-compatible chat endpoint (e.g. Modal Model APIs) using only
the standard library. Configure with environment variables:

    RESEARCHER_BASE_URL   e.g. https://<workspace>--<app>.modal.run/v1
    RESEARCHER_API_KEY
    RESEARCHER_MODEL      e.g. the open-weight model name served there

Every proposal is validated against SEARCH_SPACE; anything invalid is dropped
and the batch is topped up with random mutations, so a bad LLM reply can never
stall or corrupt the loop. The LLM's reasoning goes into the research log.
"""

from __future__ import annotations

import json
import os
import random
import re
from typing import Any, Callable
from urllib import request

from .experiments import (
    ALL_TRACKS, HOLDOUT_TRACK, SEARCH_SPACE, Candidate, Ledger, random_proposals,
)

ChatFn = Callable[[list[dict[str, str]]], str]

SYSTEM = """You are the research lead for an AI race-driving team.
The driver is a small CNN that maps a 320x240 camera frame + speed to steering
and target speed, trained by imitation on simulator demonstrations, plus
race-craft pace knobs. Each experiment is a recipe; it is scored by summed
time-trial lap times on {tracks} (lower is better, invalid laps cost a big
penalty). {holdout} is never trained on: a recipe must lap it cleanly, and
p95 latency must be under budget, or it is gated out.

Propose the next experiments. Prefer changes that test one clear hypothesis.
Reply with ONLY a JSON object:
{{"analysis": "<what the results so far suggest, 2-4 sentences>",
  "proposals": [{{"recipe": {{...}}, "rationale": "<hypothesis>"}}, ...]}}
Recipe keys and ranges (omit a key to keep the default):
{space}"""


def _space_text() -> str:
    lines = []
    for name, spec in SEARCH_SPACE.items():
        lines.append(f"- {name}: one of {spec[1]}" if spec[0] == "choice"
                     else f"- {name}: {spec[0]} in [{spec[1]}, {spec[2]}]")
    return "\n".join(lines)


def build_messages(ledger: Ledger, n: int, *, top_k: int = 8, recent_k: int = 8) -> list[dict[str, str]]:
    board = ledger.leaderboard()
    def row(r: dict[str, Any]) -> dict[str, Any]:
        return {"id": r["candidate_id"], "score": r["score"], "gated": r["gated"], "reasons": r["reasons"],
                "per_track": {k: round(v, 2) for k, v in r["per_track"].items()},
                "latency_p95_ms": r["latency_p95_ms"], "recipe": r["recipe"], "rationale": r["rationale"]}
    recent = sorted(ledger.fitness_rows(), key=lambda f: f["time"])[-recent_k:]
    recent_ids = {f["candidate_id"] for f in recent}
    payload = {
        "best_so_far": [row(r) for r in board[:top_k]],
        "most_recent": [row(r) for r in board if r["candidate_id"] in recent_ids],
        "previous_notes": [n_["text"] for n_ in ledger.notes()[-3:]],
        "already_tried_ids": sorted(ledger.seen()),
        "proposals_wanted": n,
    }
    return [
        {"role": "system", "content": SYSTEM.format(tracks=", ".join(ALL_TRACKS), holdout=HOLDOUT_TRACK,
                                                   space=_space_text())},
        {"role": "user", "content": json.dumps(payload, indent=1)},
    ]


def parse_reply(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract analysis + proposals from an LLM reply, tolerating code fences and prose."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("no JSON object in reply")
    data = json.loads(match.group(0))
    proposals = data.get("proposals") or []
    if not isinstance(proposals, list):
        raise ValueError("proposals must be a list")
    return str(data.get("analysis", "")), proposals


def http_chat(messages: list[dict[str, str]], *, timeout: float = 120.0) -> str:
    base = os.environ["RESEARCHER_BASE_URL"].rstrip("/")
    body = json.dumps({"model": os.environ["RESEARCHER_MODEL"], "messages": messages,
                       "temperature": 0.7}).encode()
    req = request.Request(f"{base}/chat/completions", data=body, method="POST", headers={
        "Authorization": f"Bearer {os.environ['RESEARCHER_API_KEY']}", "Content-Type": "application/json"})
    with request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())["choices"][0]["message"]["content"]


def configured() -> bool:
    return all(os.environ.get(k) for k in ("RESEARCHER_BASE_URL", "RESEARCHER_API_KEY", "RESEARCHER_MODEL"))


def propose(ledger: Ledger, n: int, round_: int, *, chat: ChatFn | None = None,
            rng: random.Random | None = None) -> tuple[list[Candidate], str]:
    """Return ``n`` new candidates and the analysis text for the research log."""
    rng = rng or random.Random(round_)
    chat = chat or (http_chat if configured() else None)
    analysis, out = "", []
    best = ledger.best()
    if chat is not None:
        try:
            analysis, proposals = parse_reply(chat(build_messages(ledger, n)))
            seen = ledger.seen()
            for item in proposals:
                try:
                    cand = Candidate(dict(item.get("recipe") or {}), str(item.get("rationale", ""))[:500],
                                     best["candidate_id"] if best else None, "llm", round_)
                except (ValueError, TypeError, AttributeError) as error:
                    analysis += f"\n[dropped invalid proposal: {error}]"
                    continue
                if cand.id not in seen and all(cand.id != c.id for c in out):
                    out.append(cand)
                if len(out) >= n:
                    break
        except Exception as error:  # noqa: BLE001 - the loop must keep running.
            analysis = f"[researcher unavailable: {error!r}; using random search]"
    else:
        analysis = "[no researcher configured; using random search]"
    if len(out) < n:
        fill = random_proposals(ledger, n - len(out), rng, round_)
        out.extend(c for c in fill if all(c.id != o.id for o in out))
    return out[:n], analysis
