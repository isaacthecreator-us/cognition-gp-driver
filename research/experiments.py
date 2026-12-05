"""Experiments, scoring and the ledger for the autoresearch loop.

Pure Python (no Modal, no simulator) so it runs and tests anywhere.

A *candidate* is one recipe: how to make data, how to train, and the race-craft
pace knobs shipped with the weights. Each candidate is evaluated as time trials
on every public track. Lower ``score`` is better.

Score = sum over tracks of the mean lap time across runs, where a run without a
valid lap costs ``penalty_lap_s``. Summing raw times (not normalising per
track) keeps scores comparable across the whole history.

Gates (a candidate that fails any gate cannot become "best"):
  * the held-out track, which is never trained on, must give a valid lap in at
    least ``min_holdout_valid`` of its runs (simulates a hidden round);
  * p95 policy latency must be within ``latency_budget_ms`` (half the 50 ms race
    deadline by default, since the deadline also covers transport).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any, Iterable

TRAIN_TRACKS = ("Spielberg", "Spa", "Silverstone")
HOLDOUT_TRACK = "Zandvoort"
ALL_TRACKS = (*TRAIN_TRACKS, HOLDOUT_TRACK)

# --- Search space ------------------------------------------------------------
# name: (kind, low, high) for numbers, or ("choice", [options]).
SEARCH_SPACE: dict[str, tuple] = {
    # Data generation (participants.gpu_train generate).
    "shards_per_track": ("int", 2, 32),
    "samples_per_shard": ("choice", [256, 512, 1024]),
    "data_seed": ("int", 0, 10_000),
    # Training (participants.gpu_train fit).
    "epochs": ("int", 5, 80),
    "batch_size": ("choice", [32, 64, 128, 256]),
    "train_seed": ("int", 0, 10_000),
    # Pace knobs shipped in race-params.json (no retraining needed).
    "speed_scale": ("float", 0.7, 1.4),
    "speed_cap_mps": ("float", 0.0, 12.0),
}

DEFAULT_RECIPE: dict[str, Any] = {
    "shards_per_track": 3,
    "samples_per_shard": 512,
    "data_seed": 2000,
    "epochs": 20,
    "batch_size": 32,
    "train_seed": 2026,
    "speed_scale": 1.0,
    "speed_cap_mps": 0.0,
}

RACE_PARAM_KEYS = ("speed_scale", "speed_cap_mps")


def validate_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    """Fill defaults, reject unknown keys, clamp numbers into the search space."""
    unknown = sorted(set(recipe) - set(SEARCH_SPACE))
    if unknown:
        raise ValueError(f"unknown recipe keys: {', '.join(unknown)}")
    clean = dict(DEFAULT_RECIPE)
    for name, value in recipe.items():
        spec = SEARCH_SPACE[name]
        if spec[0] == "choice":
            if value not in spec[1]:
                raise ValueError(f"{name}={value!r} not in {spec[1]}")
            clean[name] = value
        elif spec[0] == "int":
            clean[name] = int(min(spec[2], max(spec[1], round(float(value)))))
        else:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            clean[name] = round(min(spec[2], max(spec[1], value)), 4)
    return clean


def recipe_id(recipe: dict[str, Any]) -> str:
    blob = json.dumps(validate_recipe(recipe), sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()[:10]


def data_key(recipe: dict[str, Any], track: str) -> str:
    """Cache key for generated data: same data settings => reuse the shards."""
    r = validate_recipe(recipe)
    return f"{track}-s{r['shards_per_track']}-n{r['samples_per_shard']}-seed{r['data_seed']}"


def race_params(recipe: dict[str, Any]) -> dict[str, Any]:
    r = validate_recipe(recipe)
    return {k: r[k] for k in RACE_PARAM_KEYS}


@dataclass
class Candidate:
    recipe: dict[str, Any]
    rationale: str = ""
    parent: str | None = None
    proposer: str = "manual"
    round: int = 0
    id: str = ""
    created: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        self.recipe = validate_recipe(self.recipe)
        self.id = self.id or recipe_id(self.recipe)


@dataclass
class RunResult:
    """One time-trial run of one candidate on one track."""

    candidate_id: str
    track: str
    run: int
    valid_laps: int = 0
    lap_time_s: float | None = None   # Best valid lap, if any.
    collision: bool = False
    off_track: int = 0
    status: str = "unknown"
    error: str | None = None
    sim_seconds: float = 0.0

    @property
    def valid(self) -> bool:
        return self.valid_laps > 0 and self.lap_time_s is not None and math.isfinite(self.lap_time_s)


@dataclass
class Latency:
    p50_ms: float
    p95_ms: float
    max_ms: float


@dataclass
class Fitness:
    score: float
    gated: bool
    reasons: list[str]
    per_track: dict[str, float]
    valid_rate: float
    holdout_valid_rate: float
    latency_p95_ms: float | None


def fitness(results: Iterable[RunResult], latency: Latency | None, *, tracks: tuple[str, ...] = ALL_TRACKS,
            holdout: str = HOLDOUT_TRACK, penalty_lap_s: float = 160.0, min_holdout_valid: float = 0.5,
            latency_budget_ms: float = 25.0) -> Fitness:
    results = list(results)
    reasons: list[str] = []
    per_track: dict[str, float] = {}
    for track in tracks:
        runs = [r for r in results if r.track == track]
        if not runs:
            per_track[track] = penalty_lap_s
            reasons.append(f"no runs on {track}")
            continue
        per_track[track] = statistics.fmean(r.lap_time_s if r.valid else penalty_lap_s for r in runs)

    valid_rate = sum(r.valid for r in results) / len(results) if results else 0.0
    holdout_runs = [r for r in results if r.track == holdout]
    holdout_rate = sum(r.valid for r in holdout_runs) / len(holdout_runs) if holdout_runs else 0.0
    if holdout_rate < min_holdout_valid:
        reasons.append(f"held-out {holdout}: {holdout_rate:.0%} valid < {min_holdout_valid:.0%}")
    if latency is None:
        reasons.append("latency not measured")
    elif latency.p95_ms > latency_budget_ms:
        reasons.append(f"p95 latency {latency.p95_ms:.1f} ms > {latency_budget_ms:.0f} ms")
    return Fitness(
        score=round(sum(per_track.values()), 3), gated=not reasons, reasons=reasons, per_track=per_track,
        valid_rate=valid_rate, holdout_valid_rate=holdout_rate,
        latency_p95_ms=None if latency is None else latency.p95_ms,
    )


# --- Ledger ------------------------------------------------------------------
class Ledger:
    """Append-only JSONL files: candidates, runs, fitness, research notes.

    Only the orchestrator writes, so there are no concurrent appends.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _append(self, name: str, record: dict[str, Any]) -> None:
        with (self.root / f"{name}.jsonl").open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _read(self, name: str) -> list[dict[str, Any]]:
        path = self.root / f"{name}.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def add_candidate(self, candidate: Candidate) -> None:
        self._append("candidates", asdict(candidate))

    def add_runs(self, runs: Iterable[RunResult]) -> None:
        for run in runs:
            self._append("runs", asdict(run))

    def add_fitness(self, candidate_id: str, fit: Fitness, *, cost: dict[str, float] | None = None) -> None:
        self._append("fitness", {"candidate_id": candidate_id, "time": time.time(), **asdict(fit),
                                 "cost": cost or {}})

    def note(self, round_: int, text: str, **extra: Any) -> None:
        self._append("notes", {"round": round_, "time": time.time(), "text": text, **extra})

    def candidates(self) -> dict[str, dict[str, Any]]:
        return {c["id"]: c for c in self._read("candidates")}

    def fitness_rows(self) -> list[dict[str, Any]]:
        return self._read("fitness")

    def notes(self) -> list[dict[str, Any]]:
        return self._read("notes")

    def leaderboard(self, *, gated_only: bool = False) -> list[dict[str, Any]]:
        candidates = self.candidates()
        rows = [{**f, "recipe": candidates.get(f["candidate_id"], {}).get("recipe", {}),
                 "rationale": candidates.get(f["candidate_id"], {}).get("rationale", "")}
                for f in self.fitness_rows() if f["gated"] or not gated_only]
        return sorted(rows, key=lambda row: (not row["gated"], row["score"]))

    def best(self) -> dict[str, Any] | None:
        board = self.leaderboard(gated_only=True)
        return board[0] if board else None

    def seen(self) -> set[str]:
        return set(self.candidates())

    def next_round(self) -> int:
        rounds = [c.get("round", 0) for c in self.candidates().values()]
        return max(rounds, default=-1) + 1


# --- Baseline proposer ---------------------------------------------------------
def mutate(recipe: dict[str, Any], rng: random.Random, strength: float = 0.25) -> dict[str, Any]:
    """Perturb 1-3 knobs of a recipe within the search space."""
    out = dict(validate_recipe(recipe))
    for name in rng.sample(sorted(SEARCH_SPACE), k=rng.randint(1, 3)):
        spec = SEARCH_SPACE[name]
        if spec[0] == "choice":
            out[name] = rng.choice(spec[1])
        else:
            span = (spec[2] - spec[1]) * strength
            out[name] = out[name] + rng.uniform(-span, span)
    return validate_recipe(out)


def random_proposals(ledger: Ledger, n: int, rng: random.Random, round_: int) -> list[Candidate]:
    """Mutate the best gated candidate (or the default recipe); skip repeats."""
    best = ledger.best()
    parent_recipe = best["recipe"] if best else DEFAULT_RECIPE
    parent_id = best["candidate_id"] if best else None
    seen = ledger.seen()
    out: list[Candidate] = []
    if not best and recipe_id(DEFAULT_RECIPE) not in seen:
        out.append(Candidate(DEFAULT_RECIPE, "baseline: starter defaults", None, "random", round_))
    for _ in range(50 * n):
        if len(out) >= n:
            break
        cand = Candidate(mutate(parent_recipe, rng), "random mutation of the current best", parent_id,
                         "random", round_)
        if cand.id not in seen and all(cand.id != c.id for c in out):
            out.append(cand)
    return out
