"""Modal app for the Grand Prix autoresearch loop.

    modal run research/modal_app.py::smoke                 # one lap on Spielberg, no weights needed
    modal run research/modal_app.py::research --rounds 3 --per-round 6
    modal run research/modal_app.py::leaderboard

Layout of the ``gp-research`` Volume (mounted at /vol):
    assets/scoring.tar.gz   the scoring checkout (uploaded once, see research/README.md)
    data/<key>/             generated Godot shards, cached by data settings
    runs/<candidate>/weights/  grand-prix.weights.npz + race-params.json (stageable as-is)
    ledger/*.jsonl          candidates, runs, fitness, research notes

Each round: the researcher proposes recipes -> data is generated (CPU, fan-out,
cached) -> every recipe trains on its own H100 (fan-out) -> every recipe x track
x run is a separate CPU time trial (fan-out) -> latency is measured -> fitness
is gated and written to the ledger. Only the orchestrator writes the ledger.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import time

import modal

REPO = Path(__file__).resolve().parent.parent
STARTER = Path("/root/starter")
SCORING = Path("/root/scoring")
VOL_PATH = Path("/vol")

# Rough on-demand prices for the cost panel; check modal.com/pricing and update.
PRICE_PER_HOUR = {"h100": 3.95, "cpu_core": 0.047}

app = modal.App("gp-autoresearch")
volume = modal.Volume.from_name("gp-research", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")  # Matches the official image's Python.
    .apt_install("git", "xvfb", "xauth", "curl", "unzip", "libgl1", "libegl1", "libxi6", "libxrandr2",
                 "libxcursor1", "libxinerama1", "libfontconfig1", "libasound2", "libpulse0")
    .pip_install("numpy>=1.26,<3", "pillow")
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
    # Public time-trial simulator (`gp-sim lap`) used by `evaluate`.
    .pip_install("cognition-grand-prix-sim @ git+https://github.com/Zakee47/cognition-grand-prix-sim.git")
    # TODO(scoring): add the scoring checkout's Python deps from its SETUP.md here.
    .env({"PYTHONPATH": f"{STARTER}:{SCORING}", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    .add_local_dir(REPO, remote_path=str(STARTER),
                   ignore=[".git", ".venv", "**/__pycache__", "*.npz", "weights", "toy.weights.json"])
)

researcher_secrets = [] if os.environ.get("GP_NO_RESEARCHER") else [modal.Secret.from_name("gp-researcher")]


# --- container helpers -----------------------------------------------------------
def _ensure_scoring() -> Path:
    """Unpack the scoring checkout from the Volume and fetch Godot (cached on the Volume)."""
    if (SCORING / "simulation").is_dir():
        return SCORING
    archive = VOL_PATH / "assets" / "scoring.tar.gz"
    if not archive.exists():
        raise FileNotFoundError("Upload the scoring checkout first: see research/README.md")
    SCORING.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(SCORING, filter="data")
    nested = [p for p in SCORING.iterdir() if p.is_dir() and (p / "simulation").is_dir()]
    if nested:  # Archive had a top-level folder: flatten it.
        for item in nested[0].iterdir():
            item.rename(SCORING / item.name)
    godot_cache = VOL_PATH / "assets" / "godot"
    dl = SCORING / "simulation" / "godot" / "dl"
    if godot_cache.is_dir():
        dl.parent.mkdir(parents=True, exist_ok=True)
        if not dl.exists():
            dl.symlink_to(godot_cache)
    else:
        subprocess.run(["./simulation/godot/get_godot.sh"], cwd=SCORING, check=True,
                       env={**os.environ, "GODOT_VERSION": "4.6.3-stable"})
        subprocess.run(["cp", "-r", str(dl), str(godot_cache)], check=True)
        volume.commit()
    os.environ["GODOT_BIN"] = str(dl / "Godot_v4.6.3-stable_linux.x86_64")
    return SCORING


def _sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, cwd=kw.pop("cwd", STARTER), **kw)


# --- workers -------------------------------------------------------------------------
@app.function(image=image, volumes={str(VOL_PATH): volume}, cpu=4, memory=8192, timeout=3 * 3600)
def generate_data(recipe: dict, track: str) -> dict:
    from research.experiments import data_key, validate_recipe

    volume.reload()
    r, key = validate_recipe(recipe), data_key(recipe, track)
    out = VOL_PATH / "data" / key
    if (out / "DONE").exists():
        return {"key": key, "cached": True, "cpu_s": 0.0}
    _ensure_scoring()
    start = time.time()
    _sh(["xvfb-run", "-a", sys.executable, "-m", "participants.gpu_train", "generate", "--track", track,
         "--samples-per-shard", str(r["samples_per_shard"]), "--shards-per-track", str(r["shards_per_track"]),
         "--seed", str(r["data_seed"]), "--output", str(out)])
    (out / "DONE").write_text(json.dumps(r))
    volume.commit()
    return {"key": key, "cached": False, "cpu_s": (time.time() - start) * 4}


@app.function(image=image, volumes={str(VOL_PATH): volume}, gpu="H100", timeout=4 * 3600)
def fit(candidate: dict) -> dict:
    from research.experiments import TRAIN_TRACKS, data_key, race_params

    volume.reload()
    _ensure_scoring()
    recipe, cid = candidate["recipe"], candidate["id"]
    weights = VOL_PATH / "runs" / cid / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    data_args = []
    for track in TRAIN_TRACKS:  # Never the held-out track.
        data_args += ["--data", str(VOL_PATH / "data" / data_key(recipe, track))]
    start = time.time()
    _sh([sys.executable, "-m", "participants.gpu_train", "fit", *data_args, "--epochs", str(recipe["epochs"]),
         "--batch-size", str(recipe["batch_size"]), "--seed", str(recipe["train_seed"]),
         "--output", str(weights)])
    (weights / "race-params.json").write_text(json.dumps(race_params(recipe), indent=1))
    volume.commit()
    return {"id": cid, "gpu_s": time.time() - start}


@app.function(image=image, volumes={str(VOL_PATH): volume}, cpu=2, memory=4096, timeout=1800)
def evaluate(job: dict) -> dict:
    from research.sim_runner import run_time_trial

    volume.reload()
    weights = job.get("weights")
    result = run_time_trial(starter=STARTER, weights=Path(weights) if weights else None, track=job["track"],
                            candidate_id=job["candidate_id"], run=job["run"], workdir=Path("/tmp/tt"),
                            entry_point=job.get("entry_point", "driver:Drive"))
    return asdict(result)


@app.function(image=image, volumes={str(VOL_PATH): volume}, cpu=2, memory=4096, timeout=900)
def latency(candidate_id: str) -> dict:
    volume.reload()
    _ensure_scoring()
    weights = VOL_PATH / "runs" / candidate_id / "weights"
    out = _sh([sys.executable, "-m", "research.latency", "--source", str(STARTER), "--weights", str(weights)],
              capture_output=True, text=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


# --- orchestrator ---------------------------------------------------------------------
@app.function(image=image, volumes={str(VOL_PATH): volume}, secrets=researcher_secrets, timeout=24 * 3600)
def research_loop(rounds: int = 1, per_round: int = 4, runs_per_track: int = 2) -> list[dict]:
    from research.experiments import ALL_TRACKS, TRAIN_TRACKS, Candidate, Latency, Ledger, RunResult, fitness
    from research.researcher import propose

    volume.reload()
    ledger = Ledger(VOL_PATH / "ledger")
    summary = []
    for _ in range(rounds):
        rnd = ledger.next_round()
        wall = time.time()
        candidates, analysis = propose(ledger, per_round, rnd, rng=random.Random(rnd))
        for c in candidates:
            ledger.add_candidate(c)
        ledger.note(rnd, analysis, candidates=[c.id for c in candidates])
        volume.commit()

        # 1. Data (cached by settings), 2. training, one H100 each.
        pairs = {(json.dumps(c.recipe, sort_keys=True), t) for c in candidates for t in TRAIN_TRACKS}
        data_out = list(generate_data.starmap([(json.loads(r), t) for r, t in pairs], return_exceptions=True))
        fits = list(fit.map([asdict(c) for c in candidates], return_exceptions=True))
        trained = [c for c, f in zip(candidates, fits) if not isinstance(f, Exception)]
        for c, f in zip(candidates, fits):
            if isinstance(f, Exception):
                ledger.note(rnd, f"training failed for {c.id}: {f!r}")

        # 3. Time trials: candidate x track x run, all in parallel. 4. latency.
        jobs = [{"candidate_id": c.id, "track": t, "run": i,
                 "weights": str(VOL_PATH / "runs" / c.id / "weights")}
                for c in trained for t in ALL_TRACKS for i in range(runs_per_track)]
        runs = [RunResult(**r) if not isinstance(r, Exception)
                else RunResult(j["candidate_id"], j["track"], j["run"], status="error", error=repr(r))
                for j, r in zip(jobs, evaluate.map(jobs, return_exceptions=True))]
        lats = dict(zip([c.id for c in trained], latency.map([c.id for c in trained], return_exceptions=True)))
        ledger.add_runs(runs)

        gpu_s = sum(f["gpu_s"] for f in fits if isinstance(f, dict))
        cpu_s = sum(d["cpu_s"] for d in data_out if isinstance(d, dict)) + 2 * sum(r.sim_seconds for r in runs)
        for c in trained:
            lat = lats.get(c.id)
            lat = Latency(lat["p50_ms"], lat["p95_ms"], lat["max_ms"]) if isinstance(lat, dict) else None
            fit_ = fitness([r for r in runs if r.candidate_id == c.id], lat)
            ledger.add_fitness(c.id, fit_)
            summary.append({"round": rnd, "id": c.id, "score": fit_.score, "gated": fit_.gated,
                            "reasons": fit_.reasons})
        wall_s = time.time() - wall
        serial_s = gpu_s + cpu_s / 2  # What one machine doing the jobs back to back would take, roughly.
        cost = gpu_s / 3600 * PRICE_PER_HOUR["h100"] + cpu_s / 3600 * PRICE_PER_HOUR["cpu_core"]
        ledger.note(rnd, "round complete", wall_s=wall_s, gpu_s=gpu_s, cpu_core_s=cpu_s, est_usd=round(cost, 2),
                    speedup=round(serial_s / wall_s, 1) if wall_s else None)
        volume.commit()
    return summary


# --- entry points -------------------------------------------------------------------
@app.local_entrypoint()
def research(rounds: int = 1, per_round: int = 4, runs_per_track: int = 2):
    for row in research_loop.remote(rounds, per_round, runs_per_track):
        flag = "ok " if row["gated"] else "OUT"
        print(f"round {row['round']} {row['id']} {flag} score={row['score']:.2f} {'; '.join(row['reasons'])}")


@app.local_entrypoint()
def smoke(track: str = "Spielberg"):
    """Step 3 of the plan: one headless lap inside Modal, using the weight-free CV planner."""
    result = evaluate.remote({"candidate_id": "cv-planner", "track": track, "run": 0,
                              "entry_point": "participants.cv_planner:Driver"})
    print(json.dumps(result, indent=1))


@app.function(image=image, volumes={str(VOL_PATH): volume})
def _board(n: int) -> list[dict]:
    from research.experiments import Ledger

    volume.reload()
    return Ledger(VOL_PATH / "ledger").leaderboard()[:n]


@app.local_entrypoint()
def leaderboard(n: int = 10):
    for row in _board.remote(n):
        print(f"{row['candidate_id']} gated={row['gated']} score={row['score']:.2f} "
              f"p95={row['latency_p95_ms']} {row['rationale'][:60]}")
