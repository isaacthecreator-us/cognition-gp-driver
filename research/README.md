# Autoresearch loop (Modal)

This folder trains and tests driver variants on Modal and keeps the best one.
The submitted driver never imports it.

| File | What it does |
| --- | --- |
| `experiments.py` | Recipes and the search space, the gated fitness score, the JSONL ledger, random-search proposals |
| `researcher.py` | The AI researcher: an LLM behind any OpenAI-compatible endpoint proposes the next recipes and explains why. Falls back to random search if it is missing or replies badly |
| `sim_runner.py` | Runs one `gp-sim lap` time trial in the [public simulator](https://github.com/Zakee47/cognition-grand-prix-sim) and parses its JSON |
| `latency.py` | Measures the driver's per-action compute time (p50/p95/max) |
| `modal_app.py` | The Modal app: data generation, H100 training, parallel time trials, the orchestrator |
| `test_research.py` | Tests for the logic above: `python -m unittest research.test_research` |

## One round of the loop

1. The researcher reads the leaderboard and proposes `--per-round` recipes.
2. `generate_data` renders Godot shards on CPU for each training track, cached by data settings.
3. `fit` trains each recipe on its own H100, using only Spielberg, Spa and Silverstone.
4. `evaluate` runs every recipe × all 4 tracks × `--runs-per-track` as separate CPU time trials, all at once,
   with `gp-sim lap --track <track> --policy . --weights-dir <dir>` (seeded by run index).
5. `latency` benchmarks each recipe.
6. Fitness is the sum of mean lap times per track; a run without a valid lap costs 160 s.
   A recipe only counts if it laps held-out Zandvoort cleanly in at least half its runs
   and its p95 latency is under 25 ms.
7. The ledger records candidates, runs, fitness, the researcher's reasoning, and per-round
   GPU/CPU seconds, estimated cost and speedup over one machine. That feeds the dashboard.

## Setup (once)

```bash
pip install modal
modal setup
```

Time trials use the public simulator, which the Modal image installs. To run them locally:

```bash
pip install git+https://github.com/Zakee47/cognition-grand-prix-sim.git
gp-sim lap --track Spielberg --policy . --weights-dir weights
```

Data generation and training still render Godot shards from the scoring checkout. Upload it to the Volume (needs access to `Zakee47/cognition-grand-prix`):

```bash
tar czf scoring.tar.gz -C /path/to/cognition-grand-prix .
modal volume create gp-research
modal volume put gp-research scoring.tar.gz /assets/scoring.tar.gz
```

Give the researcher an OpenAI-compatible model endpoint, such as a Modal Model API:

```bash
modal secret create gp-researcher RESEARCHER_BASE_URL=... RESEARCHER_API_KEY=... RESEARCHER_MODEL=...
```

To run without a researcher (random search only), set `GP_NO_RESEARCHER=1` before `modal run`.

## Run

```bash
modal run research/modal_app.py::smoke
```

```bash
modal run research/modal_app.py::research --rounds 3 --per-round 6 --runs-per-track 2
```

```bash
modal run research/modal_app.py::leaderboard
```

`smoke` drives one headless lap of Spielberg with the starter's weight-free CV planner. It is
the first thing to get working.

The best candidate's weights are in the Volume at `runs/<id>/weights/`, ready to stage:
`grand-prix.weights.npz` plus `race-params.json`.

## Still to confirm once we have the scoring checkout

- The simulator's Python dependencies: add them to the image in `modal_app.py` (marked `TODO(scoring)`).
- The radar sign conventions in `participants/racecraft.py`.
- GPU and CPU prices in `modal_app.PRICE_PER_HOUR` (from modal.com/pricing).
