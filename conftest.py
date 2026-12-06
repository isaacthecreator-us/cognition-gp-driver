"""Skip test files that need modules only the private scoring checkout provides.

The public simulator (``gp-sim``) ships ``simulation.grand_prix`` without these
modules. With the scoring checkout on ``PYTHONPATH`` every file is collected.
"""

import importlib


def _missing(module: str) -> bool:
    try:
        importlib.import_module(module)
    except ImportError:
        return True
    return False


SCORING_ONLY = {
    "test_grand_prix.py": ("simulation.grand_prix.wire", "simulation.grand_prix.worker"),
    "test_distillation.py": ("simulation.grand_prix.client",),
    "test_static_submission.py": ("simulation.grand_prix.submissions.artifacts",),
}

_skipped = {path: [m for m in modules if _missing(m)] for path, modules in SCORING_ONLY.items()}
_skipped = {path: missing for path, missing in _skipped.items() if missing}
collect_ignore = sorted(_skipped)


def pytest_report_header(config):
    return [f"skipping {path}: scoring checkout module {', '.join(missing)} not importable"
            for path, missing in sorted(_skipped.items())]
