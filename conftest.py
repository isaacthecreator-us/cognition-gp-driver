"""Pytest fallbacks for running without the private scoring checkout.

If no simulator provides ``simulation.grand_prix.policy``, the dataclass stand-in
in ``tests/sim_stub.py`` is installed. Test files that need modules only the
scoring checkout provides are not collected; the public simulator (``gp-sim``)
ships ``simulation.grand_prix`` without them. With the scoring checkout on
``PYTHONPATH`` every file is collected against the real modules.
"""

import importlib

from tests import sim_stub

SIM_STUB = sim_stub.install()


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
    stub = ["simulation.grand_prix.policy not importable: using tests/sim_stub.py"] if SIM_STUB else []
    return stub + [f"skipping {path}: scoring checkout module {', '.join(missing)} not importable"
                   for path, missing in sorted(_skipped.items())]
