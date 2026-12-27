import os
from pathlib import Path

from training_data.storage_config import RESULTS_ROOT


PROJECT_ROOT = Path(__file__).resolve().parent


def configured_path(variable, default):
    value = os.environ.get(variable)
    path = Path(value if value else default).expanduser()

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


MODELS_ROOT = configured_path(
    "COOKIE_MODELS_DIR",
    PROJECT_ROOT / "models"
)

VERSIONS_ROOT = configured_path(
    "COOKIE_VERSIONS_DIR",
    PROJECT_ROOT / "versions"
)

BENCHMARK_RESULTS = configured_path(
    "COOKIE_BENCHMARK_DIR",
    RESULTS_ROOT / "stockfish_benchmarks"
)

CHAMPIONSHIP_RESULTS = configured_path(
    "COOKIE_CHAMPIONSHIP_DIR",
    RESULTS_ROOT / "championship"
)

PILOT_DIRECTORY = configured_path(
    "COOKIE_PILOT_DIR",
    RESULTS_ROOT / "pilot"
)
