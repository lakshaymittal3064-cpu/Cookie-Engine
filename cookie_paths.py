from training_data.storage_config import RESULTS_ROOT
from cookie_model_paths import (
    PROJECT_ROOT,
    configured_path,
    MODELS_ROOT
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
