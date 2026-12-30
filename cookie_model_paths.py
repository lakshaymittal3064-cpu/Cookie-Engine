import os
from pathlib import Path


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
