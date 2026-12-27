
import os

from pathlib import Path
from tempfile import TemporaryDirectory


ENGINE_DIRECTORY = Path(
    __file__
).resolve().parents[1]


DEFAULT_RESULTS_ROOT = (
    ENGINE_DIRECTORY.parent
    / "COOKIE_ENGINE_RESULTS"
)


STORAGE_ENV_VARIABLE = "COOKIE_RESULTS_DIR"


def get_results_root(override=None):

    if override is None:

        override = os.environ.get(
            STORAGE_ENV_VARIABLE
        )

    if override is None:

        root = DEFAULT_RESULTS_ROOT

    else:

        if not str(override).strip():

            raise ValueError(
                "Storage path cannot be empty"
            )

        root = Path(override).expanduser()

        if not root.is_absolute():

            raise ValueError(
                "Storage path must be absolute"
            )

    root = root.resolve()

    # Prevent accidental use of a missing drive.

    if not Path(root.anchor).is_dir():

        raise RuntimeError(
            f"Storage drive unavailable: {root.anchor}"
        )

    if root.exists() and not root.is_dir():

        raise RuntimeError(
            f"Storage path is not a directory: {root}"
        )

    return root


RESULTS_ROOT = get_results_root()


SELF_PLAY_DIRECTORY = (
    RESULTS_ROOT / "self_play"
)


LABELLED_DIRECTORY = (
    RESULTS_ROOT / "labelled_data"
)


DATABASE_DIRECTORY = (
    RESULTS_ROOT / "dataset_storage"
)


VALIDATED_DIRECTORY = (
    RESULTS_ROOT / "validated_data"
)


SPLIT_DIRECTORY = (
    RESULTS_ROOT / "dataset_splits"
)


def main():

    print("=" * 60)

    print("COOKIE ENGINE STORAGE CONFIGURATION")

    print("=" * 60)

    print("Engine directory:", ENGINE_DIRECTORY)

    print("Default storage:", DEFAULT_RESULTS_ROOT)

    print("Active storage:", RESULTS_ROOT)

    print(
        "Custom storage enabled:",
        STORAGE_ENV_VARIABLE in os.environ
    )

    print("\nDATASET DIRECTORIES")

    directories = {

        "Self-play": SELF_PLAY_DIRECTORY,

        "Labelled data": LABELLED_DIRECTORY,

        "Database": DATABASE_DIRECTORY,

        "Validated data": VALIDATED_DIRECTORY,

        "Dataset splits": SPLIT_DIRECTORY

    }

    for name, directory in directories.items():

        print(f"{name}: {directory}")

        assert directory.parent == RESULTS_ROOT

    print("\nDirectory structure test: PASSED")

    # Test an alternative storage path
    # without modifying existing datasets.

    with TemporaryDirectory() as temporary:

        custom_path = (
            Path(temporary)
            / "cookie_test_storage"
        )

        selected = get_results_root(
            custom_path
        )

        assert selected == custom_path.resolve()

        assert not selected.exists()

    print("Custom storage path test: PASSED")

    # Reject relative storage paths.

    try:

        get_results_root(
            "relative_storage"
        )

    except ValueError:

        print("Relative path protection: PASSED")

    else:

        raise AssertionError(
            "Relative path was accepted"
        )

    print("\nALL STORAGE CONFIGURATION TESTS PASSED")


if __name__ == "__main__":

    main()