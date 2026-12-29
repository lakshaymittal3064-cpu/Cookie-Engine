"""Atomic managed engine version activation and rollback."""

import os
import json
import stat
import tempfile

from pathlib import Path

from cookie_version import parse_version

from cookie_manifest import (
    PLATFORMS,
    ManifestError,
    validate_version,
    reject_duplicate_keys
)

from cookie_installation import (
    InstallationError,
    validate_installation,
    version_directory,
    require_directory,
    inspect_path
)

from cookie_extractor import expected_files

from cookie_activity import update_activation


STATE_NAME = "active-version.json"

MAX_STATE_SIZE = 4096


class ActivationError(InstallationError):
    pass


def check_version(version):

    try:
        validate_version(version)
    except ManifestError as exc:
        raise ActivationError("Invalid engine version.") from exc


def read_state(root, target):

    root = validate_installation(root)

    if target not in PLATFORMS:
        raise ActivationError("Unsupported platform.")

    path = root / STATE_NAME

    if not os.path.lexists(path):
        return None

    info = inspect_path(path)

    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ActivationError("Unsafe activation state file.")

    try:

        with path.open("rb") as file:
            payload = file.read(MAX_STATE_SIZE + 1)

        if len(payload) > MAX_STATE_SIZE:
            raise ActivationError("Activation state is too large.")

        state = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=reject_duplicate_keys
        )

    except (OSError, ValueError, ManifestError, RecursionError) as exc:

        raise ActivationError(
            "Unable to read activation state."
        ) from exc

    if not isinstance(state, dict):
        raise ActivationError("Invalid activation state.")

    if set(state) != {
        "schema", "target", "active", "previous", "highest"
    }:
        raise ActivationError("Unexpected activation fields.")

    if type(state["schema"]) is not int or state["schema"] != 1:
        raise ActivationError("Unsupported activation schema.")

    if state["target"] != target:
        raise ActivationError("Installation platform mismatch.")

    check_version(state["active"])
    check_version(state["highest"])

    if state["previous"] is not None:

        check_version(state["previous"])

        if state["previous"] == state["active"]:
            raise ActivationError("Invalid previous version.")

        if parse_version(state["previous"]) > parse_version(
            state["highest"]
        ):
            raise ActivationError("Invalid version history.")

    if parse_version(state["active"]) > parse_version(
        state["highest"]
    ):
        raise ActivationError("Invalid highest version.")

    return state


def candidate_engine(root, version, target):

    check_version(version)

    directory = version_directory(root, version)

    require_directory(directory)

    engine_name, allowed = expected_files(target)

    for name in allowed:

        info = inspect_path(directory / name)

        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size <= 0
        ):
            raise ActivationError("Invalid installed release file.")

    return directory / engine_name


def write_state(root, state):

    temporary = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=root,
            prefix=".activation-",
            delete=False
        ) as file:

            temporary = Path(file.name)

            payload = (
                json.dumps(state, sort_keys=True) + "\n"
            ).encode("utf-8")

            file.write(payload)
            file.flush()
            os.fsync(file.fileno())

        os.replace(
            temporary,
            root / STATE_NAME
        )

    except OSError as exc:

        raise ActivationError(
            "Unable to commit activation state."
        ) from exc

    finally:

        if temporary is not None:
            temporary.unlink(missing_ok=True)


def activate_version(root, version, target, validate):

    """Activate a previously authenticated and staged release.

    The validation callback must confirm engine readiness.
    """

    root = validate_installation(root)

    check_version(version)

    with update_activation(root):

        current = read_state(root, target)

        if current is not None:

            if parse_version(version) <= parse_version(
                current["highest"]
            ):
                raise ActivationError(
                    "Older or previously installed update rejected."
                )

            candidate_engine(
                root, current["active"], target
            )

        engine = candidate_engine(
            root, version, target
        )

        if validate(engine, version) is not True:
            raise ActivationError(
                "Candidate engine validation failed."
            )

        state = {
            "schema": 1,
            "target": target,
            "active": version,
            "previous": (
                current["active"] if current else None
            ),
            "highest": version
        }

        write_state(root, state)

        return state


def rollback_version(root, target, validate):

    root = validate_installation(root)

    with update_activation(root):

        current = read_state(root, target)

        if current is None or current["previous"] is None:
            raise ActivationError(
                "No previous version available."
            )

        previous = current["previous"]

        engine = candidate_engine(
            root, previous, target
        )

        if validate(engine, previous) is not True:
            raise ActivationError(
                "Previous engine validation failed."
            )

        state = dict(
            current,
            active=previous,
            previous=current["active"]
        )

        write_state(root, state)

        return state
