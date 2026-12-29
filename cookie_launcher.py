"""Stable UCI launcher for managed Cookie installations."""

import tempfile
import subprocess
import os

from pathlib import Path

from cookie_installation import (
    InstallationError,
    validate_installation
)

from cookie_activity import engine_session

from cookie_activation import (
    read_state,
    candidate_engine
)


class LauncherError(InstallationError):
    pass


def run_engine(engine):

    """Preserve the chess GUI's UCI input and output streams."""

    with tempfile.TemporaryDirectory(
        prefix="cookie-session-"
    ) as directory:

        try:

            result = subprocess.run(
                [str(engine)],
                cwd=directory,
                env=dict(
                    os.environ,
                    COOKIE_MANAGED_INSTALLATION_ROOT=str(
                        Path(engine).resolve().parents[2]
                    )
                ),
                check=False
            )

        except OSError as exc:

            raise LauncherError(
                "Unable to start managed engine."
            ) from exc

        return result.returncode


def launch_managed_engine(
    root,
    target,
    authenticate,
    *,
    runner=run_engine
):

    """Launch an authenticated active engine under a shared lock."""

    root = validate_installation(root)

    with engine_session(root):

        state = read_state(root, target)

        if state is None:

            raise LauncherError(
                "No active Cookie Engine installation."
            )

        version = state["active"]

        engine = candidate_engine(
            root,
            version,
            target
        )

        if authenticate(engine, version, target) is not True:

            raise LauncherError(
                "Managed engine authentication failed."
            )

        return runner(engine)
