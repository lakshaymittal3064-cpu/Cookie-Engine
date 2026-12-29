"""Command-line entry point for the managed UCI launcher."""

import sys

from cookie_managed import launch_official_engine

from cookie_installation import InstallationError

from cookie_activity import EngineBusyError

from cookie_updater import UpdateError


def main():

    try:

        return launch_official_engine()

    except EngineBusyError:

        print(
            "Cookie Launcher: Update in progress.",
            file=sys.stderr
        )

        return 2

    except (InstallationError, UpdateError, OSError):

        print(
            "Cookie Launcher: No authenticated engine "
            "could be started.",
            file=sys.stderr
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
