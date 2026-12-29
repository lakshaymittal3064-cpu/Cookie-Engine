"""Central Cookie Engine release version."""

import re

ENGINE_NAME = "Cookie Engine"
ENGINE_VERSION = "0.13.1"
VERSION_TAG = f"v{ENGINE_VERSION}"
RELEASE_CHANNEL = "stable"


def parse_version(version):
    pattern = r"v?(0|[1-9][0-9]*)[.](0|[1-9][0-9]*)[.](0|[1-9][0-9]*)"
    match = re.fullmatch(pattern, version)

    if not match:
        raise ValueError(f"Invalid stable version: {version}")

    return tuple(int(part) for part in match.groups())


def is_update_available(installed, latest):
    return parse_version(latest) > parse_version(installed)


if __name__ == "__main__":
    print(f"{ENGINE_NAME} {VERSION_TAG}")
    print(f"Release channel: {RELEASE_CHANNEL}")
