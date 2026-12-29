"""Managed Cookie Engine installation layout."""

import os
import sys
import stat

from pathlib import Path

from cookie_manifest import (
    validate_version,
    ManifestError
)


DIRECTORY_NAME = "CookieEngineInstallations"

MARKER_NAME = "installation.json"

MARKER_CONTENT = (
    b'{"product":"CookieEngine","schema":1}\n'
)


class InstallationError(Exception):
    pass


def installation_root():

    if sys.platform == "win32":

        base = Path(
            os.environ.get("LOCALAPPDATA")
            or Path.home() / "AppData" / "Local"
        )

    elif sys.platform == "darwin":

        base = (
            Path.home()
            / "Library"
            / "Application Support"
        )

    else:

        base = Path(
            os.environ.get("XDG_DATA_HOME")
            or Path.home() / ".local" / "share"
        )

        if not base.is_absolute():
            base = Path.home() / ".local" / "share"

    return base / DIRECTORY_NAME


def inspect_path(path):

    try:
        info = path.lstat()

    except OSError as exc:

        raise InstallationError(
            "Installation path is unavailable."
        ) from exc

    if (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & 0x400
    ):
        raise InstallationError(
            "Symbolic links and reparse points are not permitted."
        )

    return info


def require_directory(path):

    info = inspect_path(path)

    if not stat.S_ISDIR(info.st_mode):
        raise InstallationError("Expected a directory.")


def normalize_root(root):

    root = Path(root)

    if not root.is_absolute() or ".." in root.parts:

        raise InstallationError(
            "Installation root must be an absolute path."
        )

    return root


def validate_directory_chain(path):

    for parent in reversed(path.parents):
        require_directory(parent)

    require_directory(path)


def validate_installation(root):

    root = normalize_root(root)

    validate_directory_chain(root)

    marker = root / MARKER_NAME

    info = inspect_path(marker)

    if not stat.S_ISREG(info.st_mode):
        raise InstallationError(
            "Invalid installation marker."
        )

    with marker.open("rb") as file:

        data = file.read(
            len(MARKER_CONTENT) + 1
        )

    if data != MARKER_CONTENT:
        raise InstallationError(
            "Unrecognized installation marker."
        )

    require_directory(root / "versions")

    return root


def initialize_installation(root=None):

    root = normalize_root(
        installation_root() if root is None else root
    )

    validate_directory_chain(root.parent)

    if root.exists() or root.is_symlink():

        return validate_installation(root)

    try:

        root.mkdir(mode=0o700, exist_ok=False)

        (root / "versions").mkdir(mode=0o700)

        with (root / MARKER_NAME).open("xb") as file:

            file.write(MARKER_CONTENT)

            file.flush()

            os.fsync(file.fileno())

    except OSError as exc:

        raise InstallationError(
            "Unable to initialize managed installation."
        ) from exc

    return validate_installation(root)


def version_directory(root, version):

    try:

        validate_version(version)

    except ManifestError as exc:

        raise InstallationError(
            "Invalid installation version."
        ) from exc

    root = validate_installation(root)

    directory = root / "versions" / version

    if directory.exists() or directory.is_symlink():

        require_directory(directory)

    return directory


def installed_engine_path(root, version, target):

    directory = version_directory(root, version)

    if target == "Windows-x64":

        name = "Cookie.exe"

    elif target in (
        "Linux-x64",
        "macOS-Intel-x64",
        "macOS-AppleSilicon-arm64"
    ):

        name = "Cookie"

    else:

        raise InstallationError("Unsupported platform.")

    path = directory / name

    if path.exists() or path.is_symlink():

        info = inspect_path(path)

        if not stat.S_ISREG(info.st_mode):

            raise InstallationError(
                "Invalid installed engine file."
            )

    return path
