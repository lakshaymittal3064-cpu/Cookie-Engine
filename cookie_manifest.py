"""Authenticated release manifest verification."""

import json
import hashlib
import hmac
import re

from pathlib import Path

from cookie_version import parse_version

from cookie_signatures import verify_signature


REPOSITORY = "lakshaymittal3064-cpu/Cookie-Engine"

MANIFEST_SCHEMA = 1

MAX_PACKAGE_SIZE = 512 * 1024 * 1024

PLATFORMS = {
    "Windows-x64": "zip",
    "Linux-x64": "tar.gz",
    "macOS-Intel-x64": "tar.gz",
    "macOS-AppleSilicon-arm64": "tar.gz"
}


class ManifestError(Exception):
    pass


def validate_version(version):

    try:

        parts = parse_version(version)

        canonical = "v" + ".".join(map(str, parts))

        if version != canonical:
            raise ValueError("Noncanonical version.")

    except (ValueError, TypeError) as exc:

        raise ManifestError(
            "Invalid release version."
        ) from exc


def package_name(version, platform_name):

    validate_version(version)

    if platform_name not in PLATFORMS:

        raise ManifestError("Unsupported platform.")

    extension = PLATFORMS[platform_name]

    return f"Cookie-{version}-{platform_name}.{extension}"


def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:
            raise ManifestError("Duplicate manifest field.")

        result[key] = value

    return result


def verify_manifest(
    manifest,
    signature,
    public_key,
    expected_version,
    target_platform
):

    verify_signature(
        manifest,
        signature,
        public_key
    )

    validate_version(expected_version)

    try:

        data = json.loads(
            manifest.decode("utf-8"),
            object_pairs_hook=reject_duplicate_keys
        )

    except (ValueError, UnicodeError, RecursionError) as exc:

        raise ManifestError(
            "Invalid manifest JSON."
        ) from exc

    if not isinstance(data, dict):
        raise ManifestError("Invalid manifest structure.")

    if set(data) != {
        "schema", "repository", "version",
        "channel", "packages"
    }:
        raise ManifestError("Unexpected manifest fields.")

    if (
        type(data["schema"]) is not int
        or data["schema"] != MANIFEST_SCHEMA
    ):
        raise ManifestError("Unsupported manifest schema.")

    if data["repository"] != REPOSITORY:
        raise ManifestError("Unexpected release repository.")

    validate_version(data["version"])

    if data["version"] != expected_version:
        raise ManifestError("Release version mismatch.")

    if data["channel"] != "stable":
        raise ManifestError("Unsupported release channel.")

    packages = data["packages"]

    if not isinstance(packages, dict):
        raise ManifestError("Invalid package list.")

    if set(packages) != set(PLATFORMS):
        raise ManifestError("Incomplete release platform list.")

    for platform_name, package in packages.items():

        if not isinstance(package, dict):
            raise ManifestError("Invalid package entry.")

        if set(package) != {"name", "size", "sha256"}:
            raise ManifestError("Unexpected package fields.")

        expected_name = package_name(
            expected_version,
            platform_name
        )

        if package["name"] != expected_name:
            raise ManifestError("Unexpected package filename.")

        size = package["size"]

        if (
            type(size) is not int
            or not 0 < size <= MAX_PACKAGE_SIZE
        ):
            raise ManifestError("Invalid package size.")

        digest = package["sha256"]

        if (
            not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            raise ManifestError("Invalid SHA256 digest.")

    if target_platform not in packages:
        raise ManifestError("Unsupported target platform.")

    return packages[target_platform].copy()


def verify_official_manifest(
    manifest,
    signature,
    expected_version,
    target_platform
):

    from cookie_trusted_keys import (
        TRUSTED_RELEASE_PUBLIC_KEY
    )

    return verify_manifest(
        manifest,
        signature,
        TRUSTED_RELEASE_PUBLIC_KEY,
        expected_version,
        target_platform
    )


def verify_package(path, trusted_package):

    path = Path(path)

    expected_size = trusted_package["size"]
    expected_hash = trusted_package["sha256"]

    digest = hashlib.sha256()

    total = 0

    try:

        with path.open("rb") as file:

            while True:

                chunk = file.read(1024 * 1024)

                if not chunk:
                    break

                total += len(chunk)

                if total > expected_size:
                    raise ManifestError(
                        "Package exceeds signed size."
                    )

                digest.update(chunk)

    except OSError as exc:

        raise ManifestError(
            "Unable to read downloaded package."
        ) from exc

    if total != expected_size:
        raise ManifestError("Package size mismatch.")

    if not hmac.compare_digest(
        digest.hexdigest(),
        expected_hash
    ):
        raise ManifestError("Package SHA256 mismatch.")

    return True
