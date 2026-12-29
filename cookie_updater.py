"""Cookie Engine release discovery and update detection."""

import json
import platform
import sys

from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from cookie_version import (
    parse_version,
    is_update_available
)


REPOSITORY = "lakshaymittal3064-cpu/Cookie-Engine"

API_URL = (
    f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
)

DOWNLOAD_BASE = (
    f"https://github.com/{REPOSITORY}/releases/download"
)

MAX_RESPONSE_BYTES = 2 * 1024 * 1024


class UpdateError(Exception):
    pass


def detect_platform():

    machine = platform.machine().lower()

    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        return "Windows-x64", "zip"

    if sys.platform.startswith("linux") and machine in ("amd64", "x86_64"):
        return "Linux-x64", "tar.gz"

    if sys.platform == "darwin":

        if machine == "x86_64":
            return "macOS-Intel-x64", "tar.gz"

        if machine == "arm64":
            return "macOS-AppleSilicon-arm64", "tar.gz"

    raise UpdateError("Unsupported operating system or architecture.")


def fetch_latest_release():

    request = Request(
        API_URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "CookieManager",
            "X-GitHub-Api-Version": "2026-03-10"
        }
    )

    try:

        with urlopen(request, timeout=10) as response:

            if response.geturl() != API_URL:
                raise UpdateError("Unexpected release API redirect.")

            payload = response.read(MAX_RESPONSE_BYTES + 1)

            if len(payload) > MAX_RESPONSE_BYTES:
                raise UpdateError("Release response is too large.")

            return json.loads(payload)

    except HTTPError as exc:
        exc.close()

        if exc.code == 404:
            raise UpdateError(
                "Repository unavailable or no public release exists."
            ) from exc

        if exc.code in (403, 429):
            raise UpdateError(
                "GitHub access restricted or API rate limit reached."
            ) from exc

        raise UpdateError(
            f"GitHub returned HTTP {exc.code}."
        ) from exc

    except (URLError, TimeoutError, OSError) as exc:

        raise UpdateError(
            "Unable to connect to GitHub."
        ) from exc

    except (json.JSONDecodeError, UnicodeError) as exc:

        raise UpdateError(
            "Invalid release response."
        ) from exc


def find_asset(release, name):

    assets = release.get("assets", [])

    if not isinstance(assets, list):
        raise UpdateError("Invalid release asset list.")

    matches = [
        asset for asset in assets
        if isinstance(asset, dict)
        and asset.get("name") == name
    ]

    if len(matches) != 1:
        raise UpdateError(
            f"Required release asset unavailable: {name}"
        )

    asset = matches[0]

    expected_url = (
        f"{DOWNLOAD_BASE}/{release['tag_name']}/{name}"
    )

    if asset.get("browser_download_url") != expected_url:
        raise UpdateError("Unexpected release asset URL.")

    if asset.get("state") != "uploaded":
        raise UpdateError("Release asset is not ready.")

    size = asset.get("size")

    if type(size) is not int or size <= 0:
        raise UpdateError("Invalid release asset size.")

    return {
        "name": name,
        "url": expected_url,
        "size": size
    }


def check_release(installed, release, target=None):

    parse_version(installed)

    if not isinstance(release, dict):
        raise UpdateError("Invalid release information.")

    if (
        release.get("draft") is not False
        or release.get("prerelease") is not False
    ):
        raise UpdateError(
            "Release is not an approved stable release."
        )

    latest = release.get("tag_name")

    if not isinstance(latest, str) or not latest.startswith("v"):
        raise UpdateError("Invalid release version.")

    try:
        parse_version(latest)
    except ValueError as exc:
        raise UpdateError("Unsupported release version.") from exc

    result = {
        "status": "up_to_date",
        "installed": installed,
        "latest": latest,
        "release_notes": "",
        "package": None,
        "checksums": None
    }

    if not is_update_available(installed, latest):
        return result

    platform_name, extension = target or detect_platform()

    filename = (
        f"Cookie-{latest}-{platform_name}.{extension}"
    )

    result["package"] = find_asset(release, filename)

    result["checksums"] = find_asset(
        release,
        "SHA256SUMS.txt"
    )

    notes = release.get("body")

    if isinstance(notes, str):
        result["release_notes"] = notes[:20000]

    result["status"] = "update_available"

    return result


def check_for_updates(installed, channel="stable"):

    if channel != "stable":
        raise UpdateError(
            "Selected release channel is not supported yet."
        )

    release = fetch_latest_release()

    return check_release(installed, release)


if __name__ == "__main__":

    from cookie_version import VERSION_TAG

    try:

        result = check_for_updates(VERSION_TAG)

        print(json.dumps(result, indent=4))

    except UpdateError as exc:

        print("UPDATE CHECK:", exc)

        sys.exit(1)
