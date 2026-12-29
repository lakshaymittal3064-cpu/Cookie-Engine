"""Authenticated Cookie release downloads."""

import io
import tempfile
import time

from pathlib import Path
from contextlib import contextmanager
from http.client import HTTPException

from urllib.parse import urlsplit
from urllib.request import (
    Request,
    build_opener,
    HTTPRedirectHandler
)
from urllib.error import HTTPError, URLError

from cookie_version import is_update_available

from cookie_updater import detect_platform, DOWNLOAD_BASE

from cookie_manifest import (
    ManifestError,
    validate_version,
    package_name,
    verify_manifest,
    verify_package
)

from cookie_signatures import (
    SignatureError,
    MAX_MANIFEST_SIZE,
    SIGNATURE_SIZE
)


CHUNK_SIZE = 64 * 1024

NETWORK_TIMEOUT = 10

TRANSFER_TIMEOUT = 300

ASSET_HOSTS = {
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com"
}


class DownloadError(Exception):
    pass


class DownloadCancelled(DownloadError):
    pass


def validate_redirect(url):

    try:
        parsed = urlsplit(url)

        allowed = (
            parsed.scheme == "https"
            and parsed.hostname in ASSET_HOSTS
            and parsed.username is None
            and parsed.password is None
            and parsed.port in (None, 443)
            and not parsed.fragment
        )

    except ValueError:
        allowed = False

    if not allowed:
        raise DownloadError("Untrusted download redirect.")


class AssetRedirectHandler(HTTPRedirectHandler):

    def redirect_request(
        self, req, fp, code, msg, headers, newurl
    ):

        validate_redirect(newurl)

        return super().redirect_request(
            req, fp, code, msg, headers, newurl
        )


def open_asset(version, filename):

    validate_version(version)

    url = f"{DOWNLOAD_BASE}/{version}/{filename}"

    request = Request(
        url,
        headers={
            "User-Agent": "CookieManager",
            "Accept": "application/octet-stream",
            "Accept-Encoding": "identity"
        }
    )

    opener = build_opener(AssetRedirectHandler())

    response = opener.open(
        request,
        timeout=NETWORK_TIMEOUT
    )

    try:

        if response.geturl() != url:
            validate_redirect(response.geturl())

        if response.status != 200:
            raise DownloadError("Unexpected download status.")

    except Exception:

        response.close()
        raise

    return response


def check_cancelled(cancelled):

    if cancelled is not None and cancelled():
        raise DownloadCancelled("Download cancelled.")


def transfer(
    version,
    filename,
    output,
    limit,
    progress=None,
    cancelled=None
):

    total = 0

    deadline = time.monotonic() + TRANSFER_TIMEOUT

    check_cancelled(cancelled)

    try:

        with open_asset(version, filename) as response:

            while True:

                check_cancelled(cancelled)

                if time.monotonic() >= deadline:
                    raise DownloadError("Download timed out.")

                chunk = response.read(
                    min(CHUNK_SIZE, limit - total + 1)
                )

                check_cancelled(cancelled)

                if not chunk:
                    break

                total += len(chunk)

                if total > limit:
                    raise DownloadError(
                        "Download exceeds permitted size."
                    )

                output.write(chunk)

                if progress is not None:
                    progress(total, limit)

    except HTTPError as exc:

        status = exc.code
        exc.close()

        raise DownloadError(
            f"GitHub download failed: HTTP {status}."
        ) from exc

    except (URLError, OSError, HTTPException) as exc:

        raise DownloadError(
            "Download connection or storage error."
        ) from exc

    return total


def download_metadata(version, filename, limit, cancelled=None):

    output = io.BytesIO()

    transfer(
        version,
        filename,
        output,
        limit,
        cancelled=cancelled
    )

    return output.getvalue()


@contextmanager
def stage_release(
    installed,
    version,
    target,
    public_key,
    progress=None,
    cancelled=None,
    *,
    include_metadata=False
):

    validate_version(installed)
    validate_version(version)

    if not is_update_available(installed, version):
        raise DownloadError(
            "Downgrade or identical version rejected."
        )

    filename = package_name(version, target)

    with tempfile.TemporaryDirectory(
        prefix="cookie-update-"
    ) as directory:

        try:

            manifest = download_metadata(
                version,
                "release-manifest.json",
                MAX_MANIFEST_SIZE,
                cancelled
            )

            signature = download_metadata(
                version,
                "release-manifest.sig",
                SIGNATURE_SIZE,
                cancelled
            )

            trusted = verify_manifest(
                manifest,
                signature,
                public_key,
                version,
                target
            )

            check_cancelled(cancelled)

            path = Path(directory) / filename

            with path.open("xb") as output:

                transfer(
                    version,
                    filename,
                    output,
                    trusted["size"],
                    progress,
                    cancelled
                )

            verify_package(path, trusted)

            check_cancelled(cancelled)

        except (ManifestError, SignatureError) as exc:

            raise DownloadError(
                "Release authentication failed."
            ) from exc

        if include_metadata:
            yield path, manifest, signature
        else:
            yield path


def stage_official_update(
    installed,
    version,
    progress=None,
    cancelled=None
):

    from cookie_trusted_keys import (
        TRUSTED_RELEASE_PUBLIC_KEY
    )

    target, _ = detect_platform()

    return stage_release(
        installed,
        version,
        target,
        TRUSTED_RELEASE_PUBLIC_KEY,
        progress,
        cancelled
    )
