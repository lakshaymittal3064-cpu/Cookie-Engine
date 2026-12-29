import io
import json
import hashlib
import unittest

from unittest.mock import patch
from urllib.error import URLError

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey
)

from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat
)

from cookie_manifest import (
    REPOSITORY,
    PLATFORMS,
    package_name
)

from cookie_signatures import (
    signature_payload,
    MAX_MANIFEST_SIZE
)

from cookie_downloader import (
    DownloadError,
    DownloadCancelled,
    stage_release,
    validate_redirect
)


INSTALLED = "v0.13.0"
VERSION = "v0.14.0"
TARGET = "Windows-x64"

PACKAGE = b"Cookie Engine test download" * 10000


class DownloaderTests(unittest.TestCase):

    def setUp(self):

        self.key = Ed25519PrivateKey.generate()

        self.public_key = (
            self.key.public_key().public_bytes(
                Encoding.Raw,
                PublicFormat.Raw
            )
        )

        self.filename = package_name(VERSION, TARGET)

        data = {
            "schema": 1,
            "repository": REPOSITORY,
            "version": VERSION,
            "channel": "stable",
            "packages": {
                target: {
                    "name": package_name(VERSION, target),
                    "size": len(PACKAGE),
                    "sha256": hashlib.sha256(
                        PACKAGE
                    ).hexdigest()
                }
                for target in PLATFORMS
            }
        }

        manifest = json.dumps(data).encode("utf-8")

        signature = self.key.sign(
            signature_payload(manifest)
        )

        self.assets = {
            "release-manifest.json": manifest,
            "release-manifest.sig": signature,
            self.filename: PACKAGE
        }

        self.requests = []

        patcher = patch(
            "cookie_downloader.open_asset",
            side_effect=self.fake_download
        )

        self.mock_download = patcher.start()

        self.addCleanup(patcher.stop)

    def fake_download(self, version, filename):

        self.requests.append(filename)

        return io.BytesIO(self.assets[filename])

    def stage(self, **kwargs):

        return stage_release(
            INSTALLED,
            VERSION,
            TARGET,
            self.public_key,
            **kwargs
        )

    def test_successful_download(self):

        progress = []

        with self.stage(
            progress=lambda done, total:
                progress.append((done, total))
        ) as path:

            self.assertTrue(path.exists())

            self.assertEqual(
                path.read_bytes(),
                PACKAGE
            )

            self.assertEqual(
                self.requests,
                [
                    "release-manifest.json",
                    "release-manifest.sig",
                    self.filename
                ]
            )

        self.assertFalse(path.exists())

        self.assertEqual(
            progress[-1],
            (len(PACKAGE), len(PACKAGE))
        )

    def test_invalid_signature(self):

        self.assets["release-manifest.sig"] = b"x" * 64

        with self.assertRaises(DownloadError):

            with self.stage():
                self.fail("Invalid signature accepted.")

        self.assertNotIn(
            self.filename,
            self.requests
        )

    def test_downgrade_rejected(self):

        for installed in ("v0.14.0", "v0.15.0"):

            with self.subTest(installed=installed):

                with self.assertRaises(DownloadError):

                    with stage_release(
                        installed,
                        VERSION,
                        TARGET,
                        self.public_key
                    ):
                        self.fail("Invalid update accepted.")

        self.assertEqual(self.requests, [])

    def test_corrupted_download(self):

        self.assets[self.filename] = (
            b"X" + PACKAGE[1:]
        )

        with self.assertRaises(DownloadError):

            with self.stage():
                self.fail("Corrupted package accepted.")

    def test_truncated_download(self):

        self.assets[self.filename] = PACKAGE[:-1]

        with self.assertRaises(DownloadError):

            with self.stage():
                self.fail("Truncated package accepted.")

    def test_oversized_download(self):

        self.assets[self.filename] = PACKAGE + b"x"

        with self.assertRaises(DownloadError):

            with self.stage():
                self.fail("Oversized package accepted.")

    def test_cancel_download(self):

        state = {"cancelled": False}

        def progress(done, total):

            state["cancelled"] = True

        with self.assertRaises(DownloadCancelled):

            with self.stage(
                progress=progress,
                cancelled=lambda: state["cancelled"]
            ):
                self.fail("Cancelled download accepted.")

    def test_offline(self):

        self.mock_download.side_effect = URLError(
            "Offline"
        )

        with self.assertRaises(DownloadError):

            with self.stage():
                self.fail("Offline download accepted.")

    def test_oversized_manifest(self):

        self.assets["release-manifest.json"] = (
            b"x" * (MAX_MANIFEST_SIZE + 1)
        )

        with self.assertRaises(DownloadError):

            with self.stage():
                self.fail("Oversized manifest accepted.")

        self.assertNotIn(
            self.filename,
            self.requests
        )

    def test_redirect_validation(self):

        for url in (
            "http://release-assets.githubusercontent.com/file",
            "https://example.com/file",
            "https://release-assets.githubusercontent.com.example.com/file",
            "https://release-assets.githubusercontent.com:8080/file"
        ):

            with self.subTest(url=url):

                with self.assertRaises(DownloadError):
                    validate_redirect(url)

        validate_redirect(
            "https://release-assets.githubusercontent.com/file"
        )

        validate_redirect(
            "https://objects.githubusercontent.com/file"
        )


if __name__ == "__main__":
    unittest.main()
