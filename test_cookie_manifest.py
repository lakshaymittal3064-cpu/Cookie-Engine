import json
import hashlib
import tempfile
import unittest

from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey
)

from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat
)

from cookie_signatures import (
    signature_payload,
    SignatureError
)

from cookie_manifest import (
    ManifestError,
    REPOSITORY,
    PLATFORMS,
    MAX_PACKAGE_SIZE,
    package_name,
    verify_manifest,
    verify_package
)


VERSION = "v0.14.0"
TARGET = "Windows-x64"

TEST_PACKAGE = b"Cookie Engine test package"


class ManifestTests(unittest.TestCase):

    def setUp(self):

        self.key = Ed25519PrivateKey.generate()

        self.public_key = (
            self.key.public_key().public_bytes(
                Encoding.Raw,
                PublicFormat.Raw
            )
        )

        self.data = {
            "schema": 1,
            "repository": REPOSITORY,
            "version": VERSION,
            "channel": "stable",
            "packages": {
                platform_name: {
                    "name": package_name(
                        VERSION,
                        platform_name
                    ),
                    "size": len(TEST_PACKAGE),
                    "sha256": hashlib.sha256(
                        TEST_PACKAGE
                    ).hexdigest()
                }
                for platform_name in PLATFORMS
            }
        }

    def sign(self, manifest):

        return self.key.sign(
            signature_payload(manifest)
        )

    def verify(self, version=VERSION, target=TARGET):

        manifest = json.dumps(
            self.data
        ).encode("utf-8")

        return verify_manifest(
            manifest,
            self.sign(manifest),
            self.public_key,
            version,
            target
        )

    def test_valid_manifest(self):

        self.assertEqual(
            self.verify()["name"],
            "Cookie-v0.14.0-Windows-x64.zip"
        )

    def test_all_platforms(self):

        for target in PLATFORMS:

            with self.subTest(target=target):

                self.assertEqual(
                    self.verify(target=target)["name"],
                    package_name(VERSION, target)
                )

    def test_tampered_manifest(self):

        original = json.dumps(
            self.data
        ).encode("utf-8")

        modified = original.replace(
            b"v0.14.0", b"v0.99.0"
        )

        with self.assertRaises(SignatureError):

            verify_manifest(
                modified,
                self.sign(original),
                self.public_key,
                VERSION,
                TARGET
            )

    def test_wrong_release_version(self):

        with self.assertRaises(ManifestError):

            self.verify(version="v0.15.0")

    def test_wrong_repository(self):

        self.data["repository"] = "unknown/repository"

        with self.assertRaises(ManifestError):

            self.verify()

    def test_wrong_channel(self):

        self.data["channel"] = "experimental"

        with self.assertRaises(ManifestError):

            self.verify()

    def test_missing_platform(self):

        del self.data["packages"][TARGET]

        with self.assertRaises(ManifestError):

            self.verify()

    def test_invalid_filename(self):

        self.data["packages"][TARGET]["name"] = (
            "../unexpected.zip"
        )

        with self.assertRaises(ManifestError):

            self.verify()

    def test_invalid_hash(self):

        self.data["packages"][TARGET]["sha256"] = (
            "invalid"
        )

        with self.assertRaises(ManifestError):

            self.verify()

    def test_invalid_size(self):

        for size in (0, -1, True, MAX_PACKAGE_SIZE + 1):

            with self.subTest(size=size):

                self.data["packages"][TARGET]["size"] = size

                with self.assertRaises(ManifestError):

                    self.verify()

    def test_duplicate_fields(self):

        manifest = b'{"schema":1,"schema":2}'

        with self.assertRaises(ManifestError):

            verify_manifest(
                manifest,
                self.sign(manifest),
                self.public_key,
                VERSION,
                TARGET
            )

    def test_valid_package(self):

        trusted = self.verify()

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / trusted["name"]

            path.write_bytes(TEST_PACKAGE)

            self.assertTrue(
                verify_package(path, trusted)
            )

    def test_tampered_package(self):

        trusted = self.verify()

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / trusted["name"]

            path.write_bytes(
                b"X" + TEST_PACKAGE[1:]
            )

            with self.assertRaises(ManifestError):

                verify_package(path, trusted)

    def test_truncated_package(self):

        trusted = self.verify()

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / trusted["name"]

            path.write_bytes(TEST_PACKAGE[:-1])

            with self.assertRaises(ManifestError):

                verify_package(path, trusted)


if __name__ == "__main__":
    unittest.main()
