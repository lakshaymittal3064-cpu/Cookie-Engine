import json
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

from build_release_manifest import (
    build_manifest,
    sign_manifest
)

from cookie_manifest import (
    PLATFORMS,
    ManifestError,
    package_name,
    verify_manifest,
    verify_package
)


VERSION = "v0.14.0"
TARGET = "Windows-x64"


class ReleaseBuilderTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.directory = Path(self.temp.name)

        self.key = Ed25519PrivateKey.generate()

        self.public_key = (
            self.key.public_key().public_bytes(
                Encoding.Raw,
                PublicFormat.Raw
            )
        )

        for target in PLATFORMS:

            path = self.directory / package_name(
                VERSION, target
            )

            path.write_bytes(
                f"Test package: {target}".encode("utf-8")
            )

    def test_manifest_generation(self):

        manifest = build_manifest(
            self.directory, VERSION
        )

        data = json.loads(manifest)

        self.assertEqual(data["version"], VERSION)

        self.assertEqual(
            set(data["packages"]),
            set(PLATFORMS)
        )

    def test_deterministic_manifest(self):

        first = build_manifest(
            self.directory, VERSION
        )

        second = build_manifest(
            self.directory, VERSION
        )

        self.assertEqual(first, second)

    def test_signed_release_roundtrip(self):

        manifest = build_manifest(
            self.directory, VERSION
        )

        signature = sign_manifest(
            manifest,
            self.key,
            self.public_key,
            VERSION
        )

        self.assertEqual(len(signature), 64)

        for target in PLATFORMS:

            with self.subTest(target=target):

                trusted = verify_manifest(
                    manifest,
                    signature,
                    self.public_key,
                    VERSION,
                    target
                )

                self.assertTrue(
                    verify_package(
                        self.directory / trusted["name"],
                        trusted
                    )
                )

    def test_wrong_signing_key(self):

        manifest = build_manifest(
            self.directory, VERSION
        )

        other_key = Ed25519PrivateKey.generate()

        with self.assertRaises(ManifestError):

            sign_manifest(
                manifest,
                other_key,
                self.public_key,
                VERSION
            )

    def test_missing_package(self):

        path = self.directory / package_name(
            VERSION, TARGET
        )

        path.unlink()

        with self.assertRaises(ManifestError):

            build_manifest(self.directory, VERSION)

    def test_empty_package(self):

        path = self.directory / package_name(
            VERSION, TARGET
        )

        path.write_bytes(b"")

        with self.assertRaises(ManifestError):

            build_manifest(self.directory, VERSION)

    def test_package_modified_after_signing(self):

        manifest = build_manifest(
            self.directory, VERSION
        )

        signature = sign_manifest(
            manifest,
            self.key,
            self.public_key,
            VERSION
        )

        trusted = verify_manifest(
            manifest,
            signature,
            self.public_key,
            VERSION,
            TARGET
        )

        path = self.directory / trusted["name"]

        original = path.read_bytes()

        path.write_bytes(
            bytes([original[0] ^ 1]) + original[1:]
        )

        with self.assertRaises(ManifestError):

            verify_package(path, trusted)



    def test_reviewed_manifest(self):

        from build_release_manifest import (
            manifest_fingerprint,
            confirm_review
        )

        manifest = build_manifest(
            self.directory, VERSION
        )

        digest = manifest_fingerprint(manifest)

        confirm_review(manifest, digest)

        with self.assertRaises(ManifestError):

            confirm_review(
                manifest + b" ",
                digest
            )

    def test_signed_metadata_output(self):

        from build_release_manifest import (
            write_signed_metadata
        )

        manifest = build_manifest(
            self.directory, VERSION
        )

        signature = sign_manifest(
            manifest,
            self.key,
            self.public_key,
            VERSION
        )

        output = self.directory / "signed"

        write_signed_metadata(
            output, manifest, signature
        )

        self.assertEqual(
            (output / "release-manifest.json").read_bytes(),
            manifest
        )

        self.assertEqual(
            (output / "release-manifest.sig").read_bytes(),
            signature
        )

    def test_existing_output_preserved(self):

        from build_release_manifest import (
            write_signed_metadata
        )

        output = self.directory / "signed"

        output.mkdir()

        existing = output / "important.txt"

        existing.write_bytes(b"Preserve this file")

        with self.assertRaises(FileExistsError):

            write_signed_metadata(
                output, b"test", b"test"
            )

        self.assertEqual(
            existing.read_bytes(),
            b"Preserve this file"
        )

        self.assertEqual(
            set(output.iterdir()),
            {existing}
        )


if __name__ == "__main__":
    unittest.main()
