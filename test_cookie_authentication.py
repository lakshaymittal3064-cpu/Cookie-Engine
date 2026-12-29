import zipfile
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
    package_name
)

from cookie_installation import (
    initialize_installation,
    version_directory
)

from cookie_activity import engine_session

from cookie_authentication import (
    AuthenticationError,
    record_directory,
    persist_record,
    authenticate_installed
)


VERSION = "v0.14.0"

TARGET = "Windows-x64"

FILES = {
    "Cookie.exe": b"Simulated Cookie executable",
    "LICENSE": b"Test license",
    "README.md": b"Test documentation"
}


class AuthenticationTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp.cleanup)

        self.directory = Path(self.temp.name).resolve()

        self.root = self.directory / "installation"

        initialize_installation(self.root)

        self.installed = version_directory(
            self.root, VERSION
        )

        self.installed.mkdir()

        for name, content in FILES.items():

            (self.installed / name).write_bytes(content)

        for target in PLATFORMS:

            path = self.directory / package_name(
                VERSION, target
            )

            if target == TARGET:

                with zipfile.ZipFile(path, "w") as archive:

                    for name, content in FILES.items():

                        archive.writestr(name, content)

            else:

                path.write_bytes(b"Simulated package")

        self.package = (
            self.directory
            / package_name(VERSION, TARGET)
        )

        self.key = Ed25519PrivateKey.generate()

        self.public_key = (
            self.key.public_key().public_bytes(
                Encoding.Raw,
                PublicFormat.Raw
            )
        )

        self.manifest = build_manifest(
            self.directory, VERSION
        )

        self.signature = sign_manifest(
            self.manifest,
            self.key,
            self.public_key,
            VERSION
        )

        self.record = record_directory(
            self.root, VERSION
        )

    def persist(self):

        return persist_record(
            self.root,
            VERSION,
            TARGET,
            self.package,
            self.manifest,
            self.signature,
            self.public_key
        )

    def authenticate(self, key=None):

        with engine_session(self.root):

            return authenticate_installed(
                self.root,
                VERSION,
                TARGET,
                self.public_key if key is None else key
            )

    def test_valid_record(self):

        self.assertTrue(self.persist())

        self.assertTrue(self.authenticate())

    def test_missing_record(self):

        with self.assertRaises(AuthenticationError):

            self.authenticate()

    def test_wrong_public_key(self):

        self.persist()

        other = Ed25519PrivateKey.generate()

        key = other.public_key().public_bytes(
            Encoding.Raw,
            PublicFormat.Raw
        )

        with self.assertRaises(AuthenticationError):

            self.authenticate(key)

    def test_modified_manifest(self):

        self.persist()

        path = self.record / "release-manifest.json"

        path.write_bytes(
            path.read_bytes() + b" "
        )

        with self.assertRaises(AuthenticationError):

            self.authenticate()

    def test_modified_archive(self):

        self.persist()

        path = self.record / self.package.name

        path.write_bytes(
            path.read_bytes() + b"unexpected"
        )

        with self.assertRaises(AuthenticationError):

            self.authenticate()

    def test_modified_installed_engine(self):

        self.persist()

        (self.installed / "Cookie.exe").write_bytes(
            b"Modified executable"
        )

        with self.assertRaises(AuthenticationError):

            self.authenticate()

    def test_existing_record_reused(self):

        self.assertTrue(self.persist())

        self.assertTrue(self.persist())

        self.assertTrue(self.authenticate())

    def test_unexpected_record_file(self):

        self.persist()

        (self.record / "unexpected.txt").write_bytes(
            b"Unexpected file"
        )

        with self.assertRaises(AuthenticationError):

            self.authenticate()

    def test_invalid_installation_prevents_record(self):

        (self.installed / "Cookie.exe").write_bytes(
            b"Invalid engine"
        )

        with self.assertRaises(AuthenticationError):

            self.persist()

        self.assertFalse(self.record.exists())


if __name__ == "__main__":
    unittest.main()
