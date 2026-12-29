import tempfile
import unittest

from pathlib import Path

from cookie_installation import (
    InstallationError,
    MARKER_NAME,
    MARKER_CONTENT,
    initialize_installation,
    validate_installation,
    version_directory,
    installed_engine_path
)


class InstallationTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp.cleanup)

        self.directory = Path(self.temp.name).resolve()

        self.root = self.directory / "CookieEngineInstallations"

    def test_initialize_installation(self):

        root = initialize_installation(self.root)

        self.assertEqual(root, self.root)

        self.assertTrue(
            (root / "versions").is_dir()
        )

        self.assertEqual(
            (root / MARKER_NAME).read_bytes(),
            MARKER_CONTENT
        )

    def test_existing_installation(self):

        initialize_installation(self.root)

        self.assertEqual(
            initialize_installation(self.root),
            self.root
        )

    def test_unrecognized_directory(self):

        self.root.mkdir()

        existing = self.root / "important.txt"

        existing.write_bytes(b"Preserve this file")

        with self.assertRaises(InstallationError):

            initialize_installation(self.root)

        self.assertEqual(
            existing.read_bytes(),
            b"Preserve this file"
        )

    def test_invalid_marker(self):

        initialize_installation(self.root)

        (self.root / MARKER_NAME).write_bytes(
            b"Invalid marker"
        )

        with self.assertRaises(InstallationError):

            validate_installation(self.root)

    def test_version_directory(self):

        initialize_installation(self.root)

        result = version_directory(
            self.root,
            "v0.14.0"
        )

        self.assertEqual(
            result,
            self.root / "versions" / "v0.14.0"
        )

        self.assertFalse(result.exists())

    def test_invalid_versions(self):

        initialize_installation(self.root)

        for version in (
            "../unexpected",
            "v0.14.0/extra",
            "0.14.0",
            "v0.14.0-beta",
            "invalid"
        ):

            with self.subTest(version=version):

                with self.assertRaises(InstallationError):

                    version_directory(
                        self.root,
                        version
                    )

    def test_platform_engine_paths(self):

        initialize_installation(self.root)

        for target, filename in (
            ("Windows-x64", "Cookie.exe"),
            ("Linux-x64", "Cookie"),
            ("macOS-Intel-x64", "Cookie"),
            ("macOS-AppleSilicon-arm64", "Cookie")
        ):

            with self.subTest(target=target):

                path = installed_engine_path(
                    self.root,
                    "v0.14.0",
                    target
                )

                self.assertEqual(path.name, filename)

    def test_unsupported_platform(self):

        initialize_installation(self.root)

        with self.assertRaises(InstallationError):

            installed_engine_path(
                self.root,
                "v0.14.0",
                "unknown-platform"
            )

    def test_invalid_version_directory(self):

        initialize_installation(self.root)

        path = self.root / "versions" / "v0.14.0"

        path.write_bytes(b"Unexpected file")

        with self.assertRaises(InstallationError):

            version_directory(
                self.root,
                "v0.14.0"
            )

    def test_symbolic_link_directory(self):

        initialize_installation(self.root)

        outside = self.directory / "outside"

        outside.mkdir()

        link = self.root / "versions" / "v0.14.0"

        try:

            link.symlink_to(
                outside,
                target_is_directory=True
            )

        except OSError:

            self.skipTest(
                "Symbolic link creation unavailable."
            )

        with self.assertRaises(InstallationError):

            version_directory(
                self.root,
                "v0.14.0"
            )


if __name__ == "__main__":
    unittest.main()
