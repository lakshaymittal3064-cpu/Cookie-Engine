import io
import tempfile
import unittest

from pathlib import Path

from contextlib import redirect_stdout, redirect_stderr

from unittest.mock import patch

import cookie_managed as managed

import cookie_launcher_entry as launcher

from cookie_installation import (
    validate_installation,
    InstallationError
)

from cookie_activity import EngineBusyError


class BootstrapTests(unittest.TestCase):

    def setUp(self):

        temporary = tempfile.TemporaryDirectory()

        self.addCleanup(temporary.cleanup)

        self.root = (
            Path(temporary.name).resolve()
            / "CookieEngineInstallations"
        )

        for patcher in (
            patch(
                "cookie_managed.installation_root",
                return_value=self.root
            ),
            patch(
                "cookie_managed.detect_platform",
                return_value=("Windows-x64", "zip")
            )
        ):

            patcher.start()

            self.addCleanup(patcher.stop)

        installer = patch(
            "cookie_managed.install_release",
            return_value={"active": "v0.14.0"}
        )

        self.install = installer.start()

        self.addCleanup(installer.stop)

    def test_initial_installation(self):

        managed.install_official_update(
            "v0.13.0", "v0.14.0"
        )

        self.assertEqual(
            validate_installation(self.root),
            self.root
        )

        self.install.assert_called_once()

    def test_existing_installation_reused(self):

        managed.install_official_update(
            "v0.13.0", "v0.14.0"
        )

        managed.install_official_update(
            "v0.14.0", "v0.15.0"
        )

        self.assertEqual(
            self.install.call_count, 2
        )

    def test_invalid_version_prevents_initialization(self):

        for version in (
            "invalid",
            "v0.12.0",
            "v0.13.0"
        ):

            with self.subTest(version=version):

                with self.assertRaises(InstallationError):

                    managed.install_official_update(
                        "v0.13.0", version
                    )

        self.assertFalse(self.root.exists())

        self.install.assert_not_called()

    def test_unrecognized_directory_preserved(self):

        self.root.mkdir()

        existing = self.root / "important.txt"

        existing.write_bytes(b"Preserve this file")

        with self.assertRaises(InstallationError):

            managed.install_official_update(
                "v0.13.0", "v0.14.0"
            )

        self.assertEqual(
            existing.read_bytes(),
            b"Preserve this file"
        )

        self.install.assert_not_called()


class LauncherEntryTests(unittest.TestCase):

    @patch("cookie_launcher_entry.launch_official_engine")
    def test_successful_launch(self, launch):

        launch.return_value = 0

        stdout = io.StringIO()
        stderr = io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(stderr):

            self.assertEqual(launcher.main(), 0)

        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "")

    @patch("cookie_launcher_entry.launch_official_engine")
    def test_engine_exit_code(self, launch):

        launch.return_value = 7

        self.assertEqual(launcher.main(), 7)

    @patch("cookie_launcher_entry.launch_official_engine")
    def test_authentication_failure(self, launch):

        launch.side_effect = InstallationError(
            "Authentication failed."
        )

        stdout = io.StringIO()
        stderr = io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(stderr):

            self.assertEqual(launcher.main(), 1)

        self.assertEqual(stdout.getvalue(), "")

        self.assertIn(
            "No authenticated engine",
            stderr.getvalue()
        )

    @patch("cookie_launcher_entry.launch_official_engine")
    def test_update_in_progress(self, launch):

        launch.side_effect = EngineBusyError(
            "Engine busy."
        )

        stdout = io.StringIO()
        stderr = io.StringIO()

        with redirect_stdout(stdout), redirect_stderr(stderr):

            self.assertEqual(launcher.main(), 2)

        self.assertEqual(stdout.getvalue(), "")

        self.assertIn(
            "Update in progress",
            stderr.getvalue()
        )


if __name__ == "__main__":
    unittest.main()
