import sys
import tempfile
import unittest
import subprocess

from pathlib import Path
from unittest.mock import Mock

from cookie_installation import (
    initialize_installation,
    version_directory
)

from cookie_activity import (
    update_activation,
    EngineBusyError
)

from cookie_activation import (
    activate_version,
    rollback_version
)

from cookie_launcher import (
    LauncherError,
    launch_managed_engine
)


OLD = "v0.13.0"
NEW = "v0.14.0"
TARGET = "Windows-x64"


def validate(path, version):

    return path.read_bytes() == version.encode("ascii")


def authenticate(path, version, target):

    return target == TARGET and validate(path, version)


class LauncherTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp.cleanup)

        self.root = (
            Path(self.temp.name).resolve()
            / "installation"
        )

        initialize_installation(self.root)

        for version in (OLD, NEW):

            directory = version_directory(
                self.root, version
            )

            directory.mkdir()

            (directory / "Cookie.exe").write_bytes(
                version.encode("ascii")
            )

            (directory / "LICENSE").write_bytes(
                b"Test license"
            )

            (directory / "README.md").write_bytes(
                b"Test documentation"
            )

        self.runner = Mock(return_value=0)

    def activate(self, version):

        return activate_version(
            self.root,
            version,
            TARGET,
            validate
        )

    def launch(self, auth=authenticate):

        return launch_managed_engine(
            self.root,
            TARGET,
            auth,
            runner=self.runner
        )

    def test_active_engine_selection(self):

        self.activate(OLD)

        self.assertEqual(self.launch(), 0)

        self.runner.assert_called_once_with(
            version_directory(self.root, OLD)
            / "Cookie.exe"
        )

    def test_updated_engine_selection(self):

        self.activate(OLD)
        self.activate(NEW)

        self.launch()

        self.runner.assert_called_once_with(
            version_directory(self.root, NEW)
            / "Cookie.exe"
        )

    def test_rollback_engine_selection(self):

        self.activate(OLD)
        self.activate(NEW)

        rollback_version(
            self.root,
            TARGET,
            validate
        )

        self.launch()

        self.runner.assert_called_once_with(
            version_directory(self.root, OLD)
            / "Cookie.exe"
        )

    def test_missing_active_version(self):

        with self.assertRaises(LauncherError):
            self.launch()

        self.runner.assert_not_called()

    def test_authentication_failure(self):

        self.activate(OLD)

        with self.assertRaises(LauncherError):

            self.launch(
                lambda path, version, target: False
            )

        self.runner.assert_not_called()

    def test_update_in_progress(self):

        self.activate(OLD)

        with update_activation(self.root):

            with self.assertRaises(EngineBusyError):
                self.launch()

        self.runner.assert_not_called()

    def test_engine_exit_code(self):

        self.activate(OLD)

        self.runner.return_value = 7

        self.assertEqual(self.launch(), 7)

    def test_lock_held_during_engine_session(self):

        self.activate(OLD)

        child_code = """
import sys

from cookie_activity import (
    update_activation,
    EngineBusyError
)

try:

    with update_activation(sys.argv[1]):
        sys.exit(0)

except EngineBusyError:

    sys.exit(20)
"""

        def simulated_engine(path):

            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    child_code,
                    str(self.root)
                ],
                capture_output=True,
                text=True,
                timeout=10
            )

            self.assertEqual(
                result.returncode,
                20,
                result.stdout + result.stderr
            )

            return 0

        self.runner.side_effect = simulated_engine

        self.assertEqual(self.launch(), 0)

        with update_activation(self.root):
            pass

    def test_lock_released_after_failure(self):

        self.activate(OLD)

        self.runner.side_effect = RuntimeError(
            "Simulated engine failure"
        )

        with self.assertRaises(RuntimeError):
            self.launch()

        with update_activation(self.root):
            pass


if __name__ == "__main__":
    unittest.main()
