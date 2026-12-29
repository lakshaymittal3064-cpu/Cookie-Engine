import os
import sys
import tempfile
import unittest
import subprocess

from pathlib import Path

from cookie_installation import (
    initialize_installation,
    InstallationError
)

from cookie_activity import (
    engine_session,
    update_activation,
    LOCK_NAME
)


CHILD_CODE = """
import sys
import os

from cookie_activity import (
    installation_lock,
    EngineBusyError
)

try:

    with installation_lock(
        sys.argv[1],
        exclusive=sys.argv[2] == "exclusive"
    ):

        if sys.argv[3] == "abrupt":
            os._exit(0)

        print("LOCK ACQUIRED")

except EngineBusyError:

    print("LOCK BUSY")

    sys.exit(20)
"""


class ActivityTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp.cleanup)

        self.root = (
            Path(self.temp.name).resolve()
            / "installation"
        )

        initialize_installation(self.root)

    def child(self, mode, abrupt=False):

        return subprocess.run(
            [
                sys.executable,
                "-c",
                CHILD_CODE,
                str(self.root),
                mode,
                "abrupt" if abrupt else "normal"
            ],
            capture_output=True,
            text=True,
            timeout=10
        )

    def assert_acquired(self, result):

        self.assertEqual(
            result.returncode,
            0,
            result.stdout + result.stderr
        )

    def assert_busy(self, result):

        self.assertEqual(
            result.returncode,
            20,
            result.stdout + result.stderr
        )

    def test_multiple_engine_sessions(self):

        with engine_session(self.root):

            self.assert_acquired(
                self.child("shared")
            )

    def test_running_engine_blocks_update(self):

        with engine_session(self.root):

            self.assert_busy(
                self.child("exclusive")
            )

    def test_update_blocks_engine_start(self):

        with update_activation(self.root):

            self.assert_busy(
                self.child("shared")
            )

    def test_concurrent_updates_blocked(self):

        with update_activation(self.root):

            self.assert_busy(
                self.child("exclusive")
            )

    def test_lock_released_after_exception(self):

        with self.assertRaises(RuntimeError):

            with engine_session(self.root):

                raise RuntimeError(
                    "Simulated engine failure"
                )

        self.assert_acquired(
            self.child("exclusive")
        )

    def test_lock_released_after_process_exit(self):

        self.assert_acquired(
            self.child(
                "exclusive",
                abrupt=True
            )
        )

        self.assert_acquired(
            self.child("exclusive")
        )

    def test_invalid_lock_file(self):

        (self.root / LOCK_NAME).mkdir()

        with self.assertRaises(InstallationError):

            with engine_session(self.root):

                self.fail("Invalid lock accepted.")


if __name__ == "__main__":
    unittest.main()
