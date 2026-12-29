import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from cookie_installation import (
    initialize_installation,
    version_directory,
    InstallationError
)

from cookie_activity import EngineBusyError

from cookie_activation import (
    ActivationError,
    STATE_NAME,
    read_state,
    activate_version,
    rollback_version
)


TARGET = "Windows-x64"

OLD = "v0.13.0"
NEW = "v0.14.0"


def valid_engine(path, version):

    return path.read_bytes() == version.encode("ascii")


class ActivationTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = (
            Path(self.temp.name).resolve()
            / "installation"
        )

        initialize_installation(self.root)

        self.prepare(OLD)
        self.prepare(NEW)

    def prepare(self, version):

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

        return directory

    def activate(self, version, validator=valid_engine):

        return activate_version(
            self.root,
            version,
            TARGET,
            validator
        )

    def rollback(self, validator=valid_engine):

        return rollback_version(
            self.root,
            TARGET,
            validator
        )

    def test_initial_activation(self):

        state = self.activate(OLD)

        self.assertEqual(state["active"], OLD)
        self.assertIsNone(state["previous"])

    def test_successful_update(self):

        self.activate(OLD)

        state = self.activate(NEW)

        self.assertEqual(state["active"], NEW)
        self.assertEqual(state["previous"], OLD)

        self.assertTrue(
            version_directory(
                self.root, OLD
            ).exists()
        )

    def test_validation_failure_preserves_active(self):

        original = self.activate(OLD)

        with self.assertRaises(ActivationError):

            self.activate(
                NEW,
                lambda path, version: False
            )

        self.assertEqual(
            read_state(self.root, TARGET),
            original
        )

    def test_atomic_replacement_failure(self):

        original = self.activate(OLD)

        with patch(
            "cookie_activation.os.replace",
            side_effect=PermissionError(
                "Simulated replacement failure"
            )
        ):

            with self.assertRaises(ActivationError):
                self.activate(NEW)

        self.assertEqual(
            read_state(self.root, TARGET),
            original
        )

        self.assertEqual(
            list(self.root.glob(".activation-*")),
            []
        )

    def test_downgrade_rejected(self):

        self.activate(NEW)

        with self.assertRaises(ActivationError):
            self.activate(OLD)

    def test_successful_rollback(self):

        self.activate(OLD)
        self.activate(NEW)

        state = self.rollback()

        self.assertEqual(state["active"], OLD)
        self.assertEqual(state["previous"], NEW)
        self.assertEqual(state["highest"], NEW)

    def test_replay_rejected_after_rollback(self):

        self.activate(OLD)
        self.activate(NEW)
        self.rollback()

        with self.assertRaises(ActivationError):
            self.activate(NEW)

    def test_no_previous_version(self):

        self.activate(OLD)

        with self.assertRaises(ActivationError):
            self.rollback()

    def test_rollback_validation_failure(self):

        self.activate(OLD)

        original = self.activate(NEW)

        with self.assertRaises(ActivationError):

            self.rollback(
                lambda path, version: False
            )

        self.assertEqual(
            read_state(self.root, TARGET),
            original
        )

    def test_busy_engine_blocks_activation(self):

        original = self.activate(OLD)

        with patch(
            "cookie_activation.update_activation",
            side_effect=EngineBusyError("Engine busy")
        ):

            with self.assertRaises(EngineBusyError):
                self.activate(NEW)

        self.assertEqual(
            read_state(self.root, TARGET),
            original
        )

    def test_corrupted_activation_state(self):

        self.activate(OLD)

        (self.root / STATE_NAME).write_bytes(
            b"Invalid JSON"
        )

        with self.assertRaises(ActivationError):
            self.activate(NEW)

    def test_missing_candidate(self):

        self.activate(OLD)

        with self.assertRaises(InstallationError):
            self.activate("v0.15.0")


if __name__ == "__main__":
    unittest.main()
