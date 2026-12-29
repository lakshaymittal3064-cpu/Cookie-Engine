import unittest

from unittest.mock import patch, sentinel

import cookie_managed as managed


class ManagedInterfaceTests(unittest.TestCase):

    def setUp(self):

        root = patch(
            "cookie_managed.installation_root",
            return_value=sentinel.root
        )

        platform = patch(
            "cookie_managed.detect_platform",
            return_value=("Windows-x64", "zip")
        )

        root.start()
        platform.start()

        self.addCleanup(root.stop)
        self.addCleanup(platform.stop)

    @patch("cookie_managed.initialize_installation")
    @patch("cookie_managed.install_release")
    def test_official_installation_binding(
        self, install, initialize
    ):

        initialize.return_value = sentinel.root

        managed.install_official_update(
            "v0.13.0", "v0.14.0"
        )

        initialize.assert_called_once_with(
            sentinel.root
        )

        install.assert_called_once_with(
            sentinel.root,
            "v0.13.0",
            "v0.14.0",
            "Windows-x64",
            managed.TRUSTED_RELEASE_PUBLIC_KEY,
            managed.validate_candidate,
            None,
            None
        )

    @patch("cookie_managed.launch_managed_engine")
    def test_official_launcher_binding(self, launcher):

        managed.launch_official_engine()

        launcher.assert_called_once_with(
            sentinel.root,
            "Windows-x64",
            managed.authenticate_official_engine
        )

    @patch("cookie_managed.validate_candidate")
    @patch("cookie_managed.authenticate_official_engine")
    @patch("cookie_managed.rollback_version")
    def test_rollback_authentication_required(
        self, rollback, authenticate, validate
    ):

        authenticate.return_value = False

        def simulate_rollback(root, target, validator):

            self.assertFalse(
                validator(sentinel.engine, "v0.13.0")
            )

        rollback.side_effect = simulate_rollback

        managed.rollback_official_update()

        authenticate.assert_called_once_with(
            sentinel.engine,
            "v0.13.0",
            "Windows-x64"
        )

        validate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
