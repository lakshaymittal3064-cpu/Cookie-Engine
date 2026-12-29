import io
import zipfile
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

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

from cookie_activity import (
    engine_session,
    EngineBusyError
)

from cookie_activation import (
    activate_version,
    read_state,
    ActivationError
)

from cookie_downloader import DownloadError

from cookie_installer import (
    install_release,
    InstallerError
)


OLD = "v0.13.0"
NEW = "v0.14.0"
TARGET = "Windows-x64"


def validate_engine(path, version):

    return path.read_bytes() == version.encode("ascii")


class InstallerTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp.cleanup)

        self.directory = Path(self.temp.name).resolve()

        self.root = self.directory / "installation"

        initialize_installation(self.root)

        self.key = Ed25519PrivateKey.generate()

        self.public_key = (
            self.key.public_key().public_bytes(
                Encoding.Raw,
                PublicFormat.Raw
            )
        )

        self.filename = package_name(NEW, TARGET)

        for target in PLATFORMS:

            path = self.directory / package_name(
                NEW, target
            )

            if target == TARGET:

                with zipfile.ZipFile(path, "w") as archive:

                    archive.writestr(
                        "Cookie.exe",
                        NEW.encode("ascii")
                    )

                    archive.writestr(
                        "LICENSE", b"Test license"
                    )

                    archive.writestr(
                        "README.md", b"Test documentation"
                    )

            else:

                path.write_bytes(
                    b"Simulated platform package"
                )

        manifest = build_manifest(
            self.directory, NEW
        )

        signature = sign_manifest(
            manifest,
            self.key,
            self.public_key,
            NEW
        )

        self.assets = {
            "release-manifest.json": manifest,
            "release-manifest.sig": signature,
            self.filename: (
                self.directory / self.filename
            ).read_bytes()
        }

        patcher = patch(
            "cookie_downloader.open_asset",
            side_effect=self.fake_download
        )

        patcher.start()

        self.addCleanup(patcher.stop)

    def fake_download(self, version, filename):

        return io.BytesIO(
            self.assets[filename]
        )

    def prepare_old(self):

        directory = version_directory(
            self.root, OLD
        )

        directory.mkdir()

        (directory / "Cookie.exe").write_bytes(
            OLD.encode("ascii")
        )

        (directory / "LICENSE").write_bytes(
            b"Test license"
        )

        (directory / "README.md").write_bytes(
            b"Test documentation"
        )

        return activate_version(
            self.root,
            OLD,
            TARGET,
            validate_engine
        )

    def install(self, validator=validate_engine):

        return install_release(
            self.root,
            OLD,
            NEW,
            TARGET,
            self.public_key,
            validator
        )

    def test_initial_installation(self):

        state = self.install()

        self.assertEqual(state["active"], NEW)

        self.assertIsNone(state["previous"])

    def test_successful_update(self):

        self.prepare_old()

        state = self.install()

        self.assertEqual(state["active"], NEW)

        self.assertEqual(state["previous"], OLD)

        self.assertEqual(
            (
                version_directory(self.root, OLD)
                / "Cookie.exe"
            ).read_bytes(),
            OLD.encode("ascii")
        )

    def test_validation_failure(self):

        original = self.prepare_old()

        with self.assertRaises(ActivationError):

            self.install(
                lambda path, version: False
            )

        self.assertEqual(
            read_state(self.root, TARGET),
            original
        )

    def test_retry_failed_candidate(self):

        self.prepare_old()

        with self.assertRaises(ActivationError):

            self.install(
                lambda path, version: False
            )

        state = self.install()

        self.assertEqual(state["active"], NEW)

    def test_running_engine_blocks_update(self):

        original = self.prepare_old()

        with engine_session(self.root):

            with self.assertRaises(EngineBusyError):
                self.install()

        self.assertEqual(
            read_state(self.root, TARGET),
            original
        )

    def test_corrupted_package_rejected(self):

        original = self.prepare_old()

        self.assets[self.filename] += b"Unexpected"

        with self.assertRaises(DownloadError):

            self.install()

        self.assertEqual(
            read_state(self.root, TARGET),
            original
        )

        self.assertFalse(
            version_directory(self.root, NEW).exists()
        )

    def test_modified_staged_candidate_rejected(self):

        original = self.prepare_old()

        with self.assertRaises(ActivationError):

            self.install(
                lambda path, version: False
            )

        directory = version_directory(
            self.root, NEW
        )

        (directory / "Cookie.exe").write_bytes(
            b"Modified executable"
        )

        with self.assertRaises(InstallerError):

            self.install()

        self.assertEqual(
            read_state(self.root, TARGET),
            original
        )

    def test_stale_installed_version_rejected(self):

        self.prepare_old()

        self.install()

        with self.assertRaises(InstallerError):

            self.install()



    def test_persistent_record_created(self):

        from cookie_authentication import authenticate_installed

        self.install()

        with engine_session(self.root):

            self.assertTrue(
                authenticate_installed(
                    self.root,
                    NEW,
                    TARGET,
                    self.public_key
                )
            )

    def test_record_failure_prevents_activation(self):

        from unittest.mock import Mock
        from cookie_authentication import AuthenticationError

        original = self.prepare_old()

        validator = Mock(return_value=True)

        with patch(
            "cookie_installer.persist_record",
            side_effect=AuthenticationError(
                "Simulated authentication record failure"
            )
        ):

            with self.assertRaises(AuthenticationError):

                self.install(validator)

        validator.assert_not_called()

        self.assertEqual(
            read_state(self.root, TARGET),
            original
        )

    def test_authenticated_launcher(self):

        from unittest.mock import Mock

        from cookie_launcher import launch_managed_engine

        from cookie_authentication import (
            authenticate_installed,
            AuthenticationError
        )

        self.install()

        runner = Mock(return_value=0)

        def authenticate(engine, version, target):

            return authenticate_installed(
                self.root,
                version,
                target,
                self.public_key
            )

        self.assertEqual(
            launch_managed_engine(
                self.root,
                TARGET,
                authenticate,
                runner=runner
            ),
            0
        )

        directory = version_directory(
            self.root, NEW
        )

        (directory / "Cookie.exe").write_bytes(
            b"Modified executable"
        )

        with self.assertRaises(AuthenticationError):

            launch_managed_engine(
                self.root,
                TARGET,
                authenticate,
                runner=runner
            )

        self.assertEqual(runner.call_count, 1)

    def test_tampered_record_blocks_retry(self):

        from cookie_authentication import (
            record_directory,
            AuthenticationError
        )

        original = self.prepare_old()

        with self.assertRaises(ActivationError):

            self.install(
                lambda path, version: False
            )

        record = record_directory(
            self.root, NEW
        )

        (record / "release-manifest.sig").write_bytes(
            b"x" * 64
        )

        with self.assertRaises(AuthenticationError):

            self.install()

        self.assertEqual(
            read_state(self.root, TARGET),
            original
        )



    def test_cached_download_reused(self):

        from cookie_update_cache import VerifiedUpdateCache

        self.prepare_old()

        cache = VerifiedUpdateCache()
        self.addCleanup(cache.close)

        with patch(
            "cookie_downloader.open_asset",
            side_effect=self.fake_download
        ) as download:

            with cache.stage(
                OLD, NEW, TARGET, self.public_key
            ) as package:

                self.assertTrue(package.exists())

            self.assertTrue(package.exists())

            self.assertEqual(download.call_count, 3)

            state = install_release(
                self.root,
                OLD,
                NEW,
                TARGET,
                self.public_key,
                validate_engine,
                cache=cache
            )

            self.assertEqual(state["active"], NEW)

            self.assertEqual(download.call_count, 3)

        cache.close()

        self.assertFalse(package.exists())

    def test_tampered_cache_rejected(self):

        from cookie_update_cache import VerifiedUpdateCache

        cache = VerifiedUpdateCache()
        self.addCleanup(cache.close)

        with cache.stage(
            OLD, NEW, TARGET, self.public_key
        ) as package:
            pass

        package.write_bytes(b"Modified cached package")

        with self.assertRaises(DownloadError):

            with cache.stage(
                OLD, NEW, TARGET, self.public_key
            ):

                self.fail("Tampered cache accepted.")

        self.assertFalse(package.exists())

    def test_cache_identity_change(self):

        from cookie_update_cache import VerifiedUpdateCache

        cache = VerifiedUpdateCache()
        self.addCleanup(cache.close)

        with patch(
            "cookie_downloader.open_asset",
            side_effect=self.fake_download
        ) as download:

            with cache.stage(
                OLD, NEW, TARGET, self.public_key
            ) as first:
                pass

            with cache.stage(
                "v0.12.0", NEW, TARGET, self.public_key
            ) as second:

                self.assertFalse(first.exists())

                self.assertTrue(second.exists())

            self.assertEqual(download.call_count, 6)

    def test_cached_download_cancellation(self):

        from cookie_update_cache import VerifiedUpdateCache

        from cookie_downloader import DownloadCancelled

        cache = VerifiedUpdateCache()
        self.addCleanup(cache.close)

        with patch(
            "cookie_downloader.open_asset",
            side_effect=self.fake_download
        ) as download:

            with cache.stage(
                OLD, NEW, TARGET, self.public_key
            ):
                pass

            with self.assertRaises(DownloadCancelled):

                with cache.stage(
                    OLD,
                    NEW,
                    TARGET,
                    self.public_key,
                    cancelled=lambda: True
                ):

                    self.fail("Cancellation ignored.")

            self.assertEqual(download.call_count, 3)

    def test_automatic_install_policy(self):

        from cookie_update_cache import automatic_install_allowed

        from cookie_settings import DEFAULT_SETTINGS

        settings = dict(
            DEFAULT_SETTINGS,
            auto_check_updates=True,
            update_mode="install",
            release_channel="stable",
            show_update_popup=True
        )

        conditions = {
            "verified": True,
            "current": True,
            "launcher_ready": True,
            "can_prompt": True
        }

        self.assertTrue(
            automatic_install_allowed(
                settings, **conditions
            )
        )

        for condition in conditions:

            with self.subTest(condition=condition):

                blocked = dict(conditions)
                blocked[condition] = False

                self.assertFalse(
                    automatic_install_allowed(
                        settings, **blocked
                    )
                )

        for change in (
            {"update_mode": "manual"},
            {"update_mode": "notify"},
            {"update_mode": "download"},
            {"auto_check_updates": False},
            {"show_update_popup": False},
            {"release_channel": "beta"}
        ):

            with self.subTest(change=change):

                self.assertFalse(
                    automatic_install_allowed(
                        dict(settings, **change),
                        **conditions
                    )
                )


if __name__ == "__main__":
    unittest.main()
