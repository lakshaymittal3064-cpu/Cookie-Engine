import unittest
import tempfile

from pathlib import Path

from cookie_settings import (
    DEFAULT_SETTINGS,
    load_settings,
    save_settings
)


class SettingsTests(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "settings.json"

    def tearDown(self):
        self.folder.cleanup()

    def test_default_settings(self):
        self.assertEqual(
            load_settings(self.path),
            DEFAULT_SETTINGS
        )

    def test_engine_path(self):
        settings = DEFAULT_SETTINGS.copy()
        settings["engine_path"] = "Cookie.exe"

        save_settings(settings, self.path)

        self.assertEqual(
            load_settings(self.path)["engine_path"],
            "Cookie.exe"
        )

    def test_update_preferences(self):
        settings = DEFAULT_SETTINGS.copy()
        settings["auto_check_updates"] = False

        save_settings(settings, self.path)

        self.assertFalse(
            load_settings(self.path)["auto_check_updates"]
        )

    def test_reminder_persistence(self):
        settings = DEFAULT_SETTINGS.copy()
        settings["remind_until"] = 2000000000
        settings["remind_version"] = "v0.14.0"

        save_settings(settings, self.path)

        self.assertEqual(
            load_settings(self.path)["remind_until"],
            2000000000
        )

        self.assertEqual(
            load_settings(self.path)["remind_version"],
            "v0.14.0"
        )

    def test_corrupted_settings(self):
        self.path.write_text("invalid JSON")

        self.assertEqual(
            load_settings(self.path),
            DEFAULT_SETTINGS
        )

    def test_invalid_preferences(self):
        save_settings({
            "auto_check_updates": "invalid",
            "release_channel": "unknown",
            "remind_until": -100,
            "remind_version": "invalid"
        }, self.path)

        self.assertEqual(
            load_settings(self.path),
            DEFAULT_SETTINGS
        )

    def test_settings_overwrite(self):
        save_settings(DEFAULT_SETTINGS, self.path)

        updated = DEFAULT_SETTINGS.copy()
        updated["auto_check_updates"] = False

        save_settings(updated, self.path)

        self.assertEqual(
            load_settings(self.path),
            updated
        )


    def test_advanced_preferences(self):
        settings = DEFAULT_SETTINGS.copy()
        settings.update({
            "update_mode": "download",
            "release_channel": "beta",
            "show_update_popup": False,
            "keep_previous_version": False,
            "auto_update_models": True,
            "theme": "light",
            "reminder_hours": 72
        })

        save_settings(settings, self.path)
        self.assertEqual(load_settings(self.path), settings)

    def test_manual_updates(self):
        save_settings({
            "update_mode": "manual",
            "auto_check_updates": True
        }, self.path)

        self.assertFalse(
            load_settings(self.path)["auto_check_updates"]
        )

    def test_automatic_installation_preference(self):
        save_settings({
            "update_mode": "install"
        }, self.path)

        self.assertEqual(
            load_settings(self.path)["update_mode"],
            "install"
        )

    def test_invalid_advanced_preferences(self):
        save_settings({
            "update_mode": "unknown",
            "theme": "unknown",
            "release_channel": "unknown",
            "show_update_popup": "invalid",
            "keep_previous_version": 123,
            "auto_update_models": "yes"
        }, self.path)

        self.assertEqual(
            load_settings(self.path), DEFAULT_SETTINGS
        )

    def test_all_reminder_durations(self):
        for hours in (1, 12, 24, 72, 168):
            with self.subTest(hours=hours):
                save_settings({
                    "reminder_hours": hours
                }, self.path)

                self.assertEqual(
                    load_settings(self.path)["reminder_hours"],
                    hours
                )

    def test_legacy_settings(self):
        self.path.write_text(
            '{"auto_check_updates": false}',
            encoding="utf-8"
        )

        settings = load_settings(self.path)

        self.assertFalse(settings["auto_check_updates"])
        self.assertEqual(settings["update_mode"], "notify")
        self.assertEqual(settings["theme"], "dark")


if __name__ == "__main__":
    unittest.main()
