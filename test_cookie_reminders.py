import unittest
import tempfile

from pathlib import Path

from cookie_settings import (
    DEFAULT_SETTINGS,
    save_settings,
    load_settings
)

from cookie_reminders import (
    reminder_active,
    postpone_update
)


class ReminderTests(unittest.TestCase):

    def test_default_reminder(self):

        self.assertFalse(
            reminder_active(
                DEFAULT_SETTINGS, "v0.14.0", now=1000
            )
        )

    def test_reminder_durations(self):

        for hours in (1, 12, 24, 72, 168):

            with self.subTest(hours=hours):

                settings = dict(
                    DEFAULT_SETTINGS,
                    reminder_hours=hours
                )

                result = postpone_update(
                    settings, "v0.14.0", now=1000
                )

                self.assertEqual(
                    result["remind_until"],
                    1000 + hours * 3600
                )

    def test_active_reminder(self):

        settings = postpone_update(
            DEFAULT_SETTINGS, "v0.14.0", now=1000
        )

        self.assertTrue(
            reminder_active(
                settings, "v0.14.0", now=2000
            )
        )

    def test_expired_reminder(self):

        settings = postpone_update(
            DEFAULT_SETTINGS, "v0.14.0", now=1000
        )

        self.assertFalse(
            reminder_active(
                settings, "v0.14.0", now=87400
            )
        )

    def test_new_version_ignores_old_reminder(self):

        settings = postpone_update(
            DEFAULT_SETTINGS, "v0.14.0", now=1000
        )

        self.assertFalse(
            reminder_active(
                settings, "v0.15.0", now=2000
            )
        )

    def test_reminder_survives_restart(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "settings.json"

            settings = postpone_update(
                DEFAULT_SETTINGS, "v0.14.0", now=1000
            )

            save_settings(settings, path)

            restored = load_settings(path)

            self.assertTrue(
                reminder_active(
                    restored, "v0.14.0", now=2000
                )
            )


if __name__ == "__main__":
    unittest.main()
