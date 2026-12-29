import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from cookie_settings import (
    _replace_settings_file,
    save_settings,
    load_settings
)


def windows_error(code):

    error = PermissionError("Simulated Windows file lock")

    error.winerror = code

    return error


class SettingsRetryTests(unittest.TestCase):

    @patch("time.sleep")
    @patch("cookie_settings.os.replace")
    def test_temporary_lock_recovery(self, replace, sleep):

        for code in (5, 32, 33):

            with self.subTest(code=code):

                replace.reset_mock()
                sleep.reset_mock()

                replace.side_effect = [
                    windows_error(code),
                    None
                ]

                _replace_settings_file(
                    "temporary", "settings.json"
                )

                self.assertEqual(replace.call_count, 2)

                sleep.assert_called_once_with(0.05)

    @patch("time.sleep")
    @patch("cookie_settings.os.replace")
    def test_retry_limit(self, replace, sleep):

        replace.side_effect = windows_error(5)

        with self.assertRaises(PermissionError):

            _replace_settings_file(
                "temporary", "settings.json"
            )

        self.assertEqual(replace.call_count, 6)

        self.assertEqual(sleep.call_count, 5)

    @patch("time.sleep")
    @patch("cookie_settings.os.replace")
    def test_unrelated_error(self, replace, sleep):

        replace.side_effect = PermissionError(
            "Unrelated permission error"
        )

        with self.assertRaises(PermissionError):

            _replace_settings_file(
                "temporary", "settings.json"
            )

        self.assertEqual(replace.call_count, 1)

        sleep.assert_not_called()

    def test_existing_settings_preserved(self):

        with tempfile.TemporaryDirectory() as directory:

            root = Path(directory)

            path = root / "settings.json"

            save_settings({
                "reminder_hours": 24
            }, path)

            original = path.read_bytes()

            with patch(
                "cookie_settings.os.replace",
                side_effect=windows_error(5)
            ), patch("time.sleep"):

                with self.assertRaises(PermissionError):

                    save_settings({
                        "reminder_hours": 168
                    }, path)

            self.assertEqual(path.read_bytes(), original)

            self.assertEqual(
                load_settings(path)["reminder_hours"],
                24
            )

            self.assertEqual(
                set(root.iterdir()),
                {path}
            )


if __name__ == "__main__":
    unittest.main()
