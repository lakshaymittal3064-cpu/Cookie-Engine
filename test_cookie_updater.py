import unittest
import json

from unittest.mock import patch, MagicMock
from urllib.error import HTTPError, URLError

from cookie_updater import (
    API_URL,
    DOWNLOAD_BASE,
    UpdateError,
    check_release,
    check_for_updates,
    fetch_latest_release
)


TARGET = ("Windows-x64", "zip")


def make_release(version="v0.14.0"):

    names = [
        f"Cookie-{version}-Windows-x64.zip",
        f"Cookie-{version}-Linux-x64.tar.gz",
        f"Cookie-{version}-macOS-Intel-x64.tar.gz",
        f"Cookie-{version}-macOS-AppleSilicon-arm64.tar.gz",
        "SHA256SUMS.txt"
    ]

    return {
        "tag_name": version,
        "draft": False,
        "prerelease": False,
        "body": "Example release notes",
        "assets": [
            {
                "name": name,
                "browser_download_url":
                    f"{DOWNLOAD_BASE}/{version}/{name}",
                "state": "uploaded",
                "size": 1024
            }
            for name in names
        ]
    }


class UpdaterTests(unittest.TestCase):

    def test_update_available(self):

        result = check_release(
            "v0.13.0", make_release(), TARGET
        )

        self.assertEqual(
            result["status"], "update_available"
        )

    def test_same_version(self):

        result = check_release(
            "v0.14.0", make_release(), TARGET
        )

        self.assertEqual(
            result["status"], "up_to_date"
        )

    def test_no_downgrade(self):

        result = check_release(
            "v0.15.0", make_release(), TARGET
        )

        self.assertIsNone(result["package"])

    def test_platform_selection(self):

        for target in (
            ("Windows-x64", "zip"),
            ("Linux-x64", "tar.gz"),
            ("macOS-Intel-x64", "tar.gz"),
            ("macOS-AppleSilicon-arm64", "tar.gz")
        ):

            with self.subTest(target=target):

                result = check_release(
                    "v0.13.0", make_release(), target
                )

                self.assertEqual(
                    result["package"]["name"],
                    f"Cookie-v0.14.0-{target[0]}.{target[1]}"
                )

    def test_draft_rejected(self):

        release = make_release()
        release["draft"] = True

        with self.assertRaises(UpdateError):
            check_release("v0.13.0", release, TARGET)

    def test_prerelease_rejected(self):

        release = make_release()
        release["prerelease"] = True

        with self.assertRaises(UpdateError):
            check_release("v0.13.0", release, TARGET)

    def test_invalid_release_version(self):

        with self.assertRaises(UpdateError):

            check_release(
                "v0.13.0",
                make_release("test-build-123"),
                TARGET
            )

    def test_missing_package(self):

        release = make_release()
        release["assets"] = release["assets"][1:]

        with self.assertRaises(UpdateError):
            check_release("v0.13.0", release, TARGET)

    def test_missing_checksum(self):

        release = make_release()
        release["assets"] = release["assets"][:-1]

        with self.assertRaises(UpdateError):
            check_release("v0.13.0", release, TARGET)

    def test_unexpected_download_url(self):

        release = make_release()
        release["assets"][0]["browser_download_url"] = (
            "https://example.com/untrusted.zip"
        )

        with self.assertRaises(UpdateError):
            check_release("v0.13.0", release, TARGET)

    def test_duplicate_asset(self):

        release = make_release()
        release["assets"].append(release["assets"][0])

        with self.assertRaises(UpdateError):
            check_release("v0.13.0", release, TARGET)

    @patch("cookie_updater.urlopen")
    def test_api_response(self, mocked):

        response = MagicMock()
        response.geturl.return_value = API_URL
        response.read.return_value = json.dumps(
            make_release()
        ).encode("utf-8")

        mocked.return_value.__enter__.return_value = response

        self.assertEqual(
            fetch_latest_release()["tag_name"],
            "v0.14.0"
        )

    @patch("cookie_updater.urlopen")
    def test_offline(self, mocked):

        mocked.side_effect = URLError("Offline")

        with self.assertRaises(UpdateError):
            fetch_latest_release()

    @patch("cookie_updater.urlopen")
    def test_private_repository(self, mocked):

        mocked.side_effect = HTTPError(
            API_URL, 404, "Not Found", None, None
        )

        with self.assertRaises(UpdateError):
            fetch_latest_release()

    @patch("cookie_updater.urlopen")
    def test_rate_limit(self, mocked):

        mocked.side_effect = HTTPError(
            API_URL, 429, "Rate Limited", None, None
        )

        with self.assertRaises(UpdateError):
            fetch_latest_release()

    def test_unsupported_channel(self):

        with self.assertRaises(UpdateError):
            check_for_updates("v0.13.0", "beta")


if __name__ == "__main__":
    unittest.main()
