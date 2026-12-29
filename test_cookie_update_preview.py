import unittest

from unittest.mock import patch

from contextlib import contextmanager

from cookie_update_preview import verify_download

from cookie_downloader import (
    DownloadError,
    DownloadCancelled
)


class DownloadPreviewTests(unittest.TestCase):

    @patch("cookie_update_preview.stage_official_update")
    def test_successful_verification(self, stage):

        state = {"closed": False}

        @contextmanager
        def fake_stage():

            try:
                yield "simulated-package"

            finally:
                state["closed"] = True

        stage.return_value = fake_stage()

        result = verify_download(
            "v0.13.0", "v0.14.0"
        )

        self.assertTrue(result["verified"])

        self.assertEqual(
            result["version"], "v0.14.0"
        )

        self.assertTrue(state["closed"])

        stage.assert_called_once_with(
            "v0.13.0",
            "v0.14.0",
            progress=None,
            cancelled=None
        )

    @patch("cookie_update_preview.stage_official_update")
    def test_failed_verification(self, stage):

        stage.side_effect = DownloadError(
            "Invalid release signature"
        )

        with self.assertRaises(DownloadError):

            verify_download(
                "v0.13.0", "v0.14.0"
            )

    @patch("cookie_update_preview.stage_official_update")
    def test_cancelled_download(self, stage):

        stage.side_effect = DownloadCancelled(
            "Cancelled"
        )

        with self.assertRaises(DownloadCancelled):

            verify_download(
                "v0.13.0", "v0.14.0"
            )


if __name__ == "__main__":
    unittest.main()
