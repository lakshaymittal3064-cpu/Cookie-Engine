import threading
import unittest

from cookie_update_job import UpdateJob

from cookie_downloader import DownloadCancelled


class UpdateJobTests(unittest.TestCase):

    def test_successful_operation(self):

        def work(progress, cancelled):

            progress(100, 100)

            return {"active": "v0.14.0"}

        job = UpdateJob(work).start()

        self.assertTrue(job.wait(5))

        self.assertEqual(
            job.snapshot().status, "success"
        )

        self.assertEqual(
            job.result()["active"], "v0.14.0"
        )

    def test_progress_reporting(self):

        def work(progress, cancelled):

            progress(25, 100)

        job = UpdateJob(work).start()

        self.assertTrue(job.wait(5))

        snapshot = job.snapshot()

        self.assertEqual(snapshot.downloaded, 25)
        self.assertEqual(snapshot.total, 100)

    def test_cancellation(self):

        ready = threading.Event()
        release = threading.Event()

        def work(progress, cancelled):

            ready.set()

            if not release.wait(5):
                raise RuntimeError("Test synchronization failed.")

            if cancelled():
                raise DownloadCancelled("Cancelled")

        job = UpdateJob(work).start()

        try:

            self.assertTrue(ready.wait(5))

            self.assertTrue(job.cancel())

        finally:

            release.set()

            job.wait(5)

        self.assertEqual(
            job.snapshot().status, "cancelled"
        )

    def test_operation_failure(self):

        def work(progress, cancelled):

            raise RuntimeError("Simulated failure")

        job = UpdateJob(work).start()

        self.assertTrue(job.wait(5))

        self.assertEqual(
            job.snapshot().status, "failed"
        )

        self.assertEqual(
            job.snapshot().error,
            "Simulated failure"
        )

    def test_duplicate_start(self):

        job = UpdateJob(
            lambda **kwargs: True
        ).start()

        self.assertTrue(job.wait(5))

        with self.assertRaises(RuntimeError):

            job.start()

    def test_late_cancellation(self):

        ready = threading.Event()
        release = threading.Event()

        def work(progress, cancelled):

            ready.set()

            if not release.wait(5):
                raise RuntimeError("Test synchronization failed.")

            return True

        job = UpdateJob(work).start()

        try:

            self.assertTrue(ready.wait(5))

            self.assertTrue(job.cancel())

        finally:

            release.set()

            job.wait(5)

        self.assertEqual(
            job.snapshot().status, "success"
        )

    def test_invalid_progress(self):

        def work(progress, cancelled):

            progress(101, 100)

        job = UpdateJob(work).start()

        self.assertTrue(job.wait(5))

        self.assertEqual(
            job.snapshot().status, "failed"
        )


if __name__ == "__main__":
    unittest.main()
