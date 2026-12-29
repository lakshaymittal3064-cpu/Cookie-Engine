"""Thread-safe background update operation."""

import threading

from dataclasses import dataclass

from cookie_downloader import DownloadCancelled


@dataclass(frozen=True)
class UpdateSnapshot:

    status: str
    downloaded: int
    total: int
    cancellation_requested: bool
    error: str


class UpdateJob:

    def __init__(self, work):

        self.work = work

        self._lock = threading.Lock()
        self._cancel = threading.Event()

        self._status = "idle"
        self._downloaded = 0
        self._total = 0
        self._error = ""
        self._result = None
        self._thread = None

    def snapshot(self):

        with self._lock:

            return UpdateSnapshot(
                self._status,
                self._downloaded,
                self._total,
                self._cancel.is_set(),
                self._error
            )

    def report_progress(self, downloaded, total):

        if (
            type(downloaded) is not int
            or type(total) is not int
            or not 0 <= downloaded <= total
            or total <= 0
        ):

            raise ValueError("Invalid download progress.")

        with self._lock:

            self._downloaded = downloaded
            self._total = total

    def start(self):

        with self._lock:

            if self._status != "idle":

                raise RuntimeError(
                    "Update operation already started."
                )

            self._status = "running"

            self._thread = threading.Thread(
                target=self._run,
                daemon=False,
                name="CookieUpdateWorker"
            )

            try:

                self._thread.start()

            except Exception as exc:

                self._status = "failed"
                self._error = str(exc)

                raise

        return self

    def _run(self):

        try:

            result = self.work(
                progress=self.report_progress,
                cancelled=self._cancel.is_set
            )

        except DownloadCancelled:

            with self._lock:
                self._status = "cancelled"

        except Exception as exc:

            with self._lock:

                self._status = "failed"
                self._error = (
                    str(exc) or type(exc).__name__
                )

        else:

            with self._lock:

                self._result = result
                self._status = "success"

    def cancel(self):

        with self._lock:

            if self._status != "running":
                return False

            self._cancel.set()

            return True

    def wait(self, timeout=None):

        if self._thread is None:
            raise RuntimeError("Update has not started.")

        self._thread.join(timeout)

        return not self._thread.is_alive()

    def result(self):

        with self._lock:

            if self._status != "success":

                raise RuntimeError(
                    "Update has not completed successfully."
                )

            return self._result
