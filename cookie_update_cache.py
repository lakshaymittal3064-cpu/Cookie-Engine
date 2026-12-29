"""Session cache for authenticated release packages."""

import threading

from contextlib import contextmanager, ExitStack

from cookie_downloader import (
    stage_release,
    check_cancelled,
    DownloadError
)

from cookie_manifest import (
    verify_manifest,
    verify_package,
    ManifestError
)

from cookie_signatures import SignatureError

from cookie_updater import detect_platform


def automatic_download_allowed(settings):

    return (
        settings.get("auto_check_updates") is True
        and settings.get("release_channel") == "stable"
        and settings.get("update_mode") in (
            "download", "install"
        )
    )


def automatic_install_allowed(
    settings,
    *,
    verified,
    current,
    launcher_ready,
    can_prompt
):

    return (
        automatic_download_allowed(settings)
        and settings.get("update_mode") == "install"
        and settings.get("show_update_popup") is True
        and verified is True
        and current is True
        and launcher_ready is True
        and can_prompt is True
    )


class VerifiedUpdateCache:

    def __init__(self):

        self._lock = threading.RLock()
        self._stack = ExitStack()
        self._identity = None
        self._download = None

    def close(self):

        with self._lock:

            self._identity = None
            self._download = None
            self._stack.close()

    @contextmanager
    def stage(
        self,
        installed,
        version,
        target,
        public_key,
        progress=None,
        cancelled=None,
        *,
        include_metadata=False
    ):

        identity = (
            installed, version, target, public_key
        )

        with self._lock:

            check_cancelled(cancelled)

            if self._identity != identity:

                self.close()

                self._download = self._stack.enter_context(
                    stage_release(
                        installed,
                        version,
                        target,
                        public_key,
                        progress,
                        cancelled,
                        include_metadata=True
                    )
                )

                self._identity = identity

            path, manifest, signature = self._download

            try:

                trusted = verify_manifest(
                    manifest,
                    signature,
                    public_key,
                    version,
                    target
                )

                verify_package(path, trusted)

            except (
                ManifestError,
                SignatureError,
                OSError
            ) as exc:

                self.close()

                raise DownloadError(
                    "Cached package authentication failed."
                ) from exc

            check_cancelled(cancelled)

            if progress is not None:

                progress(
                    trusted["size"],
                    trusted["size"]
                )

            if include_metadata:
                yield path, manifest, signature
            else:
                yield path

    def prefetch_official(
        self, installed, version,
        progress=None, cancelled=None
    ):

        from cookie_trusted_keys import (
            TRUSTED_RELEASE_PUBLIC_KEY
        )

        target, _ = detect_platform()

        with self.stage(
            installed,
            version,
            target,
            TRUSTED_RELEASE_PUBLIC_KEY,
            progress,
            cancelled
        ):

            return {
                "version": version,
                "verified": True
            }
