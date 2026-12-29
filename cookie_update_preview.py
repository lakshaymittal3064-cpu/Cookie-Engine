"""Manual authenticated download verification."""

from cookie_downloader import stage_official_update


def verify_download(
    installed,
    version,
    progress=None,
    cancelled=None,
    *,
    cache=None
):

    if cache is not None:

        return cache.prefetch_official(
            installed,
            version,
            progress,
            cancelled
        )

    with stage_official_update(
        installed,
        version,
        progress=progress,
        cancelled=cancelled
    ) as package:

        return {
            "version": version,
            "verified": True
        }
