"""Production entry points for authenticated Cookie installations."""

from cookie_trusted_keys import (
    TRUSTED_RELEASE_PUBLIC_KEY
)

from cookie_installation import (
    installation_root,
    initialize_installation,
    InstallationError
)

from cookie_manifest import (
    validate_version,
    ManifestError
)

from cookie_version import is_update_available

from cookie_updater import detect_platform

from cookie_installer import install_release

from cookie_activation import rollback_version

from cookie_authentication import (
    authenticate_official_engine
)

from cookie_engine_validation import (
    validate_candidate
)

from cookie_launcher import launch_managed_engine


def install_official_update(
    installed,
    version,
    progress=None,
    cancelled=None,
    *,
    cache=None
):

    try:

        validate_version(installed)
        validate_version(version)

    except ManifestError as exc:

        raise InstallationError(
            "Invalid requested release version."
        ) from exc

    if not is_update_available(installed, version):

        raise InstallationError(
            "Only newer releases can be installed."
        )

    target, _ = detect_platform()

    root = initialize_installation(
        installation_root()
    )

    return install_release(
        root,
        installed,
        version,
        target,
        TRUSTED_RELEASE_PUBLIC_KEY,
        validate_candidate,
        progress,
        cancelled,
        **({"cache": cache} if cache is not None else {})
    )


def rollback_official_update():

    root = installation_root()

    target, _ = detect_platform()

    def validate(engine, version):

        if authenticate_official_engine(
            engine, version, target
        ) is not True:

            return False

        if validate_candidate(
            engine, version
        ) is not True:

            return False

        return authenticate_official_engine(
            engine, version, target
        )

    return rollback_version(
        root,
        target,
        validate
    )


def launch_official_engine():

    root = installation_root()

    target, _ = detect_platform()

    return launch_managed_engine(
        root,
        target,
        authenticate_official_engine
    )
