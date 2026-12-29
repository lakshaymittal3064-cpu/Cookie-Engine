"""Authenticated managed installation pipeline."""

import os
import stat
import shutil
import hashlib
import tempfile

from pathlib import Path

from cookie_downloader import (
    stage_release,
    check_cancelled
)

from cookie_extractor import (
    stage_extracted_package,
    expected_files
)

from cookie_installation import (
    InstallationError,
    validate_installation,
    version_directory,
    require_directory,
    inspect_path
)

from cookie_activity import update_activation

from cookie_authentication import (
    persist_record,
    authenticate_installed
)

from cookie_activation import (
    activate_version,
    read_state
)


class InstallerError(InstallationError):
    pass


def fingerprint(path, expected_size=None):

    info = inspect_path(path)

    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_size <= 0
    ):
        raise InstallerError("Unsafe release file.")

    if (
        expected_size is not None
        and info.st_size != expected_size
    ):
        raise InstallerError("Release file size mismatch.")

    with path.open("rb") as file:

        digest = hashlib.file_digest(
            file, "sha256"
        ).hexdigest()

    return info.st_size, digest


def verify_tree(directory, fingerprints):

    require_directory(directory)

    names = {
        path.name for path in directory.iterdir()
    }

    if names != set(fingerprints):
        raise InstallerError("Unexpected installed files.")

    for name, expected in fingerprints.items():

        actual = fingerprint(
            directory / name,
            expected_size=expected[0]
        )

        if actual != expected:
            raise InstallerError(
                "Installed file integrity mismatch."
            )


def check_current_version(root, target, installed):

    state = read_state(root, target)

    if state is not None and state["active"] != installed:

        raise InstallerError(
            "Active version changed. Check for updates again."
        )


def stage_candidate(
    root, extracted, version, target,
    installed, cancelled=None
):

    engine_name, allowed = expected_files(target)

    fingerprints = {
        name: fingerprint(extracted / name)
        for name in allowed
    }

    with update_activation(root):

        check_cancelled(cancelled)

        check_current_version(root, target, installed)

        destination = version_directory(root, version)

        if os.path.lexists(destination):

            verify_tree(destination, fingerprints)

            return fingerprints

        with tempfile.TemporaryDirectory(
            prefix=".staging-",
            dir=root / "versions"
        ) as temporary:

            candidate = Path(temporary) / "candidate"

            candidate.mkdir(mode=0o700)

            for name in sorted(allowed):

                check_cancelled(cancelled)

                source = extracted / name

                output = candidate / name

                with source.open("rb") as src:

                    with output.open("xb") as dst:

                        shutil.copyfileobj(src, dst)

                        dst.flush()

                        os.fsync(dst.fileno())

                if os.name == "posix":

                    output.chmod(
                        0o700 if name == engine_name
                        else 0o600
                    )

            verify_tree(candidate, fingerprints)

            check_cancelled(cancelled)

            if os.path.lexists(destination):
                raise InstallerError(
                    "Destination appeared unexpectedly."
                )

            os.rename(candidate, destination)

    return fingerprints


def install_release(
    root,
    installed,
    version,
    target,
    public_key,
    validate,
    progress=None,
    cancelled=None,
    *,
    cache=None
):

    """Stage and activate an authenticated engine release."""

    root = validate_installation(root)

    check_current_version(root, target, installed)

    stage = (
        stage_release if cache is None
        else cache.stage
    )

    with stage(
        installed,
        version,
        target,
        public_key,
        progress,
        cancelled,
        include_metadata=True
    ) as downloaded:

        package, manifest, signature = downloaded

        with stage_extracted_package(
            package, target
        ) as extracted:

            fingerprints = stage_candidate(
                root,
                extracted,
                version,
                target,
                installed,
                cancelled
            )

            check_cancelled(cancelled)

            persist_record(
                root,
                version,
                target,
                package,
                manifest,
                signature,
                public_key
            )

            def verified_candidate(engine, candidate_version):

                check_cancelled(cancelled)

                check_current_version(
                    root, target, installed
                )

                verify_tree(
                    engine.parent, fingerprints
                )

                authenticate_installed(
                    root,
                    candidate_version,
                    target,
                    public_key
                )

                if validate(
                    engine, candidate_version
                ) is not True:

                    return False

                verify_tree(
                    engine.parent, fingerprints
                )

                authenticate_installed(
                    root,
                    candidate_version,
                    target,
                    public_key
                )

                check_cancelled(cancelled)

                return True

            return activate_version(
                root,
                version,
                target,
                verified_candidate
            )
