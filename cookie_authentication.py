"""Persistent authentication of managed engine installations."""

import os
import stat
import tempfile

from pathlib import Path

from cookie_installation import (
    InstallationError,
    version_directory,
    require_directory,
    inspect_path
)

from cookie_activity import update_activation

from cookie_manifest import (
    ManifestError,
    package_name,
    verify_manifest,
    verify_package
)

from cookie_signatures import (
    SignatureError,
    MAX_MANIFEST_SIZE,
    SIGNATURE_SIZE
)

from cookie_extractor import (
    ExtractionError,
    expected_files,
    stage_extracted_package
)


MANIFEST_NAME = "release-manifest.json"

SIGNATURE_NAME = "release-manifest.sig"


class AuthenticationError(InstallationError):
    pass


def record_directory(root, version):

    directory = version_directory(root, version)

    return directory.with_name(
        directory.name + ".auth"
    )


def require_regular(path):

    info = inspect_path(path)

    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_size <= 0
    ):

        raise AuthenticationError(
            "Unsafe authentication record file."
        )

    return info


def read_small(path, limit):

    info = require_regular(path)

    if info.st_size > limit:
        raise AuthenticationError("Record exceeds size limit.")

    with path.open("rb") as file:

        data = file.read(limit + 1)

    if len(data) > limit:
        raise AuthenticationError("Record exceeds size limit.")

    return data


def write_record_file(path, data):

    with path.open("xb") as file:

        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def copy_archive(source, destination, limit):

    require_regular(source)

    total = 0

    with source.open("rb") as src:

        with destination.open("xb") as dst:

            while True:

                chunk = src.read(65536)

                if not chunk:
                    break

                total += len(chunk)

                if total > limit:

                    raise AuthenticationError(
                        "Archive exceeds signed size."
                    )

                dst.write(chunk)

            dst.flush()
            os.fsync(dst.fileno())

    if total != limit:
        raise AuthenticationError("Archive size mismatch.")


def verify_record(
    record, installed, version, target, public_key
):

    # Local imports avoid circular dependencies when
    # authentication is connected to the installer.

    from cookie_installer import fingerprint, verify_tree

    try:

        require_directory(record)

        filename = package_name(version, target)

        expected = {
            MANIFEST_NAME,
            SIGNATURE_NAME,
            filename
        }

        if {p.name for p in record.iterdir()} != expected:

            raise AuthenticationError(
                "Unexpected authentication record contents."
            )

        manifest = read_small(
            record / MANIFEST_NAME,
            MAX_MANIFEST_SIZE
        )

        signature = read_small(
            record / SIGNATURE_NAME,
            SIGNATURE_SIZE
        )

        trusted = verify_manifest(
            manifest,
            signature,
            public_key,
            version,
            target
        )

        archive = record / filename

        require_regular(archive)

        verify_package(archive, trusted)

        with stage_extracted_package(
            archive, target
        ) as extracted:

            _, allowed = expected_files(target)

            fingerprints = {
                name: fingerprint(extracted / name)
                for name in allowed
            }

            verify_tree(installed, fingerprints)

        return manifest

    except AuthenticationError:
        raise

    except (
        ManifestError,
        SignatureError,
        ExtractionError,
        InstallationError,
        OSError
    ) as exc:

        raise AuthenticationError(
            "Persistent installation authentication failed."
        ) from exc


def persist_record(
    root,
    version,
    target,
    package,
    manifest,
    signature,
    public_key
):

    package = Path(package)

    root = Path(root)

    with update_activation(root):

        installed = version_directory(root, version)

        destination = record_directory(root, version)

        try:

            trusted = verify_manifest(
                manifest,
                signature,
                public_key,
                version,
                target
            )

            require_directory(installed)

            if os.path.lexists(destination):

                existing = verify_record(
                    destination,
                    installed,
                    version,
                    target,
                    public_key
                )

                if existing != manifest:

                    raise AuthenticationError(
                        "Conflicting authentication record."
                    )

                return True

            with tempfile.TemporaryDirectory(
                prefix=".auth-staging-",
                dir=root / "versions"
            ) as temporary:

                record = Path(temporary) / "record"

                record.mkdir(mode=0o700)

                write_record_file(
                    record / MANIFEST_NAME,
                    manifest
                )

                write_record_file(
                    record / SIGNATURE_NAME,
                    signature
                )

                copy_archive(
                    package,
                    record / trusted["name"],
                    trusted["size"]
                )

                verify_record(
                    record,
                    installed,
                    version,
                    target,
                    public_key
                )

                if os.path.lexists(destination):

                    raise AuthenticationError(
                        "Authentication destination already exists."
                    )

                os.rename(record, destination)

        except AuthenticationError:
            raise

        except (
            ManifestError,
            SignatureError,
            InstallationError,
            OSError
        ) as exc:

            raise AuthenticationError(
                "Unable to preserve authenticated release."
            ) from exc

    return True


def authenticate_installed(
    root, version, target, public_key
):

    installed = version_directory(root, version)

    record = record_directory(root, version)

    verify_record(
        record,
        installed,
        version,
        target,
        public_key
    )

    return True


def authenticate_official_engine(
    engine, version, target
):

    from cookie_trusted_keys import (
        TRUSTED_RELEASE_PUBLIC_KEY
    )

    engine = Path(engine)

    root = engine.parent.parent.parent

    expected_directory = version_directory(
        root, version
    )

    engine_name, _ = expected_files(target)

    if engine != expected_directory / engine_name:

        raise AuthenticationError(
            "Unexpected managed executable path."
        )

    return authenticate_installed(
        root,
        version,
        target,
        TRUSTED_RELEASE_PUBLIC_KEY
    )
