"""Restricted extraction of authenticated Cookie engine packages."""

import os
import stat
import tarfile
import zipfile
import tempfile
import zlib

from pathlib import Path
from contextlib import contextmanager

from cookie_manifest import PLATFORMS


MAX_EXTRACTED_BYTES = 512 * 1024 * 1024

MAX_DOCUMENT_BYTES = 4 * 1024 * 1024

CHUNK_SIZE = 64 * 1024


class ExtractionError(Exception):
    pass


def expected_files(target):

    if target not in PLATFORMS:
        raise ExtractionError("Unsupported platform.")

    engine = (
        "Cookie.exe" if target == "Windows-x64"
        else "Cookie"
    )

    return engine, {
        engine,
        "LICENSE",
        "README.md"
    }


def validate_entry(
    name, size, allowed, seen, total
):

    if name not in allowed:
        raise ExtractionError("Unexpected archive entry.")

    if name in seen:
        raise ExtractionError("Duplicate archive entry.")

    if type(size) is not int or size <= 0:
        raise ExtractionError("Invalid archive entry size.")

    if name in ("LICENSE", "README.md"):

        if size > MAX_DOCUMENT_BYTES:
            raise ExtractionError("Document exceeds size limit.")

    if total + size > MAX_EXTRACTED_BYTES:
        raise ExtractionError("Extracted size limit exceeded.")


def copy_entry(source, destination, expected_size):

    total = 0

    with destination.open("xb") as output:

        while True:

            chunk = source.read(
                min(CHUNK_SIZE, expected_size - total + 1)
            )

            if not chunk:
                break

            total += len(chunk)

            if total > expected_size:
                raise ExtractionError(
                    "Entry exceeds declared size."
                )

            output.write(chunk)

    if total != expected_size:
        raise ExtractionError("Incomplete archive entry.")


def extract_zip(package, directory, allowed):

    seen = set()
    total = 0

    with zipfile.ZipFile(package, "r") as archive:

        members = archive.infolist()

        if len(members) != len(allowed):
            raise ExtractionError("Unexpected archive file count.")

        for member in members:

            name = member.orig_filename

            mode = member.external_attr >> 16

            file_type = stat.S_IFMT(mode)

            if (
                member.is_dir()
                or file_type not in (0, stat.S_IFREG)
                or member.external_attr & 0x10
                or member.external_attr & 0x400
            ):
                raise ExtractionError(
                    "Nonregular ZIP entry rejected."
                )

            if member.flag_bits & 1:
                raise ExtractionError(
                    "Encrypted ZIP entry rejected."
                )

            validate_entry(
                name,
                member.file_size,
                allowed,
                seen,
                total
            )

            with archive.open(member, "r") as source:

                copy_entry(
                    source,
                    directory / name,
                    member.file_size
                )

            seen.add(name)
            total += member.file_size

    return seen


def extract_tar(package, directory, allowed):

    seen = set()
    total = 0
    root_seen = False

    with tarfile.open(package, "r|gz") as archive:

        for member in archive:

            name = member.name

            if name in (".", "./") and member.isdir():

                if root_seen or member.size != 0:
                    raise ExtractionError("Invalid archive root.")

                root_seen = True
                continue

            if name.startswith("./"):
                name = name[2:]

            if (
                member.type not in (
                    tarfile.REGTYPE,
                    tarfile.AREGTYPE
                )
                or member.issparse()
            ):
                raise ExtractionError(
                    "Nonregular TAR entry rejected."
                )

            validate_entry(
                name,
                member.size,
                allowed,
                seen,
                total
            )

            source = archive.extractfile(member)

            if source is None:
                raise ExtractionError(
                    "Unable to read archive entry."
                )

            with source:

                copy_entry(
                    source,
                    directory / name,
                    member.size
                )

            seen.add(name)
            total += member.size

    return seen


@contextmanager
def stage_extracted_package(package, target):

    """Extract a previously authenticated package.

    The extracted files exist only inside this context.
    """

    package = Path(package)

    engine_name, allowed = expected_files(target)

    with tempfile.TemporaryDirectory(
        prefix="cookie-extracted-"
    ) as temporary:

        directory = Path(temporary)

        try:

            if target == "Windows-x64":

                seen = extract_zip(
                    package,
                    directory,
                    allowed
                )

            else:

                seen = extract_tar(
                    package,
                    directory,
                    allowed
                )

            if seen != allowed:
                raise ExtractionError(
                    "Required release files are missing."
                )

            engine = directory / engine_name

            if os.name == "posix" and target != "Windows-x64":

                engine.chmod(0o700)

        except (
            OSError,
            EOFError,
            ValueError,
            RuntimeError,
            NotImplementedError,
            zipfile.BadZipFile,
            tarfile.TarError,
            zlib.error
        ) as exc:

            raise ExtractionError(
                "Unable to extract release archive safely."
            ) from exc

        yield directory
