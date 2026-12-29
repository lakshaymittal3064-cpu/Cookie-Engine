"""Maintainer-side release manifest generation."""

import hashlib
import hmac
import json

from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey
)

from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat
)

from cookie_manifest import (
    REPOSITORY,
    MANIFEST_SCHEMA,
    MAX_PACKAGE_SIZE,
    PLATFORMS,
    ManifestError,
    package_name,
    validate_version,
    verify_manifest
)

from cookie_signatures import signature_payload


def describe_package(path):

    path = Path(path)

    if path.is_symlink() or not path.is_file():
        raise ManifestError(
            f"Missing or invalid package: {path.name}"
        )

    digest = hashlib.sha256()
    total = 0

    with path.open("rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:
                break

            total += len(chunk)

            if total > MAX_PACKAGE_SIZE:
                raise ManifestError(
                    "Package exceeds size limit."
                )

            digest.update(chunk)

    if total == 0:
        raise ManifestError("Package is empty.")

    return {
        "name": path.name,
        "size": total,
        "sha256": digest.hexdigest()
    }


def build_manifest(directory, version):

    validate_version(version)

    directory = Path(directory)

    if not directory.is_dir():
        raise ManifestError("Release directory not found.")

    packages = {}

    for target in PLATFORMS:

        filename = package_name(version, target)

        packages[target] = describe_package(
            directory / filename
        )

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "repository": REPOSITORY,
        "version": version,
        "channel": "stable",
        "packages": packages
    }

    return (
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
            ensure_ascii=True
        ) + "\n"
    ).encode("utf-8")


def sign_manifest(
    manifest,
    private_key,
    trusted_public_key,
    expected_version
):

    if not isinstance(private_key, Ed25519PrivateKey):
        raise ManifestError("Invalid signing key type.")

    actual_public_key = (
        private_key.public_key().public_bytes(
            Encoding.Raw,
            PublicFormat.Raw
        )
    )

    if not hmac.compare_digest(
        actual_public_key,
        trusted_public_key
    ):
        raise ManifestError(
            "Signing key does not match trusted public key."
        )

    signature = private_key.sign(
        signature_payload(manifest)
    )

    for target in PLATFORMS:

        verify_manifest(
            manifest,
            signature,
            trusted_public_key,
            expected_version,
            target
        )

    return signature


def manifest_fingerprint(manifest):

    return hashlib.sha256(manifest).hexdigest()


def confirm_review(manifest, reviewed_digest):

    if not hmac.compare_digest(
        manifest_fingerprint(manifest),
        reviewed_digest
    ):

        raise ManifestError(
            "Release packages differ from reviewed manifest."
        )


def write_signed_metadata(output, manifest, signature):

    output = Path(output)

    # Never overwrite an existing signing output directory.
    output.mkdir(mode=0o700, exist_ok=False)

    for name, content in (
        ("release-manifest.json", manifest),
        ("release-manifest.sig", signature)
    ):

        with (output / name).open("xb") as file:

            file.write(content)
            file.flush()

            import os
            os.fsync(file.fileno())


def signing_main():

    import argparse
    import getpass
    import os
    import subprocess
    import warnings

    from cryptography.hazmat.primitives.serialization import (
        load_pem_private_key
    )

    from cookie_version import VERSION_TAG

    from cookie_trusted_keys import (
        TRUSTED_RELEASE_PUBLIC_KEY
    )

    parser = argparse.ArgumentParser(
        description="Review or sign official Cookie releases."
    )

    parser.add_argument(
        "mode", choices=("review", "sign")
    )

    parser.add_argument(
        "--directory", required=True
    )

    parser.add_argument(
        "--version", required=True
    )

    parser.add_argument("--reviewed-digest")
    parser.add_argument("--commit")
    parser.add_argument("--output")

    args = parser.parse_args()

    directory = Path(args.directory).resolve()

    if args.version != VERSION_TAG:

        raise ManifestError(
            "Release version differs from source version."
        )

    manifest = build_manifest(
        directory, args.version
    )

    digest = manifest_fingerprint(manifest)

    print(manifest.decode("utf-8"))
    print("Manifest SHA256:", digest)

    if args.mode == "review":

        print("REVIEW ONLY - NOTHING SIGNED")

        return

    if not all((
        args.reviewed_digest,
        args.commit,
        args.output
    )):

        parser.error(
            "Signing requires reviewed digest, commit and output."
        )

    confirm_review(
        manifest,
        args.reviewed_digest
    )

    repo = Path(__file__).resolve().parent

    def git(*arguments):

        return subprocess.check_output(
            ["git", *arguments],
            cwd=repo,
            text=True
        ).strip()

    if git("rev-parse", "HEAD") != args.commit:

        raise ManifestError(
            "Source commit does not match reviewed commit."
        )

    if git("status", "--porcelain"):

        raise ManifestError(
            "Signing requires a clean source checkout."
        )

    output = Path(args.output).resolve()

    if output.is_relative_to(repo):

        raise ManifestError(
            "Signing output must be outside the repository."
        )

    if os.path.lexists(output):

        raise ManifestError(
            "Signing output already exists."
        )

    private_path = (
        Path(os.environ["LOCALAPPDATA"])
        / "CookieEngineSigning"
        / "release-private.pem"
    ).resolve()

    if private_path.is_relative_to(repo):

        raise ManifestError(
            "Private key must remain outside the repository."
        )

    if not private_path.is_file():

        raise ManifestError(
            "Official signing key not found."
        )

    print("Reviewed source commit:", args.commit)

    confirmation = input(
        "Confirm reviewed release version: "
    ).strip()

    if confirmation != args.version:

        raise ManifestError("Signing cancelled.")

    warnings.simplefilter(
        "error", getpass.GetPassWarning
    )

    password = getpass.getpass(
        "Official signing key passphrase: "
    ).encode("utf-8")

    try:

        private_key = load_pem_private_key(
            private_path.read_bytes(),
            password=password
        )

    finally:

        del password

    signature = sign_manifest(
        manifest,
        private_key,
        TRUSTED_RELEASE_PUBLIC_KEY,
        args.version
    )

    del private_key

    # Confirm package contents did not change during signing.
    confirm_review(
        build_manifest(directory, args.version),
        digest
    )

    write_signed_metadata(
        output, manifest, signature
    )

    print("OFFICIAL RELEASE MANIFEST SIGNED")
    print("Signed metadata directory:", output)


if __name__ == "__main__":

    signing_main()
