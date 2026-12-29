"""Maintainer-only release signing key generation tool."""

import os
import hashlib
import getpass
import warnings

from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey
)

from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PrivateFormat,
    PublicFormat,
    BestAvailableEncryption,
    load_pem_private_key
)

from cookie_signatures import (
    signature_payload,
    verify_signature
)


def main():

    repo = Path(__file__).resolve().parent

    signing_dir = (
        Path(os.environ["LOCALAPPDATA"])
        / "CookieEngineSigning"
    ).resolve()

    if signing_dir.is_relative_to(repo):
        raise RuntimeError(
            "Signing directory must be outside the repository."
        )

    private_path = signing_dir / "release-private.pem"

    public_path = repo / "cookie_trusted_keys.py"

    if public_path.exists() and not private_path.exists():
        raise RuntimeError(
            "Existing public key found. Recover the original private key."
        )

    warnings.simplefilter(
        "error", getpass.GetPassWarning
    )

    if private_path.exists():

        print("Existing signing key found.")

        password = getpass.getpass(
            "Enter existing signing passphrase: "
        ).encode("utf-8")

    else:

        password = getpass.getpass(
            "Create a strong signing passphrase: "
        ).encode("utf-8")

        confirmation = getpass.getpass(
            "Confirm signing passphrase: "
        ).encode("utf-8")

        if password != confirmation:
            raise RuntimeError("Passphrases do not match.")

        if len(password) < 16:
            raise RuntimeError(
                "Use a passphrase of at least 16 characters."
            )

        signing_dir.mkdir(parents=True, exist_ok=True)

        private_key = Ed25519PrivateKey.generate()

        encrypted = private_key.private_bytes(
            Encoding.PEM,
            PrivateFormat.PKCS8,
            BestAvailableEncryption(password)
        )

        with private_path.open("xb") as file:
            file.write(encrypted)

        print("Encrypted private key created outside repository.")

    restored = load_pem_private_key(
        private_path.read_bytes(),
        password=password
    )

    if not isinstance(restored, Ed25519PrivateKey):
        raise RuntimeError("Unexpected signing key type.")

    public_key = restored.public_key().public_bytes(
        Encoding.Raw,
        PublicFormat.Raw
    )

    fingerprint = hashlib.sha256(
        public_key
    ).hexdigest()

    test_manifest = b"Cookie release signing identity test"

    signature = restored.sign(
        signature_payload(test_manifest)
    )

    verify_signature(
        test_manifest,
        signature,
        public_key
    )

    public_source = (
        '"""Official Cookie release verification key."""\n\n'
        'TRUSTED_RELEASE_PUBLIC_KEY = bytes.fromhex(\n'
        f'    "{public_key.hex()}"\n'
        ')\n'
    )

    if public_path.exists():

        if public_path.read_text(
            encoding="ascii"
        ) != public_source:

            raise RuntimeError(
                "Trusted public key mismatch. No key replaced."
            )

    else:

        with public_path.open(
            "x", encoding="ascii"
        ) as file:

            file.write(public_source)

    print("Public verification key ready.")
    print("Public key SHA256 fingerprint:", fingerprint)
    print("SIGNING KEY VERIFICATION PASSED")


if __name__ == "__main__":
    main()
