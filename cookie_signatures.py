"""Digital signature verification for Cookie Engine releases."""

from cryptography.exceptions import InvalidSignature

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PublicKey
)


SIGNATURE_SIZE = 64
PUBLIC_KEY_SIZE = 32

MAX_MANIFEST_SIZE = 1024 * 1024

SIGNING_CONTEXT = b"CookieEngine:ReleaseManifest:v1\x00"


class SignatureError(Exception):
    pass


def signature_payload(manifest):

    if not isinstance(manifest, bytes):
        raise SignatureError("Manifest must contain bytes.")

    if not manifest:
        raise SignatureError("Manifest cannot be empty.")

    if len(manifest) > MAX_MANIFEST_SIZE:
        raise SignatureError("Manifest exceeds size limit.")

    return SIGNING_CONTEXT + manifest


def verify_signature(manifest, signature, public_key):

    if (
        not isinstance(public_key, bytes)
        or len(public_key) != PUBLIC_KEY_SIZE
    ):
        raise SignatureError("Invalid public key.")

    if (
        not isinstance(signature, bytes)
        or len(signature) != SIGNATURE_SIZE
    ):
        raise SignatureError("Invalid signature format.")

    payload = signature_payload(manifest)

    try:

        key = Ed25519PublicKey.from_public_bytes(public_key)

        key.verify(signature, payload)

    except (InvalidSignature, ValueError) as exc:

        raise SignatureError(
            "Release signature verification failed."
        ) from exc

    return True
