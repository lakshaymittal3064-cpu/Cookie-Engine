import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey
)

from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat
)

from cookie_signatures import (
    SignatureError,
    signature_payload,
    verify_signature,
    MAX_MANIFEST_SIZE
)


class SignatureTests(unittest.TestCase):

    def setUp(self):

        self.private_key = Ed25519PrivateKey.generate()

        self.public_key = (
            self.private_key.public_key().public_bytes(
                Encoding.Raw,
                PublicFormat.Raw
            )
        )

        self.manifest = b'{"version":"v0.14.0"}'

        self.signature = self.private_key.sign(
            signature_payload(self.manifest)
        )

    def test_valid_signature(self):

        self.assertTrue(
            verify_signature(
                self.manifest,
                self.signature,
                self.public_key
            )
        )

    def test_modified_manifest(self):

        with self.assertRaises(SignatureError):

            verify_signature(
                b'{"version":"v9.99.0"}',
                self.signature,
                self.public_key
            )

    def test_modified_signature(self):

        modified = bytes(
            [self.signature[0] ^ 1]
        ) + self.signature[1:]

        with self.assertRaises(SignatureError):

            verify_signature(
                self.manifest,
                modified,
                self.public_key
            )

    def test_wrong_public_key(self):

        other_key = Ed25519PrivateKey.generate()

        other_public = (
            other_key.public_key().public_bytes(
                Encoding.Raw,
                PublicFormat.Raw
            )
        )

        with self.assertRaises(SignatureError):

            verify_signature(
                self.manifest,
                self.signature,
                other_public
            )

    def test_invalid_public_key_length(self):

        with self.assertRaises(SignatureError):

            verify_signature(
                self.manifest,
                self.signature,
                b"invalid"
            )

    def test_invalid_signature_length(self):

        with self.assertRaises(SignatureError):

            verify_signature(
                self.manifest,
                b"invalid",
                self.public_key
            )

    def test_empty_manifest(self):

        with self.assertRaises(SignatureError):

            verify_signature(
                b"",
                self.signature,
                self.public_key
            )

    def test_oversized_manifest(self):

        with self.assertRaises(SignatureError):

            signature_payload(
                b"x" * (MAX_MANIFEST_SIZE + 1)
            )

    def test_invalid_manifest_type(self):

        with self.assertRaises(SignatureError):

            signature_payload("invalid")

    def test_wrong_signing_context(self):

        signature = self.private_key.sign(self.manifest)

        with self.assertRaises(SignatureError):

            verify_signature(
                self.manifest,
                signature,
                self.public_key
            )


if __name__ == "__main__":
    unittest.main()
