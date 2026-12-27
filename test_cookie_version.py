import unittest

from cookie_version import (
    ENGINE_VERSION,
    VERSION_TAG,
    parse_version,
    is_update_available,
)


class VersionTests(unittest.TestCase):

    def test_current_version(self):
        self.assertEqual(
            parse_version(ENGINE_VERSION),
            parse_version(VERSION_TAG)
        )

    def test_newer_release(self):
        self.assertTrue(is_update_available("0.13.0", "0.14.0"))

    def test_same_release(self):
        self.assertFalse(is_update_available("0.13.0", "0.13.0"))

    def test_older_release(self):
        self.assertFalse(is_update_available("0.13.0", "0.12.0"))

    def test_numeric_comparison(self):
        self.assertTrue(is_update_available("0.9.0", "0.13.0"))

    def test_patch_update(self):
        self.assertTrue(is_update_available("0.13.0", "0.13.1"))

    def test_major_update(self):
        self.assertTrue(is_update_available("0.99.0", "1.0.0"))

    def test_tag_prefix(self):
        self.assertTrue(is_update_available("v0.13.0", "v0.14.0"))

    def test_invalid_version(self):
        with self.assertRaises(ValueError):
            parse_version("invalid")

    def test_prerelease_rejection(self):
        with self.assertRaises(ValueError):
            parse_version("0.14.0-beta")


if __name__ == "__main__":
    unittest.main()
