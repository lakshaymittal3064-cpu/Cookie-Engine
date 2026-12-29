import io
import stat
import tarfile
import zipfile
import tempfile
import unittest
import warnings

from pathlib import Path
from unittest.mock import patch

from cookie_extractor import (
    ExtractionError,
    stage_extracted_package
)


class ExtractorTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp.cleanup)

        self.directory = Path(self.temp.name)

        self.zip_path = self.directory / "Cookie.zip"

        self.tar_path = self.directory / "Cookie.tar.gz"

        self.windows_files = {
            "Cookie.exe": b"Test engine executable",
            "LICENSE": b"Test license",
            "README.md": b"Test documentation"
        }

        self.unix_files = {
            "Cookie": b"Test engine executable",
            "LICENSE": b"Test license",
            "README.md": b"Test documentation"
        }

    def make_zip(self, files=None):

        if files is None:
            files = self.windows_files

        with zipfile.ZipFile(
            self.zip_path, "w", zipfile.ZIP_DEFLATED
        ) as archive:

            for name, data in files.items():
                archive.writestr(name, data)

        return self.zip_path

    def make_tar(self, files=None):

        if files is None:
            files = self.unix_files

        with tarfile.open(self.tar_path, "w:gz") as archive:

            root = tarfile.TarInfo(".")
            root.type = tarfile.DIRTYPE

            archive.addfile(root)

            for name, data in files.items():

                member = tarfile.TarInfo("./" + name)

                member.size = len(data)

                archive.addfile(
                    member, io.BytesIO(data)
                )

        return self.tar_path

    def reject_zip(self):

        with self.assertRaises(ExtractionError):

            with stage_extracted_package(
                self.zip_path, "Windows-x64"
            ):
                self.fail("Invalid ZIP archive accepted.")

    def reject_tar(self):

        with self.assertRaises(ExtractionError):

            with stage_extracted_package(
                self.tar_path, "Linux-x64"
            ):
                self.fail("Invalid TAR archive accepted.")

    def test_valid_zip(self):

        package = self.make_zip()

        with stage_extracted_package(
            package, "Windows-x64"
        ) as directory:

            for name, data in self.windows_files.items():

                self.assertEqual(
                    (directory / name).read_bytes(),
                    data
                )

        self.assertFalse(directory.exists())

    def test_valid_tar_platforms(self):

        package = self.make_tar()

        for target in (
            "Linux-x64",
            "macOS-Intel-x64",
            "macOS-AppleSilicon-arm64"
        ):

            with self.subTest(target=target):

                with stage_extracted_package(
                    package, target
                ) as directory:

                    for name, data in self.unix_files.items():

                        self.assertEqual(
                            (directory / name).read_bytes(),
                            data
                        )

                self.assertFalse(directory.exists())

    def test_invalid_paths(self):

        for name in (
            "../unexpected.txt",
            "/unexpected.txt",
            "C:/unexpected.txt",
            "folder/README.md",
            "README.md:unexpected",
            "readme.md"
        ):

            with self.subTest(name=name):

                files = self.windows_files.copy()

                del files["README.md"]

                files[name] = b"Rejected test data"

                self.make_zip(files)

                self.reject_zip()

    def test_unexpected_file(self):

        files = self.windows_files.copy()

        files["unexpected.txt"] = b"Unexpected"

        self.make_zip(files)

        self.reject_zip()

    def test_missing_file(self):

        files = self.windows_files.copy()

        del files["LICENSE"]

        self.make_zip(files)

        self.reject_zip()

    def test_duplicate_filename(self):

        with zipfile.ZipFile(
            self.zip_path, "w"
        ) as archive:

            archive.writestr(
                "Cookie.exe", b"Engine"
            )

            archive.writestr(
                "README.md", b"Documentation"
            )

            with warnings.catch_warnings():

                warnings.simplefilter("ignore", UserWarning)

                archive.writestr(
                    "README.md", b"Duplicate"
                )

        self.reject_zip()

    def test_zip_symbolic_link(self):

        with zipfile.ZipFile(
            self.zip_path, "w"
        ) as archive:

            member = zipfile.ZipInfo("Cookie.exe")

            member.create_system = 3

            member.external_attr = (
                (stat.S_IFLNK | 0o777) << 16
            )

            archive.writestr(member, b"Test target")

            archive.writestr("LICENSE", b"License")

            archive.writestr("README.md", b"Documentation")

        self.reject_zip()

    def test_tar_links_and_special_files(self):

        for kind in (
            tarfile.SYMTYPE,
            tarfile.LNKTYPE,
            tarfile.FIFOTYPE,
            tarfile.DIRTYPE
        ):

            with self.subTest(kind=kind):

                with tarfile.open(
                    self.tar_path, "w:gz"
                ) as archive:

                    member = tarfile.TarInfo("Cookie")

                    member.type = kind

                    archive.addfile(member)

                self.reject_tar()

    def test_tar_path_traversal(self):

        files = self.unix_files.copy()

        del files["README.md"]

        files["../unexpected.txt"] = b"Rejected"

        self.make_tar(files)

        self.reject_tar()

    def test_extracted_size_limit(self):

        self.make_zip()

        with patch(
            "cookie_extractor.MAX_EXTRACTED_BYTES", 10
        ):

            self.reject_zip()

    def test_empty_file(self):

        files = self.windows_files.copy()

        files["Cookie.exe"] = b""

        self.make_zip(files)

        self.reject_zip()

    def test_corrupted_archive(self):

        self.zip_path.write_bytes(
            b"Not a valid ZIP archive"
        )

        self.reject_zip()

    def test_cleanup_after_failure(self):

        package = self.make_zip()

        with self.assertRaises(RuntimeError):

            with stage_extracted_package(
                package, "Windows-x64"
            ) as directory:

                self.assertTrue(directory.exists())

                raise RuntimeError(
                    "Simulated downstream installation failure"
                )

        self.assertFalse(directory.exists())


if __name__ == "__main__":
    unittest.main()
