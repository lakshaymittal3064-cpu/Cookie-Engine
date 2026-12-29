import sys
import unittest

from cookie_engine_validation import (
    probe_uci,
    EngineValidationError
)


VERSION = "v0.14.0"


FAKE_ENGINE = """
import sys
import time

mode = sys.argv[1]

for raw in sys.stdin:

    command = raw.strip()

    if command == "uci":

        if mode == "timeout":
            time.sleep(60)

        if mode == "missing_handshake":
            sys.exit(0)

        if mode == "oversized_output":
            print("x" * 9000, flush=True)

        version = (
            "v9.0.0" if mode == "wrong_version"
            else "v0.14.0"
        )

        print(
            "id name Cookie Engine " + version,
            flush=True
        )

        print("uciok", flush=True)

    elif command == "isready":

        print("readyok", flush=True)

    elif command.startswith("go "):

        move = (
            "e2e5" if mode == "illegal_move"
            else "e2e4"
        )

        print("bestmove " + move, flush=True)

    elif command == "quit":

        sys.exit(4 if mode == "bad_exit" else 0)
"""


class EngineValidationTests(unittest.TestCase):

    def validate(self, mode, timeout=10):

        return probe_uci(
            [
                sys.executable,
                "-u",
                "-c",
                FAKE_ENGINE,
                mode
            ],
            VERSION,
            timeout=timeout
        )

    def test_valid_engine(self):

        self.assertTrue(
            self.validate("normal")
        )

    def test_wrong_version(self):

        with self.assertRaises(EngineValidationError):

            self.validate("wrong_version")

    def test_illegal_move(self):

        with self.assertRaises(EngineValidationError):

            self.validate("illegal_move")

    def test_missing_handshake(self):

        with self.assertRaises(EngineValidationError):

            self.validate("missing_handshake")

    def test_timeout(self):

        with self.assertRaises(EngineValidationError):

            self.validate("timeout", timeout=1)

    def test_unsuccessful_shutdown(self):

        with self.assertRaises(EngineValidationError):

            self.validate("bad_exit")

    def test_oversized_output(self):

        with self.assertRaises(EngineValidationError):

            self.validate("oversized_output")


if __name__ == "__main__":
    unittest.main()
