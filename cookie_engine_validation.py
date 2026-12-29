"""UCI smoke testing of authenticated engine candidates."""

import os
import stat
import time
import queue
import threading
import tempfile
import subprocess

from pathlib import Path

import chess

from cookie_version import ENGINE_NAME

from cookie_manifest import validate_version

from cookie_installation import (
    InstallationError,
    inspect_path
)


VALIDATION_TIMEOUT = 30

MAX_OUTPUT_BYTES = 256 * 1024

MAX_LINE_BYTES = 8192

MAX_OUTPUT_LINES = 4096


class EngineValidationError(InstallationError):
    pass


def probe_uci(command, version, timeout=VALIDATION_TIMEOUT):

    validate_version(version)

    messages = queue.Queue()

    reader_errors = []

    deadline = time.monotonic() + timeout

    def remaining():

        seconds = deadline - time.monotonic()

        if seconds <= 0:
            raise EngineValidationError(
                "Engine validation timed out."
            )

        return seconds

    with tempfile.TemporaryDirectory(
        prefix="cookie-validation-"
    ) as working_directory:

        try:

            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=working_directory,
                creationflags=(
                    subprocess.CREATE_NO_WINDOW
                    if os.name == "nt" else 0
                )
            )

        except OSError as exc:

            raise EngineValidationError(
                "Unable to launch candidate engine."
            ) from exc

        def reader():

            total = 0
            lines = 0

            try:

                while True:

                    raw = process.stdout.readline(
                        MAX_LINE_BYTES + 1
                    )

                    if not raw:
                        break

                    total += len(raw)
                    lines += 1

                    if (
                        len(raw) > MAX_LINE_BYTES
                        or total > MAX_OUTPUT_BYTES
                        or lines > MAX_OUTPUT_LINES
                    ):

                        raise EngineValidationError(
                            "Engine output exceeds validation limits."
                        )

                    messages.put(
                        raw.decode(
                            "utf-8", errors="replace"
                        ).strip()
                    )

            except Exception as exc:

                reader_errors.append(exc)

                messages.put(exc)

            finally:

                messages.put(None)

        thread = threading.Thread(
            target=reader,
            daemon=True
        )

        thread.start()

        def send(command_text):

            remaining()

            process.stdin.write(
                (command_text + "\n").encode("ascii")
            )

            process.stdin.flush()

        def read_until(predicate):

            received = []

            while True:

                try:

                    line = messages.get(
                        timeout=remaining()
                    )

                except queue.Empty as exc:

                    raise EngineValidationError(
                        "Engine response timed out."
                    ) from exc

                if isinstance(line, Exception):

                    raise EngineValidationError(
                        "Invalid engine output."
                    ) from line

                if line is None:

                    raise EngineValidationError(
                        "Engine exited unexpectedly."
                    )

                received.append(line)

                if predicate(line):
                    return received

        try:

            send("uci")

            lines = read_until(
                lambda line: line == "uciok"
            )

            expected = f"id name {ENGINE_NAME} {version}"

            identities = [
                line for line in lines
                if line.startswith("id name ")
            ]

            if identities != [expected]:

                raise EngineValidationError(
                    "Candidate engine version mismatch."
                )

            send("isready")

            read_until(
                lambda line: line == "readyok"
            )

            send("ucinewgame")

            send("position startpos")

            send("go depth 2")

            lines = read_until(
                lambda line:
                    line.startswith("bestmove ")
            )

            parts = lines[-1].split()

            try:

                move = chess.Move.from_uci(parts[1])

            except (ValueError, IndexError) as exc:

                raise EngineValidationError(
                    "Invalid bestmove response."
                ) from exc

            if not chess.Board().is_legal(move):

                raise EngineValidationError(
                    "Candidate returned an illegal chess move."
                )

            send("quit")

            if process.wait(timeout=remaining()) != 0:

                raise EngineValidationError(
                    "Candidate engine exited unsuccessfully."
                )

            thread.join(timeout=1)

            if reader_errors or thread.is_alive():

                raise EngineValidationError(
                    "Engine output validation failed."
                )

            return True

        except (OSError, subprocess.TimeoutExpired) as exc:

            raise EngineValidationError(
                "Engine communication or shutdown failed."
            ) from exc

        finally:

            if process.poll() is None:

                process.kill()

                process.wait(timeout=5)

            thread.join(timeout=1)

            process.stdin.close()

            if not thread.is_alive():
                process.stdout.close()


def validate_candidate(path, version):

    """Validate an already authenticated engine executable."""

    path = Path(path).absolute()

    info = inspect_path(path)

    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_size <= 0
    ):

        raise EngineValidationError(
            "Unsafe candidate executable."
        )

    return probe_uci(
        [str(path)],
        version
    )
