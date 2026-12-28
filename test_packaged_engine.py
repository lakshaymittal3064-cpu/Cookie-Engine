import sys
import subprocess
import threading
import queue
import tempfile
import time
from pathlib import Path

import chess
from cookie_version import ENGINE_NAME, VERSION_TAG


def test_engine(executable):
    executable = Path(executable).resolve()

    if not executable.is_file():
        raise FileNotFoundError(executable)

    with tempfile.TemporaryDirectory() as folder:
        process = subprocess.Popen(
            [str(executable)],
            cwd=folder,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        messages = queue.Queue()

        def read_output():
            for line in process.stdout:
                messages.put(line.strip())

            messages.put(None)

        threading.Thread(
            target=read_output,
            daemon=True
        ).start()

        def send(command):
            process.stdin.write(command + chr(10))
            process.stdin.flush()

        def wait_for(prefix, timeout=30):
            deadline = time.monotonic() + timeout
            received = []

            while time.monotonic() < deadline:
                try:
                    line = messages.get(
                        timeout=max(0.01, deadline-time.monotonic())
                    )
                except queue.Empty:
                    break

                if line is None:
                    raise RuntimeError("Engine exited unexpectedly.")

                print(line, flush=True)
                received.append(line)

                if line.startswith(prefix):
                    return line, received

            raise TimeoutError(f"Missing engine response: {prefix}")

        try:
            send("uci")
            _, output = wait_for("uciok")

            assert f"id name {ENGINE_NAME} {VERSION_TAG}" in output
            assert "id author Cookie Engine Contributors" in output

            print("VERSION AND AUTHOR: PASSED")

            send("isready")
            wait_for("readyok")
            print("READY RESPONSE: PASSED")

            board = chess.Board()
            board.push_uci("e2e4")

            send("position startpos moves e2e4")
            send("go depth 4")

            result, _ = wait_for("bestmove ")
            move = chess.Move.from_uci(result.split()[1])

            assert move in board.legal_moves
            print("LEGAL BEST MOVE: PASSED")

            send("quit")
            assert process.wait(timeout=15) == 0

            print("CLEAN SHUTDOWN: PASSED")
            print("ALL PACKAGED ENGINE TESTS PASSED")

        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


if __name__ == "__main__":
    test_engine(sys.argv[1])
