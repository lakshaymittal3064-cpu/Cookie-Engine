import os
import sys
import chess
import queue
import time
import unittest
import threading
import subprocess

from pathlib import Path


# Use a deterministic simulated evaluator.
# No trained model or neural dependencies are needed.

ENGINE_SCRIPT = '''
import sys
import uci
import neural_uci_options


class TestEvaluator:

    def evaluate(self, board):

        return 123


def factory(settings):

    if settings.model_path != "<default>":

        raise FileNotFoundError("Test model unavailable")

    return TestEvaluator()


neural_uci_options.build_evaluator = factory

uci.uci_loop()

assert "torch" not in sys.modules
assert "numpy" not in sys.modules
'''


class TestNeuralUCIProtocol(unittest.TestCase):

    def setUp(self):

        env = os.environ.copy()

        env.pop("COOKIE_MANAGED_INSTALLATION_ROOT", None)

        env["COOKIE_RESULTS_DIR"] = "invalid_relative_path"

        self.process = subprocess.Popen(
            [sys.executable, "-u", "-c", ENGINE_SCRIPT],
            cwd=Path(__file__).resolve().parent,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env
        )

        self.messages = queue.Queue()

        self.reader = threading.Thread(
            target=self.read_output,
            daemon=True
        )

        self.reader.start()

        self.addCleanup(self.close_engine)

    def read_output(self):

        for line in self.process.stdout:

            self.messages.put(line.rstrip())

        self.messages.put(None)

    def send(self, command):

        self.process.stdin.write(command + "\n")

        self.process.stdin.flush()

    def receive_until(self, prefix, timeout=20):

        deadline = time.monotonic() + timeout

        lines = []

        while True:

            remaining = deadline - time.monotonic()

            if remaining <= 0:

                self.fail(f"UCI timeout: {lines}")

            try:

                line = self.messages.get(
                    timeout=remaining
                )

            except queue.Empty:

                self.fail(f"UCI timeout: {lines}")

            if line is None:

                self.fail(
                    f"Engine exited unexpectedly: {lines}"
                )

            lines.append(line)

            if line.startswith(prefix):

                return lines

    def ready(self):

        self.send("isready")

        return self.receive_until("readyok")

    def search(self):

        self.send("position startpos")

        self.send("go depth 1")

        return self.receive_until("bestmove ")

    def assert_legal_move(self, lines):

        move = chess.Move.from_uci(
            lines[-1].split()[1]
        )

        self.assertIn(
            move, chess.Board().legal_moves
        )

    def close_engine(self):

        try:

            if self.process.poll() is None:

                self.send("quit")

                self.process.wait(timeout=10)

            self.assertEqual(
                self.process.returncode, 0
            )

        finally:

            if self.process.poll() is None:

                self.process.kill()

                self.process.wait()

            self.reader.join(timeout=5)

            self.process.stdin.close()

            self.process.stdout.close()

    def test_handshake_and_classical_default(self):

        self.send("uci")

        lines = self.receive_until("uciok")

        for name in (
            "UseNeural",
            "NeuralWeight",
            "NeuralCache",
            "NeuralCacheSize",
            "NeuralModelPath"
        ):

            self.assertTrue(
                any(
                    line.startswith(
                        f"option name {name} type "
                    )
                    for line in lines
                )
            )

        self.ready()

        lines = self.search()

        self.assertIn(
            "info string Evaluation: classical",
            lines
        )

        self.assert_legal_move(lines)

    def test_neural_worker_context(self):

        self.send(
            "setoption name UseNeural value true"
        )

        self.ready()

        lines = self.search()

        self.assertIn(
            "info string Evaluation: hybrid "
            "(5% neural), cache capacity=65536",
            lines
        )

        self.assertTrue(
            any(
                line.startswith(
                    "info depth 1 score cp -123 "
                )
                for line in lines
            )
        )

        self.assert_legal_move(lines)

        self.send(
            "setoption name UseNeural value false"
        )

        self.ready()

        lines = self.search()

        self.assertIn(
            "info string Evaluation: classical",
            lines
        )

        self.assert_legal_move(lines)

    def test_model_failure_and_recovery(self):

        self.send(
            "setoption name UseNeural value true"
        )

        self.send(
            "setoption name NeuralModelPath "
            "value missing model.pt"
        )

        lines = self.ready()

        self.assertTrue(
            any(
                line.startswith(
                    "info string Error:"
                )
                for line in lines
            )
        )

        lines = self.search()

        self.assertEqual(
            lines[-1], "bestmove 0000"
        )

        self.assertNotIn(
            "info string Evaluation: classical",
            lines
        )

        self.send(
            "setoption name NeuralModelPath "
            "value <default>"
        )

        self.ready()

        self.assert_legal_move(self.search())

    def test_option_change_during_search(self):

        self.send("position startpos")

        self.send("go depth 64")

        self.receive_until("info depth 1 ")

        # Changing an option must stop and join
        # the existing worker first.

        self.send(
            "setoption name UseNeural value true"
        )

        lines = self.receive_until("bestmove ")

        self.assert_legal_move(lines)

        self.ready()

        lines = self.search()

        self.assertTrue(
            any(
                line.startswith(
                    "info string Evaluation: hybrid"
                )
                for line in lines
            )
        )

        self.assert_legal_move(lines)


if __name__ == "__main__":

    unittest.main()
