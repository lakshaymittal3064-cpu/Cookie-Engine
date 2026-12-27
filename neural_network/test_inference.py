
import hashlib
import json
import math
import tempfile

from pathlib import Path

import chess
import torch

from neural_network.board_encoder import encode_board

from neural_network.model import CookieNet

from neural_network.inference import (
    NeuralEvaluator,
    DEFAULT_MODEL_PATH,
    DEFAULT_MANIFEST_PATH
)


def create_positions():

    positions = {
        "Starting position": chess.Board()
    }

    board = chess.Board()

    board.push_san("e4")

    positions["Black to move"] = board.copy()

    for move in [
        "e5", "Nf3", "Nc6",
        "Bb5", "a6"
    ]:

        board.push_san(move)

    positions["Opening position"] = board.copy()

    positions["White extra queen"] = chess.Board(
    "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1"
)

    positions["Black extra queen"] = chess.Board(
    "4k3/3q4/8/8/8/8/8/4K3 b - - 0 1"
)

    positions["Castling rights"] = chess.Board(
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
    )

    board = chess.Board()

    for move in [
        "e4", "a6", "e5", "d5"
    ]:

        board.push_san(move)

    positions["En passant"] = board.copy()

    for name, position in positions.items():

        if not position.is_valid():

            raise RuntimeError(
                f"Invalid test position: {name}"
            )

    return positions


def expect_error(function, error_type):

    try:

        function()

    except error_type:

        return

    raise AssertionError(
        f"Expected {error_type.__name__}"
    )


@torch.inference_mode()
def main():

    print("=" * 60)

    print("COOKIE ENGINE NEURAL INFERENCE TESTS")

    print("=" * 60)

    hash_before = hashlib.sha256(
        DEFAULT_MODEL_PATH.read_bytes()
    ).hexdigest()

    evaluator = NeuralEvaluator()

    metadata = evaluator.get_metadata()

    print("\nMODEL METADATA")

    print(json.dumps(
        metadata,
        indent=4
    ))

    assert metadata["model"] == "cookie_net_v1"

    assert metadata["best_epoch"] == 35

    assert metadata["parameters"] == 332225

    assert metadata["device"] == "cpu"

    assert metadata["sha256"] == hash_before

    print("\nModel loading and metadata: PASSED")

    positions = create_positions()

    boards = list(positions.values())

    assert len(boards) == 7

    predictions = []

    print("\nPOSITION EVALUATIONS")

    for name, board in positions.items():

        fen_before = board.fen()

        moves_before = list(board.move_stack)

        prediction = evaluator.evaluate(board)

        assert isinstance(prediction, float)

        assert math.isfinite(prediction)

        assert -1.0 <= prediction <= 1.0

        assert board.fen() == fen_before

        assert board.move_stack == moves_before

        predictions.append(prediction)

        print(
            f"{name:24s} | "
            f"Score: {prediction:+.6f}"
        )

    print("\nSingle-position inference: PASSED")

    print("Output range: PASSED")

    print("Board preservation: PASSED")

    batch_predictions = evaluator.evaluate_batch(
        boards
    )

    assert len(batch_predictions) == len(boards)

    for single, batch in zip(
        predictions,
        batch_predictions
    ):

        assert math.isclose(

            single,

            batch,

            rel_tol=1e-4,

            abs_tol=1e-5

        )

    assert evaluator.evaluate_batch([]) == []

    print("Batch consistency: PASSED")

    print("Empty batch handling: PASSED")

    # Compare with the original PyTorch model.

    checkpoint = torch.load(
        DEFAULT_MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    reference = CookieNet()

    reference.load_state_dict(
        checkpoint["model_state"]
    )

    reference.eval()

    max_difference = 0.0

    for board, prediction in zip(
        boards,
        predictions
    ):

        expected = reference(

            encode_board(board).unsqueeze(0)

        ).item()

        difference = abs(
            prediction - expected
        )

        max_difference = max(
            max_difference,
            difference
        )

        assert math.isclose(

            prediction,

            expected,

            rel_tol=1e-5,

            abs_tol=1e-6

        )

    print("Reference model parity: PASSED")

    print(
        "Maximum prediction difference:",
        f"{max_difference:.10f}"
    )

    # Verify side-to-move perspective symmetry.

    for board in boards:

        original = evaluator.evaluate(board)

        mirrored = evaluator.evaluate(
            board.mirror()
        )

        assert math.isclose(

            original,

            mirrored,

            rel_tol=1e-5,

            abs_tol=1e-6

        )

    print("Perspective symmetry: PASSED")

    expect_error(

        lambda: evaluator.evaluate(
            chess.Board.empty()
        ),

        ValueError

    )

    print("Invalid board rejection: PASSED")

    with tempfile.TemporaryDirectory() as folder:

        folder = Path(folder)

        expect_error(

            lambda: NeuralEvaluator(
                model_path=folder / "missing.pt"
            ),

            FileNotFoundError

        )

        print("Missing checkpoint rejection: PASSED")

        # Modify a temporary copy, never the
        # original released checkpoint.

        corrupted = folder / "corrupted.pt"

        data = bytearray(
            DEFAULT_MODEL_PATH.read_bytes()
        )

        data[len(data) // 2] ^= 1

        corrupted.write_bytes(data)

        expect_error(

            lambda: NeuralEvaluator(
                model_path=corrupted
            ),

            RuntimeError

        )

        print("Corrupted checkpoint rejection: PASSED")

        manifest = json.loads(
            DEFAULT_MANIFEST_PATH.read_text(
                encoding="utf-8"
            )
        )

        manifest["cp_scale"] = 999.0

        invalid_manifest = (
            folder / "invalid_manifest.json"
        )

        invalid_manifest.write_text(
            json.dumps(manifest),
            encoding="utf-8"
        )

        expect_error(

            lambda: NeuralEvaluator(
                manifest_path=invalid_manifest
            ),

            RuntimeError

        )

        print("Metadata mismatch rejection: PASSED")

    hash_after = hashlib.sha256(
        DEFAULT_MODEL_PATH.read_bytes()
    ).hexdigest()

    assert hash_before == hash_after

    print("Original checkpoint integrity: PASSED")

    print("\nModel weights: UNCHANGED")

    print("Dataset access: NOT REQUIRED")

    print("Training: NOT PERFORMED")

    print("\nALL NEURAL INFERENCE TESTS PASSED")


if __name__ == "__main__":

    main()
