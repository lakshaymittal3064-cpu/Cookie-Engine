
import hashlib
import json
import math
import random
import statistics
import time

import chess
import numpy as np
import torch

from neural_network.board_encoder import (
    encode_board
)

from neural_network.inference import (
    NeuralEvaluator,
    DEFAULT_MODEL_PATH
)

from neural_network.numpy_inference import (
    NumpyEvaluator
)

from neural_network.test_inference import (
    create_positions,
    expect_error
)


RANDOM_SEED = 42

RANDOM_POSITIONS = 128

ABS_TOLERANCE = 0.00002

REL_TOLERANCE = 0.0001


def generate_random_positions():

    rng = random.Random(RANDOM_SEED)

    board = chess.Board()

    positions = []

    while len(positions) < RANDOM_POSITIONS:

        if (
            board.is_game_over()
            or board.ply() >= 60
        ):

            board.reset()

        moves = list(board.legal_moves)

        board.push(
            rng.choice(moves)
        )

        positions.append(
            board.copy()
        )

    return positions


def benchmark(
    function,
    inputs,
    repetitions,
    batch_size=1
):

    # Warm-up before measurement.

    for index in range(30):

        function(
            inputs[index % len(inputs)]
        )

    durations = []

    for index in range(repetitions):

        item = inputs[
            index % len(inputs)
        ]

        start = time.perf_counter()

        function(item)

        elapsed = (
            time.perf_counter() - start
        )

        durations.append(elapsed)

    ordered = sorted(durations)

    p95_index = (
        math.ceil(0.95 * len(ordered)) - 1
    )

    return {

        "median_ms": (
            statistics.median(durations) * 1000
        ),

        "p95_ms": (
            ordered[p95_index] * 1000
        ),

        "positions_per_second": (

            repetitions * batch_size

            / sum(durations)

        )

    }


def print_benchmark(name, results):

    print("\n" + name.upper())

    print(

        "Median latency:",

        f"{results['median_ms']:.6f} ms"

    )

    print(

        "P95 latency:",

        f"{results['p95_ms']:.6f} ms"

    )

    print(

        "Positions per second:",

        f"{results['positions_per_second']:.2f}"

    )


@torch.inference_mode()
def main():

    # Single-threaded CPU comparison.

    torch.set_num_threads(1)

    print("=" * 60)

    print("COOKIE ENGINE NUMPY INFERENCE TESTS")

    print("=" * 60)

    print("NumPy version:", np.__version__)

    print("PyTorch threads:", torch.get_num_threads())

    hash_before = hashlib.sha256(
        DEFAULT_MODEL_PATH.read_bytes()
    ).hexdigest()

    reference = NeuralEvaluator()

    evaluator = NumpyEvaluator()

    metadata = evaluator.get_metadata()

    print("\nMODEL METADATA")

    print(json.dumps(metadata, indent=4))

    assert metadata["parameters"] == 332225

    assert metadata["best_epoch"] == 35

    assert metadata["sha256"] == hash_before

    print("\nModel loading: PASSED")

    expected_bytes = 332225 * 4

    assert evaluator.memory_bytes() == (
        expected_bytes
    )

    print("Parameter memory:", expected_bytes, "bytes")

    print("Parameter memory verification: PASSED")

    for weights, biases in evaluator._layers:

        assert weights.dtype == np.float32

        assert biases.dtype == np.float32

        assert not weights.flags.writeable

        assert not biases.flags.writeable

    print("Read-only parameter protection: PASSED")

    # Test exported weights are independent
    # of the original PyTorch model.

    baseline = reference.evaluate(
        chess.Board()
    )

    exported = reference.export_linear_parameters()

    exported[0][0].fill(0.0)

    assert reference.evaluate(
        chess.Board()
    ) == baseline

    print("Independent parameter export: PASSED")

    fixed_positions = create_positions()

    boards = list(
        fixed_positions.values()
    )

    boards.extend(
        generate_random_positions()
    )

    print("\nTotal evaluation positions:", len(boards))

    assert len(boards) == 135

    assert all(
        board.is_valid()
        for board in boards
    )

    print("Position validity: PASSED")

    reference_scores = []

    numpy_scores = []

    max_difference = 0.0

    print("\nFIXED POSITION COMPARISON")

    for index, board in enumerate(boards):

        fen_before = board.fen()

        moves_before = list(board.move_stack)

        expected = reference.evaluate(board)

        actual = evaluator.evaluate(board)

        assert isinstance(actual, float)

        assert math.isfinite(actual)

        assert -1.0 <= actual <= 1.0

        assert board.fen() == fen_before

        assert board.move_stack == moves_before

        assert math.isclose(

            actual,

            expected,

            abs_tol=ABS_TOLERANCE,

            rel_tol=REL_TOLERANCE

        ), (
            f"Prediction mismatch at position {index}: "
            f"{expected} vs {actual}"
        )

        difference = abs(
            actual - expected
        )

        max_difference = max(
            max_difference,
            difference
        )

        reference_scores.append(expected)

        numpy_scores.append(actual)

        if index < len(fixed_positions):

            name = list(
                fixed_positions.keys()
            )[index]

            print(

                f"{name:24s} | "

                f"Torch: {expected:+.7f} | "

                f"NumPy: {actual:+.7f} | "

                f"Diff: {difference:.9f}"

            )

    print("\nSingle-position prediction parity: PASSED")

    print("Board preservation: PASSED")

    print("Output range: PASSED")

    print(

        "Maximum single prediction difference:",

        f"{max_difference:.10f}"

    )

    mean_difference = float(

        np.mean(

            np.abs(

                np.array(reference_scores)

                - np.array(numpy_scores)

            )

        )

    )

    print(

        "Mean absolute prediction difference:",

        f"{mean_difference:.10f}"

    )

    # Batch prediction checks.

    reference_batch = np.array(
        reference.evaluate_batch(boards)
    )

    numpy_batch = np.array(
        evaluator.evaluate_batch(boards)
    )

    np.testing.assert_allclose(

        numpy_batch,

        reference_batch,

        atol=ABS_TOLERANCE,

        rtol=REL_TOLERANCE

    )

    np.testing.assert_allclose(

        numpy_batch,

        numpy_scores,

        atol=ABS_TOLERANCE,

        rtol=REL_TOLERANCE

    )

    batch_difference = float(

        np.max(

            np.abs(
                numpy_batch - reference_batch
            )

        )

    )

    print("Batch prediction parity: PASSED")

    print("Single/batch consistency: PASSED")

    print(

        "Maximum batch prediction difference:",

        f"{batch_difference:.10f}"

    )

    assert evaluator.evaluate_batch([]) == []

    print("Empty batch handling: PASSED")

    # Perspective symmetry.

    for board in boards:

        original = evaluator.evaluate(board)

        mirrored = evaluator.evaluate(
            board.mirror()
        )

        assert math.isclose(

            original,

            mirrored,

            abs_tol=ABS_TOLERANCE,

            rel_tol=REL_TOLERANCE

        )

    print("Perspective symmetry: PASSED")

    # Invalid input checks.

    expect_error(

        lambda: evaluator.evaluate(
            chess.Board.empty()
        ),

        ValueError

    )

    expect_error(

        lambda: evaluator.predict_encoded(
            np.zeros(1152, dtype=np.float32)
        ),

        ValueError

    )

    expect_error(

        lambda: evaluator.predict_encoded(
            np.full(
                (18, 8, 8),
                np.nan,
                dtype=np.float32
            )
        ),

        ValueError

    )

    print("Invalid input rejection: PASSED")

    # Prepare identical pre-encoded inputs.

    benchmark_boards = boards[:128]

    torch_inputs = [

        encode_board(board).unsqueeze(0)

        for board in benchmark_boards

    ]

    numpy_inputs = [

        tensor.squeeze(0).numpy()

        for tensor in torch_inputs

    ]

    torch_batch = torch.cat(
        torch_inputs,
        dim=0
    )

    numpy_batch_input = torch_batch.numpy()

    print("\n" + "=" * 60)

    print("CPU INFERENCE PERFORMANCE BENCHMARK")

    print("=" * 60)

    # Direct access to the reference model here
    # is only for isolated forward-pass testing.

    results = {

        "pytorch_forward": benchmark(

            lambda tensor: reference._model(
                tensor
            ).item(),

            torch_inputs,

            repetitions=1000

        ),

        "numpy_forward": benchmark(

            evaluator.predict_encoded,

            numpy_inputs,

            repetitions=1000

        ),

        "pytorch_end_to_end": benchmark(

            reference.evaluate,

            benchmark_boards,

            repetitions=500

        ),

        "numpy_end_to_end": benchmark(

            evaluator.evaluate,

            benchmark_boards,

            repetitions=500

        ),

        "pytorch_batch_128": benchmark(

            lambda tensor: reference._model(
                tensor
            ).numpy(),

            [torch_batch],

            repetitions=100,

            batch_size=128

        ),

        "numpy_batch_128": benchmark(

            evaluator.predict_encoded_batch,

            [numpy_batch_input],

            repetitions=100,

            batch_size=128

        )

    }

    for name, metrics in results.items():

        print_benchmark(
            name,
            metrics
        )

    forward_speedup = (

        results["numpy_forward"][
            "positions_per_second"
        ]

        / results["pytorch_forward"][
            "positions_per_second"
        ]

    )

    end_to_end_speedup = (

        results["numpy_end_to_end"][
            "positions_per_second"
        ]

        / results["pytorch_end_to_end"][
            "positions_per_second"
        ]

    )

    batch_speedup = (

        results["numpy_batch_128"][
            "positions_per_second"
        ]

        / results["pytorch_batch_128"][
            "positions_per_second"
        ]

    )

    hash_after = hashlib.sha256(
        DEFAULT_MODEL_PATH.read_bytes()
    ).hexdigest()

    assert hash_before == hash_after

    print("\nOriginal checkpoint integrity: PASSED")

    report = {

        "positions_tested": len(boards),

        "parameters": metadata["parameters"],

        "parameter_bytes": expected_bytes,

        "maximum_single_difference": max_difference,

        "mean_absolute_difference": mean_difference,

        "maximum_batch_difference": batch_difference,

        "forward_speedup": forward_speedup,

        "end_to_end_speedup": end_to_end_speedup,

        "batch_speedup": batch_speedup,

        "benchmarks": results,

        "model_weights_updated": False,

        "dataset_accessed": False

    }

    print("\n" + "=" * 60)

    print("FINAL NUMPY INFERENCE REPORT")

    print("=" * 60)

    print(json.dumps(report, indent=4))

    print("\nModel weights: UNCHANGED")

    print("Training: NOT PERFORMED")

    print("Dataset access: NOT REQUIRED")

    print("\nALL NUMPY INFERENCE TESTS PASSED")


if __name__ == "__main__":

    main()
