
import math
import time
import json
import statistics

from pathlib import Path
from itertools import combinations

import chess
import torch

from neural_network.board_encoder import (
    ENCODER_VERSION,
    encode_board
)

from neural_network.model import (
    CookieNet,
    MODEL_VERSION
)

from neural_network.dataset import (
    CookieDataset,
    DEFAULT_REPORT,
    read_json,
    file_checksum
)

from neural_network.training_utils import (
    CP_SCALE,
    normalize_scores
)

from neural_network.validation_analysis import (
    collect_predictions,
    calculate_metrics,
    print_metrics
)

from neural_network.train import (
    MODELS_DIRECTORY,
    write_json
)


SELECTED_RUN = "cookie_net_v1"

EXPECTED_TEST_SAMPLES = 1248

EXPECTED_TEST_GAMES = 20


def load_test_dataset(report_path):

    report = read_json(report_path)

    manifest_path = Path(
        report["manifest"]
    )

    manifest = read_json(
        manifest_path
    )

    splits = manifest["splits"]

    game_sets = {

        name: set(details["game_ids"])

        for name, details in splits.items()

    }

    for first, second in combinations(
        game_sets, 2
    ):

        assert not (
            game_sets[first]
            & game_sets[second]
        )

    details = splits["test"]

    dataset = CookieDataset(

        manifest_path.parent
        / details["file"],

        details

    )

    assert len(dataset) == (
        EXPECTED_TEST_SAMPLES
    )

    assert len(dataset.game_ids) == (
        EXPECTED_TEST_GAMES
    )

    print("\nTest game separation: PASSED")

    print("Test dataset checksum: PASSED")

    print("Test sample count: PASSED")

    return dataset, report, manifest_path


def load_selected_model(
    model_path,
    report_path,
    report,
    manifest_path,
    device
):

    checkpoint = torch.load(

        model_path,

        map_location="cpu",

        weights_only=True

    )

    config = checkpoint["config"]

    assert config["model_version"] == MODEL_VERSION

    assert config["encoder_version"] == ENCODER_VERSION

    assert config["cp_scale"] == CP_SCALE

    assert config["teacher_version"] == (
        report["teacher_version"]
    )

    assert config["report_sha256"] == (
        file_checksum(report_path)
    )

    assert config["manifest_sha256"] == (
        file_checksum(manifest_path)
    )

    assert config["depth_weighted"] is False

    assert checkpoint["best_epoch"] == 35

    model = CookieNet().to(device)

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.eval()

    print("\nSelected model:", SELECTED_RUN)

    print(
        "Best epoch:",
        checkpoint["best_epoch"]
    )

    print("Checkpoint compatibility: PASSED")

    print("Model loading: PASSED")

    return model, checkpoint


def compare_material_direction(data):

    scores = data["scores"]

    mask = scores.abs() > 100

    predictions = data["material"][mask]

    targets = scores[mask]

    correct = (

        torch.sign(predictions)

        == torch.sign(targets)

    )

    accuracy = (
        correct.float().mean().item()
        * 100
    )

    return accuracy


def analyse_test_groups(data):

    scores = data["scores"]

    depths = data["depths"]

    material = data["material"]

    groups = {

        "Depth 2": depths == 2,

        "Depth 3": depths == 3,

        "Depth 4": depths == 4,

        "Depth 5+": depths >= 5,

        "Strongly losing": scores < -500,

        "Losing": (
            (scores >= -500)
            & (scores < -100)
        ),

        "Balanced": scores.abs() <= 100,

        "Winning": (
            (scores > 100)
            & (scores <= 500)
        ),

        "Strongly winning": scores > 500,

        "Approximately equal material": (
            material.abs() <= 100
        ),

        "Unequal material": (
            material.abs() > 100
        )

    }

    results = {}

    print("\n" + "=" * 60)

    print("INDEPENDENT TEST SUBGROUP ANALYSIS")

    print("=" * 60)

    for name, mask in groups.items():

        metrics = calculate_metrics(
            data,
            mask
        )

        results[name] = metrics

        print_metrics(
            name,
            metrics
        )

    return results


def benchmark(
    function,
    repetitions,
    batch_size=1,
    synchronize=False
):

    # Warm up the computation.

    for _ in range(30):

        function()

    if synchronize:

        torch.cuda.synchronize()

    durations = []

    for _ in range(repetitions):

        start = time.perf_counter()

        function()

        if synchronize:

            torch.cuda.synchronize()

        elapsed = (
            time.perf_counter()
            - start
        )

        durations.append(elapsed)

    ordered = sorted(durations)

    median = statistics.median(
        durations
    )

    p95_index = (
        math.ceil(
            0.95 * len(ordered)
        ) - 1
    )

    return {

        "repetitions": repetitions,

        "batch_size": batch_size,

        "median_ms": median * 1000,

        "p95_ms": ordered[p95_index] * 1000,

        "positions_per_second": (

            repetitions * batch_size

            / sum(durations)

        )

    }


@torch.inference_mode()
def benchmark_inference(
    gpu_model,
    checkpoint
):

    print("\n" + "=" * 60)

    print("NEURAL INFERENCE BENCHMARK")

    print("=" * 60)

    cpu_model = CookieNet()

    cpu_model.load_state_dict(
        checkpoint["model_state"]
    )

    cpu_model.eval()

    board = chess.Board()

    for move in [
        "e4", "e5",
        "Nf3", "Nc6"
    ]:

        board.push_san(move)

    cpu_input = encode_board(
        board
    ).unsqueeze(0)

    gpu_input = cpu_input.to("cuda")

    cpu_batch = cpu_input.repeat(
        256, 1, 1, 1
    )

    gpu_batch = cpu_batch.to("cuda")

    cpu_prediction = cpu_model(
        cpu_input
    )

    gpu_prediction = gpu_model(
        gpu_input
    ).cpu()

    assert torch.allclose(

        cpu_prediction,

        gpu_prediction,

        atol=1e-4,

        rtol=1e-4

    )

    print("CPU/GPU consistency: PASSED")

    original_threads = (
        torch.get_num_threads()
    )

    try:

        # Single-thread CPU benchmark.
        # Useful for future search integration.

        torch.set_num_threads(1)

        results = {

            "cpu_single_forward": benchmark(

                lambda: cpu_model(cpu_input),

                repetitions=500

            ),

            "cpu_single_end_to_end": benchmark(

                lambda: cpu_model(
                    encode_board(board).unsqueeze(0)
                ).item(),

                repetitions=500

            ),

            "gpu_single_forward": benchmark(

                lambda: gpu_model(gpu_input),

                repetitions=500,

                synchronize=True

            ),

            "gpu_single_end_to_end": benchmark(

                lambda: gpu_model(
                    encode_board(board)
                    .unsqueeze(0)
                    .to("cuda")
                ).item(),

                repetitions=500,

                synchronize=True

            ),

            "cpu_batch_256": benchmark(

                lambda: cpu_model(cpu_batch),

                repetitions=100,

                batch_size=256

            ),

            "gpu_batch_256": benchmark(

                lambda: gpu_model(gpu_batch),

                repetitions=100,

                batch_size=256,

                synchronize=True

            )

        }

    finally:

        torch.set_num_threads(
            original_threads
        )

    for name, metrics in results.items():

        print("\n", name.upper())

        print(

            "Median latency:",

            f"{metrics['median_ms']:.4f} ms"

        )

        print(

            "P95 latency:",

            f"{metrics['p95_ms']:.4f} ms"

        )

        print(

            "Positions per second:",

            f"{metrics['positions_per_second']:.2f}"

        )

    return results


def main():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable"
        )

    device = torch.device("cuda:0")

    report_path = Path(
        DEFAULT_REPORT
    ).resolve()

    run_directory = (
        MODELS_DIRECTORY / SELECTED_RUN
    )

    model_path = (
        run_directory / "best_model.pt"
    )

    output_path = (
        run_directory / "test_evaluation.json"
    )

    model_hash_before = file_checksum(
        model_path
    )

    print("=" * 60)

    print("COOKIE ENGINE INDEPENDENT TEST EVALUATION")

    print("=" * 60)

    print("Device:", device)

    print("GPU:", torch.cuda.get_device_name(0))

    dataset, report, manifest_path = (
        load_test_dataset(report_path)
    )

    model, checkpoint = (
        load_selected_model(

            model_path,

            report_path,

            report,

            manifest_path,

            device

        )
    )

    start_time = time.perf_counter()

    data = collect_predictions(

        model,

        dataset,

        device

    )

    metrics = calculate_metrics(data)

    evaluation_seconds = (
        time.perf_counter()
        - start_time
    )

    print("\n" + "=" * 60)

    print("COMPLETE TEST DATASET RESULTS")

    print("=" * 60)

    print_metrics(
        "Independent test",
        metrics
    )

    material_accuracy = (
        compare_material_direction(data)
    )

    print(

        "Material direction accuracy:",

        f"{material_accuracy:.2f}%"

    )

    validation_mse = checkpoint[
        "validation_metrics"
    ]["mse"]

    test_mse = metrics["mse"]

    material_mse = metrics[
        "material_baseline_mse"
    ]

    zero_mse = metrics[
        "zero_baseline_mse"
    ]

    zero_improvement = (

        100

        * (zero_mse - test_mse)

        / zero_mse

    )

    material_improvement = (

        100

        * (material_mse - test_mse)

        / material_mse

    )

    print(

        "\nPrevious validation MSE:",

        f"{validation_mse:.6f}"

    )

    print(

        "Independent test MSE:",

        f"{test_mse:.6f}"

    )

    print(

        "Improvement over zero predictor:",

        f"{zero_improvement:.2f}%"

    )

    print(

        "Improvement over material:",

        f"{material_improvement:.2f}%"

    )

    groups = analyse_test_groups(
        data
    )

    speed = benchmark_inference(

        model,

        checkpoint

    )

    model_hash_after = file_checksum(
        model_path
    )

    assert model_hash_before == (
        model_hash_after
    )

    results = {

        "selected_model": SELECTED_RUN,

        "best_epoch": checkpoint["best_epoch"],

        "model_sha256": model_hash_before,

        "model_version": MODEL_VERSION,

        "encoder_version": ENCODER_VERSION,

        "teacher_version": report["teacher_version"],

        "test_samples": len(dataset),

        "test_games": len(dataset.game_ids),

        "validation_mse": validation_mse,

        "test_metrics": metrics,

        "material_direction_accuracy_percent": (
            material_accuracy
        ),

        "test_minus_validation_mse": (
            test_mse - validation_mse
        ),

        "improvement_over_zero_percent": (
            zero_improvement
        ),

        "improvement_over_material_percent": (
            material_improvement
        ),

        "beats_material_baseline": (
            test_mse < material_mse
        ),

        "evaluation_seconds": evaluation_seconds,

        "groups": groups,

        "inference_benchmark": speed,

        "model_weights_updated": False

    }

    write_json(
        results,
        output_path
    )

    print("\n" + "=" * 60)

    print("FINAL INDEPENDENT TEST REPORT")

    print("=" * 60)

    summary = {

        key: value

        for key, value in results.items()

        if key != "groups"

    }

    print(

        json.dumps(
            summary,
            indent=4
        )

    )

    print("\nModel checksum: UNCHANGED")

    print("Model weights: UNCHANGED")

    print("Original datasets: UNCHANGED")

    print("Report saved:", output_path)

    print("\nINDEPENDENT TEST EVALUATION COMPLETED")


if __name__ == "__main__":

    main()
