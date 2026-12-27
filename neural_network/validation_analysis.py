
import argparse
import math

from pathlib import Path

import torch

from torch.utils.data import DataLoader

from neural_network.model import (
    CookieNet,
    MODEL_VERSION
)

from neural_network.board_encoder import (
    ENCODER_VERSION
)

from neural_network.dataset import (
    DEFAULT_REPORT,
    DEFAULT_BATCH_SIZE,
    load_datasets,
    read_json,
    file_checksum
)

from neural_network.training_utils import (
    CP_SCALE,
    normalize_scores
)

from neural_network.train import (
    MODELS_DIRECTORY,
    write_json
)


MATERIAL_VALUES = [
    100, 320, 330, 500, 900, 0
]


@torch.inference_mode()
def collect_predictions(model, dataset, device):

    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=DEFAULT_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    predictions = []
    targets = []
    scores_list = []
    depths_list = []
    material_scores = []

    values = torch.tensor(
        MATERIAL_VALUES,
        dtype=torch.float32,
        device=device
    )

    for positions, scores, depths in loader:

        positions = positions.to(
            device,
            non_blocking=True
        )

        scores = scores.to(
            device,
            non_blocking=True
        )

        output = model(positions)

        if not torch.isfinite(output).all().item():

            raise RuntimeError(
                "Non-finite model prediction"
            )

        piece_counts = (
            positions[:, :12].sum(dim=(2, 3))
        )

        own_material = (
            piece_counts[:, :6] * values
        ).sum(dim=1)

        opponent_material = (
            piece_counts[:, 6:12] * values
        ).sum(dim=1)

        material_cp = (
            own_material - opponent_material
        )

        predictions.append(output.cpu())

        targets.append(
            normalize_scores(scores).cpu()
        )

        scores_list.append(scores.cpu())

        depths_list.append(depths.cpu())

        material_scores.append(
            material_cp.cpu()
        )

    data = {

        "predictions": torch.cat(predictions),

        "targets": torch.cat(targets),

        "scores": torch.cat(scores_list),

        "depths": torch.cat(depths_list),

        "material": torch.cat(material_scores)

    }

    assert len(data["predictions"]) == len(dataset)

    return data


def calculate_metrics(data, mask=None):

    if mask is None:

        mask = torch.ones_like(
            data["scores"],
            dtype=torch.bool
        )

    count = int(mask.sum().item())

    if count == 0:

        return {"samples": 0}

    predictions = data["predictions"][mask]

    targets = data["targets"][mask]

    scores = data["scores"][mask]

    material = data["material"][mask]

    errors = predictions - targets

    mse = errors.square().mean().item()

    material_predictions = normalize_scores(
        material
    )

    material_mse = (
        material_predictions - targets
    ).square().mean().item()

    decisive = scores.abs() > 100

    direction_accuracy = None

    if decisive.any().item():

        correct = (

            torch.sign(predictions[decisive])

            == torch.sign(scores[decisive])

        )

        direction_accuracy = (
            correct.float().mean().item() * 100
        )

    return {

        "samples": count,

        "mse": mse,

        "rmse": math.sqrt(mse),

        "mae": errors.abs().mean().item(),

        "zero_baseline_mse": (
            targets.square().mean().item()
        ),

        "material_baseline_mse": material_mse,

        "direction_accuracy_percent": (
            direction_accuracy
        ),

        "direction_samples": int(
            decisive.sum().item()
        )

    }


def print_metrics(name, metrics):

    print("\n" + name.upper())

    print("Samples:", metrics["samples"])

    if metrics["samples"] == 0:

        return

    print(
        "Neural MSE:",
        f"{metrics['mse']:.6f}"
    )

    print(
        "Neural MAE:",
        f"{metrics['mae']:.6f}"
    )

    print(
        "Neural RMSE:",
        f"{metrics['rmse']:.6f}"
    )

    print(
        "Zero baseline MSE:",
        f"{metrics['zero_baseline_mse']:.6f}"
    )

    print(
        "Material baseline MSE:",
        f"{metrics['material_baseline_mse']:.6f}"
    )

    accuracy = metrics[
        "direction_accuracy_percent"
    ]

    if accuracy is not None:

        print(
            "Direction accuracy:",
            f"{accuracy:.2f}%"
        )

        print(
            "Direction samples:",
            metrics["direction_samples"]
        )


def analyse_model(
    run_name,
    training,
    validation,
    report_path,
    device
):

    run_directory = (
        MODELS_DIRECTORY / run_name
    )

    model_path = (
        run_directory / "best_model.pt"
    )

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    report = read_json(report_path)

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
        file_checksum(
            Path(report["manifest"])
        )
    )

    assert checkpoint["best_epoch"] > 0

    model = CookieNet().to(device)

    model.load_state_dict(
        checkpoint["model_state"]
    )

    print("\n" + "=" * 60)

    print("ANALYSING MODEL:", run_name)

    print("=" * 60)

    print(
        "Best epoch:",
        checkpoint["best_epoch"]
    )

    print(
        "Depth weighted:",
        config["depth_weighted"]
    )

    print("Checkpoint compatibility: PASSED")

    train_data = collect_predictions(
        model,
        training,
        device
    )

    val_data = collect_predictions(
        model,
        validation,
        device
    )

    train_metrics = calculate_metrics(
        train_data
    )

    val_metrics = calculate_metrics(
        val_data
    )

    saved_mse = checkpoint[
        "validation_metrics"
    ]["mse"]

    assert math.isclose(

        val_metrics["mse"],

        saved_mse,

        rel_tol=1e-4,

        abs_tol=1e-6

    )

    print("Saved validation loss: VERIFIED")

    print_metrics(
        "Training dataset",
        train_metrics
    )

    print_metrics(
        "Validation dataset",
        val_metrics
    )

    gap = (
        val_metrics["mse"]
        - train_metrics["mse"]
    )

    print(
        "\nGeneralization gap:",
        f"{gap:.6f}"
    )

    depths = val_data["depths"]

    scores = val_data["scores"]

    material = val_data["material"]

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

    group_results = {}

    print("\nVALIDATION SUBGROUP ANALYSIS")

    for name, mask in groups.items():

        metrics = calculate_metrics(
            val_data,
            mask
        )

        group_results[name] = metrics

        print_metrics(name, metrics)

    results = {

        "run": run_name,

        "best_epoch": checkpoint["best_epoch"],

        "config": config,

        "training": train_metrics,

        "validation": val_metrics,

        "generalization_gap": gap,

        "groups": group_results,

        "test_dataset_used": False

    }

    output_path = (
        run_directory / "validation_analysis.json"
    )

    write_json(results, output_path)

    print("\nAnalysis saved:", output_path)

    return results


def main(args):

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable"
        )

    device = torch.device("cuda:0")

    training, validation = load_datasets(
        args.report
    )

    results = []

    for run_name in args.runs:

        results.append(

            analyse_model(

                run_name,

                training,

                validation,

                args.report,

                device

            )
        )

    # Confirm comparable training configurations.

    reference = dict(results[0]["config"])

    reference.pop("depth_weighted")

    for result in results[1:]:

        config = dict(result["config"])

        config.pop("depth_weighted")

        if config != reference:

            raise RuntimeError(
                "Training configurations differ"
            )

    ranked = sorted(

        results,

        key=lambda result: (
            result["validation"]["mse"]
        )

    )

    print("\n" + "=" * 60)

    print("FINAL MODEL COMPARISON")

    print("=" * 60)

    for result in ranked:

        print(

            result["run"],

            "| Best epoch:", result["best_epoch"],

            "| Train MSE:",

            f"{result['training']['mse']:.6f}",

            "| Val MSE:",

            f"{result['validation']['mse']:.6f}"

        )

    print(

        "\nLowest validation MSE:",

        ranked[0]["run"]

    )

    print("Original model weights: UNCHANGED")

    print("Test dataset: RESERVED")

    print("\nVALIDATION ANALYSIS COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--runs",

        nargs="+",

        default=["cookie_net_v1"]

    )

    parser.add_argument(

        "--report",

        type=Path,

        default=DEFAULT_REPORT

    )

    args = parser.parse_args()

    main(args)
