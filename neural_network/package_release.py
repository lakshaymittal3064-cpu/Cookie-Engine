
import json
import math
import platform
import shutil
import tempfile

from pathlib import Path

import torch

from neural_network.model import (
    CookieNet,
    MODEL_VERSION
)

from neural_network.board_encoder import (
    ENCODER_VERSION
)

from neural_network.dataset import (
    DEFAULT_REPORT,
    read_json,
    file_checksum
)

from neural_network.training_utils import CP_SCALE

from neural_network.train import MODELS_DIRECTORY


RELEASE_VERSION = "v0.13.0"

SELECTED_RUN = "cookie_net_v1"

EXPECTED_MODEL_HASH = (
    "18f1253bec3f928504c7883757e1a7cf6"
    "c8e7e8e9489f22d5eb17462d7a3bc9e"
)

RUNS = (
    "cookie_net_v1",
    "cookie_net_v1_weighted"
)

COMMON_FILES = (
    "config.json",
    "latest.pt",
    "best_model.pt",
    "history.json",
    "summary.json",
    "validation_analysis.json"
)

PROJECT_ROOT = (
    Path(__file__).resolve().parents[1]
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def verify_model(
    run_name,
    report_hash,
    manifest_hash
):

    directory = MODELS_DIRECTORY / run_name

    model_path = directory / "best_model.pt"

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    latest = torch.load(
        directory / "latest.pt",
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    require(
        config["model_version"] == MODEL_VERSION,
        "Model version mismatch"
    )

    require(
        config["encoder_version"] == ENCODER_VERSION,
        "Encoder version mismatch"
    )

    require(
        config["cp_scale"] == CP_SCALE,
        "Score normalization mismatch"
    )

    require(
        config["report_sha256"] == report_hash,
        "Dataset report mismatch"
    )

    require(
        config["manifest_sha256"] == manifest_hash,
        "Dataset manifest mismatch"
    )

    require(
        config == latest["config"],
        "Recovery configuration mismatch"
    )

    require(
        config == read_json(
            directory / "config.json"
        ),
        "Saved configuration mismatch"
    )

    require(
        checkpoint["best_epoch"] == latest["best_epoch"],
        "Best epoch mismatch"
    )

    weights = checkpoint["model_state"]

    recovery_weights = latest["best_weights"]

    require(
        weights.keys() == recovery_weights.keys(),
        "Recovery weight keys mismatch"
    )

    for name, tensor in weights.items():

        require(
            torch.isfinite(tensor).all().item(),
            f"Non-finite weights: {name}"
        )

        require(
            torch.equal(
                tensor,
                recovery_weights[name]
            ),
            f"Recovery weights mismatch: {name}"
        )

    model = CookieNet()

    model.load_state_dict(weights)

    model.eval()

    parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    analysis = read_json(
        directory / "validation_analysis.json"
    )

    summary = read_json(
        directory / "summary.json"
    )

    validation_mse = checkpoint[
        "validation_metrics"
    ]["mse"]

    require(
        math.isclose(
            validation_mse,
            analysis["validation"]["mse"],
            rel_tol=1e-4,
            abs_tol=1e-6
        ),
        "Validation metric mismatch"
    )

    require(
        summary["best_epoch"] == checkpoint["best_epoch"],
        "Training summary mismatch"
    )

    model_hash = file_checksum(model_path)

    metadata = {
        "run": run_name,
        "parameters": parameters,
        "best_epoch": checkpoint["best_epoch"],
        "completed_epochs": summary["completed_epochs"],
        "optimizer_updates": summary["optimizer_updates"],
        "depth_weighted": config["depth_weighted"],
        "training_mse": analysis["training"]["mse"],
        "validation_mse": validation_mse,
        "validation_direction_accuracy_percent": (
            analysis["validation"][
                "direction_accuracy_percent"
            ]
        ),
        "model_sha256": model_hash,
        "model_file": f"{run_name}/best_model.pt"
    }

    if run_name == SELECTED_RUN:

        require(
            model_hash == EXPECTED_MODEL_HASH,
            "Selected model checksum mismatch"
        )

        test = read_json(
            directory / "test_evaluation.json"
        )

        require(
            test["model_sha256"] == model_hash,
            "Test evaluation model mismatch"
        )

        require(
            test["test_samples"] == 1248,
            "Unexpected test sample count"
        )

        require(
            test["model_weights_updated"] is False,
            "Test modified model weights"
        )

        metadata["test_metrics"] = test["test_metrics"]

        metadata["beats_material_baseline"] = (
            test["beats_material_baseline"]
        )

    print(f"\n{run_name}: VERIFIED")

    print("Parameters:", parameters)

    print("Best epoch:", checkpoint["best_epoch"])

    print("Validation MSE:", validation_mse)

    print("SHA-256:", model_hash)

    return metadata


def collect_file_records(directory):

    records = {}

    for path in sorted(directory.rglob("*")):

        if path.is_file():

            relative = path.relative_to(
                directory
            ).as_posix()

            records[relative] = {
                "bytes": path.stat().st_size,
                "sha256": file_checksum(path)
            }

    return records


def verify_package(directory, manifest):

    for name, details in manifest["files"].items():

        path = directory / name

        require(
            path.is_file(),
            f"Missing release file: {name}"
        )

        require(
            path.stat().st_size == details["bytes"],
            f"Release file size mismatch: {name}"
        )

        require(
            file_checksum(path) == details["sha256"],
            f"Release checksum mismatch: {name}"
        )


def main():

    print("=" * 60)

    print("COOKIE ENGINE MODEL RELEASE MANAGER")

    print("=" * 60)

    report_path = Path(DEFAULT_REPORT).resolve()

    report = read_json(report_path)

    dataset_manifest_path = Path(
        report["manifest"]
    )

    dataset_manifest = read_json(
        dataset_manifest_path
    )

    report_hash = file_checksum(report_path)

    manifest_hash = file_checksum(
        dataset_manifest_path
    )

    dataset_hashes = {}

    for name, details in dataset_manifest["splits"].items():

        split_path = (
            dataset_manifest_path.parent
            / details["file"]
        )

        checksum = file_checksum(split_path)

        require(
            checksum == details["sha256"],
            f"Dataset checksum mismatch: {name}"
        )

        dataset_hashes[name] = checksum

        print(f"Dataset {name}: VERIFIED")

    models = {}

    for run in RUNS:

        models[run] = verify_model(
            run,
            report_hash,
            manifest_hash
        )

    require(
        models[SELECTED_RUN]["validation_mse"]
        <= models["cookie_net_v1_weighted"]["validation_mse"],
        "Selected model is not validation winner"
    )

    releases = MODELS_DIRECTORY / "releases"

    releases.mkdir(
        parents=True,
        exist_ok=True
    )

    destination = releases / RELEASE_VERSION

    repository_manifest = (
        PROJECT_ROOT
        / "neural_network"
        / "model_manifest.json"
    )

    with tempfile.TemporaryDirectory(
        dir=releases
    ) as temporary:

        staging = Path(temporary) / RELEASE_VERSION

        staging.mkdir()

        for run in RUNS:

            source = MODELS_DIRECTORY / run

            target = staging / run

            target.mkdir()

            files = list(COMMON_FILES)

            if run == SELECTED_RUN:

                files.append("test_evaluation.json")

            for filename in files:

                shutil.copy2(
                    source / filename,
                    target / filename
                )

        shutil.copy2(
            report_path,
            staging / "generation_report.json"
        )

        shutil.copy2(
            dataset_manifest_path,
            staging / "dataset_manifest.json"
        )

        shutil.copy2(
            PROJECT_ROOT / "requirements_neural.txt",
            staging / "requirements_neural.txt"
        )

        manifest = {
            "release": RELEASE_VERSION,
            "selected_model": SELECTED_RUN,
            "default_engine_evaluator": "classical",
            "model_version": MODEL_VERSION,
            "encoder_version": ENCODER_VERSION,
            "teacher_version": report["teacher_version"],
            "cp_scale": CP_SCALE,
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "cuda_runtime": torch.version.cuda,
            "dataset": {
                "training_positions": 8935,
                "validation_positions": 1432,
                "test_positions": 1248,
                "report_sha256": report_hash,
                "manifest_sha256": manifest_hash,
                "split_sha256": dataset_hashes
            },
            "models": models,
            "files": collect_file_records(staging)
        }

        manifest_text = json.dumps(
            manifest,
            indent=4,
            allow_nan=False
        ) + "\n"

        if repository_manifest.exists():

            require(
                read_json(repository_manifest) == manifest,
                "Existing repository manifest differs"
            )

        (staging / "model_manifest.json").write_text(
            manifest_text,
            encoding="utf-8"
        )

        verify_package(staging, manifest)

        if destination.exists():

            require(
                read_json(
                    destination / "model_manifest.json"
                ) == manifest,
                "Existing release package differs"
            )

            verify_package(destination, manifest)

            print("\nExisting release package: VERIFIED")

        else:

            staging.rename(destination)

            verify_package(destination, manifest)

        repository_manifest.write_text(
            manifest_text,
            encoding="utf-8"
        )

    total_bytes = sum(
        path.stat().st_size
        for path in destination.rglob("*")
        if path.is_file()
    )

    print("\n" + "=" * 60)

    print("FINAL RELEASE REPORT")

    print("=" * 60)

    print("Release:", RELEASE_VERSION)

    print("Selected model:", SELECTED_RUN)

    print("Models preserved:", len(RUNS))

    print("Files verified:", len(manifest["files"]))

    print(
        "Package size:",
        f"{total_bytes / 1024**2:.2f} MiB"
    )

    print("Release directory:", destination)

    print("Repository manifest:", repository_manifest)

    print("Original checkpoints: UNCHANGED")

    print("Original datasets: UNCHANGED")

    print("Classical evaluator: DEFAULT")

    print("\nMODEL RELEASE PACKAGE VERIFIED")


if __name__ == "__main__":

    main()
