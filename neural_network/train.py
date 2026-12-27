
import argparse
import json
import math
import re
import time

from pathlib import Path

import torch

from neural_network.board_encoder import (
    ENCODER_VERSION
)

from neural_network.model import (
    CookieNet,
    MODEL_VERSION
)

from neural_network.dataset import (
    DEFAULT_REPORT,
    DEFAULT_BATCH_SIZE,
    DEFAULT_SEED,
    load_datasets,
    create_dataloaders,
    read_json,
    file_checksum
)

from neural_network.training_utils import (
    CP_SCALE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    MAX_GRAD_NORM,
    TRAINING_UTILS_VERSION,
    normalize_scores,
    loss_components,
    create_optimizer,
    clip_gradients
)


TRAINER_VERSION = 1

from cookie_paths import MODELS_ROOT

MODELS_DIRECTORY = MODELS_ROOT

MAX_EPOCHS = 100

EARLY_STOPPING_PATIENCE = 15

SCHEDULER_PATIENCE = 5

SCHEDULER_FACTOR = 0.5

MIN_LEARNING_RATE = 0.000001


def initialize_random_seed(seed):

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)


def atomic_save(data, path):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(data, temporary)

    temporary.replace(path)


def write_json(data, path):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def copy_model_weights(model):

    return {

        name: tensor.detach().cpu().clone()

        for name, tensor
        in model.state_dict().items()

    }


def train_epoch(
    model,
    loader,
    optimizer,
    device,
    depth_weighted=False
):

    model.train()

    total_numerator = 0.0
    total_denominator = 0.0
    processed = 0

    for positions, scores, depths in loader:

        positions = positions.to(
            device,
            non_blocking=True
        )

        scores = scores.to(
            device,
            non_blocking=True
        )

        depths = depths.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        predictions = model(positions)

        numerator, denominator = loss_components(

            predictions,

            scores,

            depths,

            depth_weighted=depth_weighted

        )

        loss = numerator / denominator

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                "Non-finite training loss"
            )

        loss.backward()

        clip_gradients(model)

        optimizer.step()

        total_numerator += numerator.detach().item()

        total_denominator += denominator.item()

        processed += positions.shape[0]

    if processed != len(loader.dataset):

        raise RuntimeError(
            "Training sample count mismatch"
        )

    epoch_loss = (
        total_numerator
        / total_denominator
    )

    return epoch_loss


@torch.inference_mode()
def evaluate(model, loader, device):

    model.eval()

    squared_error = 0.0
    absolute_error = 0.0
    zero_error = 0.0

    processed = 0

    for positions, scores, depths in loader:

        positions = positions.to(
            device,
            non_blocking=True
        )

        scores = scores.to(
            device,
            non_blocking=True
        )

        targets = normalize_scores(scores)

        predictions = model(positions)

        if not torch.isfinite(predictions).all().item():

            raise RuntimeError(
                "Non-finite validation prediction"
            )

        errors = predictions - targets

        squared_error += (
            errors.square().sum().item()
        )

        absolute_error += (
            errors.abs().sum().item()
        )

        zero_error += (
            targets.square().sum().item()
        )

        processed += positions.shape[0]

    if processed != len(loader.dataset):

        raise RuntimeError(
            "Validation sample count mismatch"
        )

    mse = squared_error / processed

    return {

        "mse": mse,

        "rmse": math.sqrt(mse),

        "mae": absolute_error / processed,

        "zero_baseline_mse": (
            zero_error / processed
        ),

        "samples": processed

    }


def save_checkpoint(

    path,
    config,
    model,
    optimizer,
    scheduler,
    train_loader,
    epoch,
    best_epoch,
    best_loss,
    best_weights,
    stale_epochs,
    baseline,
    history

):

    checkpoint = {

        "config": config,

        "epoch": epoch,

        "model_state": model.state_dict(),

        "optimizer_state": optimizer.state_dict(),

        "scheduler_state": scheduler.state_dict(),

        "best_epoch": best_epoch,

        "best_loss": best_loss,

        "best_weights": best_weights,

        "stale_epochs": stale_epochs,

        "baseline": baseline,

        "history": history,

        "cpu_rng_state": torch.get_rng_state(),

        "cuda_rng_state": torch.cuda.get_rng_state(),

        "loader_rng_state": (
            train_loader.generator.get_state()
        )

    }

    atomic_save(checkpoint, path)


def run_training(args):

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is unavailable"
        )

    if args.epochs < 1:

        raise ValueError(
            "Epoch count must be positive"
        )

    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]*",
        args.run
    ):

        raise ValueError(
            "Invalid run name"
        )

    device = torch.device("cuda:0")

    initialize_random_seed(DEFAULT_SEED)

    report_path = Path(args.report).resolve()

    report = read_json(report_path)

    manifest_path = Path(report["manifest"])

    config = {

        "trainer_version": TRAINER_VERSION,

        "model_version": MODEL_VERSION,

        "encoder_version": ENCODER_VERSION,

        "training_utils_version": TRAINING_UTILS_VERSION,

        "teacher_version": report["teacher_version"],

        "report": str(report_path),

        "manifest_sha256": file_checksum(
            manifest_path
        ),

        "report_sha256": file_checksum(
            report_path
        ),

        "torch_version": str(torch.__version__),

        "epochs": args.epochs,

        "batch_size": DEFAULT_BATCH_SIZE,

        "seed": DEFAULT_SEED,

        "cp_scale": CP_SCALE,

        "learning_rate": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "max_grad_norm": MAX_GRAD_NORM,

        "depth_weighted": args.depth_weighted,

        "early_stopping_patience": (
            EARLY_STOPPING_PATIENCE
        ),

        "scheduler_patience": SCHEDULER_PATIENCE,

        "scheduler_factor": SCHEDULER_FACTOR,

        "min_learning_rate": MIN_LEARNING_RATE

    }

    run_directory = (
        MODELS_DIRECTORY / args.run
    )

    latest_path = (
        run_directory / "latest.pt"
    )

    best_path = (
        run_directory / "best_model.pt"
    )

    history_path = (
        run_directory / "history.json"
    )

    if args.resume:

        if not latest_path.is_file():

            raise RuntimeError(
                "No checkpoint available to resume"
            )

    elif (
        run_directory.exists()
        and any(run_directory.iterdir())
    ):

        raise RuntimeError(
            "Run already exists. Use --resume "
            "or choose a different run name."
        )

    run_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("COOKIE ENGINE NEURAL TRAINING")
    print("=" * 60)

    print("GPU:", torch.cuda.get_device_name(0))

    print("PyTorch:", torch.__version__)

    print("Device:", device)

    print("Run directory:", run_directory)

    print("Maximum epochs:", args.epochs)

    print("Batch size:", DEFAULT_BATCH_SIZE)

    print("Learning rate:", LEARNING_RATE)

    print("Depth weighted:", args.depth_weighted)

    training, validation = load_datasets(
        report_path
    )

    train_loader, validation_loader = (
        create_dataloaders(

            training,

            validation,

            batch_size=DEFAULT_BATCH_SIZE,

            seed=DEFAULT_SEED,

            device=device

        )
    )

    model = CookieNet().to(device)

    optimizer = create_optimizer(model)

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(

            optimizer,

            mode="min",

            factor=SCHEDULER_FACTOR,

            patience=SCHEDULER_PATIENCE,

            threshold=0.0,

            threshold_mode="abs",

            min_lr=MIN_LEARNING_RATE

        )
    )

    if args.resume:

        checkpoint = torch.load(

            latest_path,

            map_location="cpu",

            weights_only=True

        )

        if checkpoint["config"] != config:

            raise RuntimeError(
                "Checkpoint configuration mismatch"
            )

        model.load_state_dict(
            checkpoint["model_state"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state"]
        )

        completed_epoch = checkpoint["epoch"]

        best_epoch = checkpoint["best_epoch"]

        best_loss = checkpoint["best_loss"]

        best_weights = checkpoint["best_weights"]

        stale_epochs = checkpoint["stale_epochs"]

        baseline = checkpoint["baseline"]

        history = checkpoint["history"]

        torch.set_rng_state(
            checkpoint["cpu_rng_state"]
        )

        torch.cuda.set_rng_state(
            checkpoint["cuda_rng_state"]
        )

        train_loader.generator.set_state(
            checkpoint["loader_rng_state"]
        )

        print(
            "\nResuming from epoch:",
            completed_epoch + 1
        )

    else:

        completed_epoch = 0

        stale_epochs = 0

        history = []

        baseline = evaluate(

            model,

            validation_loader,

            device

        )

        best_epoch = 0

        best_loss = baseline["mse"]

        best_weights = copy_model_weights(
            model
        )

        print("\nINITIAL VALIDATION BASELINE")

        print(
            "Untrained model MSE:",
            round(baseline["mse"], 6)
        )

        print(
            "Zero prediction MSE:",
            round(
                baseline["zero_baseline_mse"],
                6
            )
        )

        print(
            "Trainable parameters:",
            model.count_parameters()
        )

        write_json(

            config,

            run_directory / "config.json"

        )

        save_checkpoint(

            latest_path,
            config,
            model,
            optimizer,
            scheduler,
            train_loader,
            0,
            best_epoch,
            best_loss,
            best_weights,
            stale_epochs,
            baseline,
            history

        )

    print("\nTRAINING STARTED\n")

    start_time = time.perf_counter()

    for epoch in range(
        completed_epoch + 1,
        args.epochs + 1
    ):

        if stale_epochs >= EARLY_STOPPING_PATIENCE:

            break

        torch.cuda.reset_peak_memory_stats(device)

        torch.cuda.synchronize()

        epoch_start = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        training_loss = train_epoch(

            model,

            train_loader,

            optimizer,

            device,

            depth_weighted=args.depth_weighted

        )

        validation_metrics = evaluate(

            model,

            validation_loader,

            device

        )

        validation_loss = validation_metrics["mse"]

        scheduler.step(validation_loss)

        improved = validation_loss < best_loss

        if improved:

            best_loss = validation_loss

            best_epoch = epoch

            best_weights = copy_model_weights(
                model
            )

            stale_epochs = 0

        else:

            stale_epochs += 1

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter() - epoch_start
        )

        gpu_memory = (
            torch.cuda.max_memory_allocated(device)
            / 1024**2
        )

        record = {

            "epoch": epoch,

            "train_loss": training_loss,

            "validation_loss": validation_loss,

            "validation_mae": validation_metrics["mae"],

            "validation_rmse": validation_metrics["rmse"],

            "learning_rate": current_lr,

            "next_learning_rate": (
                optimizer.param_groups[0]["lr"]
            ),

            "epoch_seconds": elapsed,

            "peak_gpu_memory_mib": gpu_memory,

            "best_validation_loss": best_loss,

            "stale_epochs": stale_epochs

        }

        history.append(record)

        save_checkpoint(

            latest_path,
            config,
            model,
            optimizer,
            scheduler,
            train_loader,
            epoch,
            best_epoch,
            best_loss,
            best_weights,
            stale_epochs,
            baseline,
            history

        )

        write_json(

            {

                "config": config,

                "baseline": baseline,

                "history": history

            },

            history_path

        )

        completed_epoch = epoch

        marker = " | BEST" if improved else ""

        print(

            f"Epoch {epoch:03d}/{args.epochs} | "

            f"Train: {training_loss:.6f} | "

            f"Val: {validation_loss:.6f} | "

            f"MAE: {validation_metrics['mae']:.6f} | "

            f"LR: {current_lr:.7f} | "

            f"Time: {elapsed:.2f}s | "

            f"VRAM: {gpu_memory:.1f} MiB"

            f"{marker}",

            flush=True

        )

        if stale_epochs >= EARLY_STOPPING_PATIENCE:

            print(
                "\nEARLY STOPPING TRIGGERED"
            )

            break

    # Restore the best validation model.

    model.load_state_dict(best_weights)

    final_metrics = evaluate(

        model,

        validation_loader,

        device

    )

    atomic_save(

        {

            "config": config,

            "model_state": best_weights,

            "best_epoch": best_epoch,

            "validation_metrics": final_metrics

        },

        best_path

    )

    write_json(

        {

            "config": config,

            "baseline": baseline,

            "history": history

        },

        history_path

    )

    improvement = (

        100.0

        * (

            baseline["mse"] - final_metrics["mse"]

        )

        / max(baseline["mse"], 1e-12)

    )

    total_epoch_seconds = sum(

        record["epoch_seconds"]

        for record in history

    )

    summary = {

        "completed_epochs": completed_epoch,

        "best_epoch": best_epoch,

        "initial_validation_mse": baseline["mse"],

        "zero_baseline_mse": (
            baseline["zero_baseline_mse"]
        ),

        "best_validation_mse": final_metrics["mse"],

        "best_validation_mae": final_metrics["mae"],

        "best_validation_rmse": final_metrics["rmse"],

        "validation_improvement_percent": improvement,

        "total_epoch_seconds": total_epoch_seconds,

        "invocation_training_seconds": (
            time.perf_counter() - start_time
        ),

        "optimizer_updates": (
            completed_epoch * len(train_loader)
        ),

        "best_model": str(best_path),

        "history": str(history_path),

        "test_dataset_used": False,

        "trained_checkpoint_selected": (
            best_epoch > 0
        )

    }

    write_json(

        summary,

        run_directory / "summary.json"

    )

    print("\n" + "=" * 60)

    print("FINAL TRAINING REPORT")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    if best_epoch == 0:

        print(
            "\nWARNING: No trained epoch improved "
            "upon the untrained baseline."
        )

    print("\nTest dataset: RESERVED")

    print("Original datasets: UNCHANGED")

    print("Best model saved:", best_path)

    print("\nNEURAL TRAINING COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--run",

        default="cookie_net_v1"

    )

    parser.add_argument(

        "--epochs",

        type=int,

        default=MAX_EPOCHS

    )

    parser.add_argument(

        "--report",

        type=Path,

        default=DEFAULT_REPORT

    )

    parser.add_argument(

        "--depth-weighted",

        action="store_true"

    )

    parser.add_argument(

        "--resume",

        action="store_true"

    )

    args = parser.parse_args()

    try:

        run_training(args)

    except KeyboardInterrupt:

        print(
            "\nTRAINING INTERRUPTED"
        )

        print(
            "The last successfully saved "
            "epoch checkpoint is preserved."
        )

        print(
            "Use the same command with "
            "--resume to continue."
        )

        raise SystemExit(130)
