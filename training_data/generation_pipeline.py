
import os
import sys
import re
import json
import time
import argparse
import subprocess

from pathlib import Path
from datetime import datetime

from training_data.storage_config import (
    ENGINE_DIRECTORY,
    RESULTS_ROOT,
    DEFAULT_RESULTS_ROOT
)

from training_data.engine_workers import (
    validate_worker_count
)

from training_data.schema import (
    TEACHER_VERSION
)

from training_data.self_play import (
    MOVE_TIME,
    MAX_PLIES
)

from training_data.position_labeller import (
    LABEL_TIME,
    MIN_DEPTH
)


DEFAULT_TARGET = 10000

DEFAULT_GAMES_PER_BATCH = 20

DEFAULT_PLAY_WORKERS = 8

DEFAULT_LABEL_WORKERS = 4

DEFAULT_SEED = 1000

DEFAULT_MAX_BATCHES = 20


from cookie_paths import PILOT_DIRECTORY

PILOT_ROOT = PILOT_DIRECTORY


PILOT_PGNS = [

    PILOT_ROOT
    / "self_play"
    / "self_play_20261226_222411_594601.pgn",

    PILOT_ROOT
    / "self_play"
    / "parallel_self_play_20261226_231604_342917.pgn"

]


PILOT_LABELS = [

    PILOT_ROOT
    / "labelled_data"
    / "labels_20261226_223555_421415.jsonl",

    PILOT_ROOT
    / "labelled_data"
    / "parallel_labels_20261226_232144_473809.jsonl"

]


def write_json(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )

    temporary.replace(path)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def run_module(module, root, arguments):

    root.mkdir(
        parents=True,
        exist_ok=True
    )

    environment = os.environ.copy()

    environment["COOKIE_RESULTS_DIR"] = str(
        root.resolve()
    )

    command = [

        sys.executable,

        "-u",

        "-m",

        f"training_data.{module}",

        *[str(argument) for argument in arguments]

    ]

    print("\nRunning module:", module, flush=True)

    subprocess.run(

        command,

        cwd=str(ENGINE_DIRECTORY),

        env=environment,

        check=True

    )


def find_single(directory, pattern, required=False):

    files = sorted(

        path

        for path in directory.glob(pattern)

        if "smoke" not in path.name.lower()

        and "benchmark" not in path.name.lower()

    )

    if len(files) > 1:

        raise RuntimeError(
            f"Multiple completed outputs in {directory}"
        )

    if not files:

        if required:

            raise RuntimeError(
                f"No completed output: {pattern}"
            )

        return None

    return files[0]


def count_labels(path):

    count = 0

    with path.open(
        encoding="utf-8"
    ) as input_file:

        for line in input_file:

            if not line.strip():

                continue

            sample = json.loads(line)

            if sample["teacher_version"] != TEACHER_VERSION:

                raise RuntimeError(
                    "Unexpected teacher version"
                )

            count += 1

    if count == 0:

        raise RuntimeError(
            f"No labels found in {path}"
        )

    return count


def prepare_batch(run_root, index, args):

    batch_root = (

        run_root

        / "batches"

        / f"batch_{index:04d}"

    )

    batch_root.mkdir(
        parents=True,
        exist_ok=True
    )

    batch_seed = args.seed + index - 1

    print("\n" + "=" * 60)

    print("GENERATION BATCH:", index)

    print("Random seed:", batch_seed)

    print("Batch directory:", batch_root)

    print("=" * 60, flush=True)

    pgn = find_single(

        batch_root / "self_play",

        "parallel_self_play_*.pgn"

    )

    if pgn is None:

        run_module(

            "parallel_self_play",

            batch_root,

            [

                "--games",
                args.games_per_batch,

                "--workers",
                args.play_workers,

                "--seed",
                batch_seed

            ]

        )

        pgn = find_single(

            batch_root / "self_play",

            "parallel_self_play_*.pgn",

            required=True

        )

    else:

        print("Reusing completed PGN:", pgn)

    labels = find_single(

        batch_root / "labelled_data",

        "parallel_labels_*.jsonl"

    )

    if labels is None:

        run_module(

            "parallel_labeller",

            batch_root,

            [

                "--pgn",
                pgn,

                "--workers",
                args.label_workers,

                "--batch-size",
                8

            ]

        )

        labels = find_single(

            batch_root / "labelled_data",

            "parallel_labels_*.jsonl",

            required=True

        )

    else:

        print("Reusing completed labels:", labels)

    accepted = count_labels(labels)

    checkpoint = {

        "batch": index,

        "seed": batch_seed,

        "teacher_version": TEACHER_VERSION,

        "pgn": str(pgn.resolve()),

        "labels": str(labels.resolve()),

        "accepted": accepted

    }

    write_json(

        batch_root / "checkpoint.json",

        checkpoint

    )

    print("\nBATCH CHECKPOINT SAVED")

    print("Accepted labels:", accepted)

    return pgn, labels, accepted


def finalize_dataset(
    run_root,
    pgn_files,
    label_files
):

    print("\n" + "=" * 60)

    print("FINAL DATASET PROCESSING")

    print("=" * 60, flush=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    final_root = (

        run_root

        / "final"

        / f"dataset_{timestamp}"

    )

    database_directory = (
        final_root / "dataset_storage"
    )

    database_directory.mkdir(

        parents=True,

        exist_ok=False

    )

    database = (

        database_directory

        / "cookie_training.db"

    )

    # Import each completed JSONL file.

    for labels in label_files:

        run_module(

            "dataset_storage",

            final_root,

            [

                "--jsonl",
                labels,

                "--db",
                database

            ]

        )

    # Validate against every source PGN.

    run_module(

        "dataset_validator",

        final_root,

        [

            "--db",
            database,

            "--pgn",
            *pgn_files

        ]

    )

    validated = find_single(

        final_root / "validated_data",

        "validated_*.jsonl",

        required=True

    )

    # Create independent game-based splits.

    run_module(

        "dataset_splitter",

        final_root,

        [

            "--dataset",
            validated,

            "--seed",
            42

        ]

    )

    split_directory = find_single(

        final_root / "dataset_splits",

        "split_*",

        required=True

    )

    manifest_path = (

        split_directory / "manifest.json"

    )

    manifest = read_json(manifest_path)

    validated_count = count_labels(validated)

    split_total = sum(

        details["samples"]

        for details in manifest["splits"].values()

    )

    if split_total != validated_count:

        raise RuntimeError(
            "Final split sample count mismatch"
        )

    return {

        "database": str(database),

        "validated_dataset": str(validated),

        "validated_samples": validated_count,

        "split_directory": str(split_directory),

        "manifest": str(manifest_path),

        "splits": manifest["splits"]

    }


def run_pipeline(args):

    start_time = time.perf_counter()

    # Prevent accidental generation on C:.

    if (

        not os.environ.get("COOKIE_RESULTS_DIR")

        or RESULTS_ROOT == DEFAULT_RESULTS_ROOT

    ):

        raise RuntimeError(
            "External storage is not configured"
        )

    if not RESULTS_ROOT.is_dir():

        raise RuntimeError(
            "External storage directory unavailable"
        )

    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]*",
        args.run
    ):

        raise ValueError(
            "Invalid run name"
        )

    validate_worker_count(args.play_workers)

    validate_worker_count(args.label_workers)

    run_root = (

        RESULTS_ROOT

        / "generation_runs"

        / args.run

    )

    run_root.mkdir(

        parents=True,

        exist_ok=True

    )

    config = {

        "teacher_version": TEACHER_VERSION,

        "target": args.target,

        "games_per_batch": args.games_per_batch,

        "play_workers": args.play_workers,

        "label_workers": args.label_workers,

        "seed": args.seed,

        "move_time": MOVE_TIME,

        "label_time": LABEL_TIME,

        "minimum_depth": MIN_DEPTH,

        "maximum_plies": MAX_PLIES,

        "include_pilot": args.include_pilot

    }

    config_path = run_root / "config.json"

    completion_path = run_root / "completed.json"

    if config_path.exists():

        if read_json(config_path) != config:

            raise RuntimeError(
                "Run configuration changed. "
                "Use the original arguments "
                "or a new run name."
            )

    else:

        write_json(config_path, config)

    if completion_path.exists():

        print("This generation run is already complete.")

        print(
            json.dumps(
                read_json(completion_path),
                indent=4
            )
        )

        return

    pgn_files = []

    label_files = []

    pilot_count = 0

    if args.include_pilot:

        for path in PILOT_PGNS + PILOT_LABELS:

            if not path.is_file():

                raise FileNotFoundError(path)

        pgn_files.extend(PILOT_PGNS)

        label_files.extend(PILOT_LABELS)

        pilot_count = sum(

            count_labels(path)

            for path in PILOT_LABELS

        )

    print("=" * 60)

    print("COOKIE ENGINE GENERATION PIPELINE")

    print("=" * 60)

    print("Storage:", RESULTS_ROOT)

    print("Run directory:", run_root)

    print("New label target:", args.target)

    print("Games per batch:", args.games_per_batch)

    print("Self-play workers:", args.play_workers)

    print("Labelling workers:", args.label_workers)

    print("Existing pilot labels:", pilot_count)

    print("Teacher:", TEACHER_VERSION)

    total_accepted = 0

    completed_batches = 0

    try:

        for index in range(
            1,
            args.max_batches + 1
        ):

            pgn, labels, accepted = prepare_batch(

                run_root,

                index,

                args

            )

            pgn_files.append(pgn)

            label_files.append(labels)

            total_accepted += accepted

            completed_batches += 1

            print("\n" + "=" * 60)

            print("GENERATION PROGRESS")

            print("=" * 60)

            print(
                "Completed batches:",
                completed_batches
            )

            print(
                "New accepted labels:",
                total_accepted
            )

            print(
                "Target:",
                args.target
            )

            print(
                "Progress:",
                round(
                    total_accepted
                    / args.target
                    * 100,
                    2
                ),
                "%"
            )

            if total_accepted >= args.target:

                break

        if total_accepted < args.target:

            print("\nMaximum batch limit reached.")

            print("Completed batches are preserved.")

            print(
                "Resume using a larger --max-batches value."
            )

            raise SystemExit(2)

        final_report = finalize_dataset(

            run_root,

            pgn_files,

            label_files

        )

        elapsed = (
            time.perf_counter() - start_time
        )

        report = {

            "teacher_version": TEACHER_VERSION,

            "completed_batches": completed_batches,

            "new_accepted_labels": total_accepted,

            "pilot_labels": pilot_count,

            "total_raw_labels":
                total_accepted + pilot_count,

            "invocation_seconds": round(elapsed, 2),

            **final_report

        }

        write_json(
            completion_path,
            report
        )

        print("\n" + "=" * 60)

        print("FINAL GENERATION REPORT")

        print("=" * 60)

        print(
            json.dumps(
                report,
                indent=4
            )
        )

        print("\nOriginal pilot datasets: UNCHANGED")

        print("Dataset validation: PASSED")

        print("Dataset splitting: PASSED")

        print("Completion report:", completion_path)

        print("\nGENERATION PIPELINE COMPLETED")

    except KeyboardInterrupt:

        print("\nGENERATION INTERRUPTED")

        print("Completed batch files are preserved.")

        print("Resume using the same command.")

        raise SystemExit(130)

    except subprocess.CalledProcessError as error:

        print("\nA PIPELINE MODULE FAILED")

        print("Exit code:", error.returncode)

        print("Completed batch files are preserved.")

        raise


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run",
        required=True
    )

    parser.add_argument(
        "--target",
        type=int,
        default=DEFAULT_TARGET
    )

    parser.add_argument(
        "--games-per-batch",
        type=int,
        default=DEFAULT_GAMES_PER_BATCH
    )

    parser.add_argument(
        "--play-workers",
        type=int,
        default=DEFAULT_PLAY_WORKERS
    )

    parser.add_argument(
        "--label-workers",
        type=int,
        default=DEFAULT_LABEL_WORKERS
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=DEFAULT_MAX_BATCHES
    )

    parser.add_argument(
        "--include-pilot",
        action="store_true"
    )

    args = parser.parse_args()

    if min(

        args.target,

        args.games_per_batch,

        args.max_batches

    ) < 1:

        parser.error(
            "Target, games and batch limit "
            "must be positive."
        )

    run_pipeline(args)
