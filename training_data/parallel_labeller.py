
import chess

import os
import json
import time
import argparse
import multiprocessing

from pathlib import Path
from datetime import datetime
from collections import Counter
from contextlib import closing
from itertools import islice

from training_data.engine_workers import (
    open_engine,
    parallel_jobs,
    validate_worker_count
)

from training_data.position_labeller import (
    extract_positions,
    label_position,
    LABEL_TIME,
    MIN_DEPTH
)

from training_data.schema import (
    sample_to_json,
    TEACHER_VERSION
)

from training_data.storage_config import (
    SELF_PLAY_DIRECTORY,
    LABELLED_DIRECTORY
)


DEFAULT_PGN = (
    SELF_PLAY_DIRECTORY
    / "parallel_self_play_20261226_231604_342917.pgn"
)

DEFAULT_WORKERS = 4

DEFAULT_BATCH_SIZE = 8


def generate_batches(positions, batch_size):

    batch = []

    for board, game_id in positions:

        batch.append({

            "game_id": game_id,

            "ply": board.ply(),

            "fen": board.fen(),

            "moves": [
                move.uci()
                for move in board.move_stack
            ]

        })

        if len(batch) == batch_size:

            yield batch

            batch = []

    if batch:

        yield batch


def label_batch_worker(job):

    batch_id, batch = job

    worker_pid = os.getpid()

    samples = []

    skipped = Counter()

    start_time = time.perf_counter()

    # Reuse one Cookie instance
    # across the entire batch.

    with open_engine() as engine:

        for position in batch:

            board = chess.Board()

            # Reconstruct complete move history.

            for move in position["moves"]:

                board.push_uci(move)

            if board.fen() != position["fen"]:

                raise RuntimeError(
                    "Worker FEN reconstruction mismatch"
                )

            if board.ply() != position["ply"]:

                raise RuntimeError(
                    "Worker ply mismatch"
                )

            sample, reason = label_position(
                engine=engine,
                board=board,
                game_id=position["game_id"]
            )

            if sample is None:

                skipped[reason] += 1

            else:

                if (
                    sample["game_id"]
                    != position["game_id"]
                    or sample["ply"]
                    != position["ply"]
                    or sample["fen"]
                    != position["fen"]
                ):

                    raise RuntimeError(
                        "Sample identity mismatch"
                    )

                samples.append(sample)

    processed = len(batch)

    if processed != (
        len(samples) + sum(skipped.values())
    ):

        raise RuntimeError(
            "Batch accounting mismatch"
        )

    return {

        "batch_id": batch_id,

        "worker_pid": worker_pid,

        "processed": processed,

        "samples": samples,

        "skipped": dict(skipped),

        "elapsed": (
            time.perf_counter() - start_time
        )

    }


def verify_saved_file(path, expected_records):

    saved_records = set()

    with path.open(
        encoding="utf-8"
    ) as input_file:

        for line in input_file:

            sample = json.loads(line)

            record = (
                sample["game_id"],
                sample["ply"]
            )

            if record in saved_records:

                raise RuntimeError(
                    "Duplicate saved record"
                )

            saved_records.add(record)

    if saved_records != expected_records:

        raise RuntimeError(
            "Saved record verification failed"
        )


def run_parallel_labelling(
    pgn_path,
    workers,
    batch_size,
    smoke_test,
    max_positions=None
):

    validate_worker_count(workers)

    if batch_size < 1:

        raise ValueError(
            "Batch size must be positive"
        )

    if not pgn_path.is_file():

        raise FileNotFoundError(
            f"PGN not found: {pgn_path}"
        )

    if pgn_path.suffix.lower() != ".pgn":

        raise ValueError(
            "Use a validated PGN file"
        )

    if (
        "smoke" in pgn_path.name.lower()
        and not smoke_test
    ):

        raise ValueError(
            "Smoke-test PGN cannot be used "
            "for full training data"
        )

    start_time = time.perf_counter()

    LABELLED_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    if smoke_test:

        prefix = "parallel_labels_smoke"

    elif max_positions is not None:

        prefix = "parallel_labels_benchmark"

    else:

        prefix = "parallel_labels"

    output_path = (
        LABELLED_DIRECTORY
        / f"{prefix}_{timestamp}.jsonl"
    )

    partial_path = output_path.with_suffix(
        ".jsonl.part"
    )

    positions = extract_positions(
        pgn_path,
        smoke_test
    )

    if max_positions is not None:

        positions = islice(
            positions,
            max_positions
        )

    scheduled = Counter()

    def jobs():

        batches = generate_batches(
            positions,
            batch_size
        )

        for batch_id, batch in enumerate(
            batches,
            start=1
        ):

            scheduled["batches"] += 1

            scheduled["positions"] += len(batch)

            yield batch_id, batch

    print("=" * 60)

    print("COOKIE ENGINE PARALLEL LABELLER")

    print("=" * 60)

    print("Teacher version:", TEACHER_VERSION)

    print("Source PGN:", pgn_path)

    print("Selected workers:", workers)

    print("Batch size:", batch_size)

    print("Labelling time:", LABEL_TIME)

    print("Minimum depth:", MIN_DEPTH)

    print("Smoke test:", smoke_test)

    print("Position limit:", max_positions)

    print("Output file:", output_path)

    print("\nStarting parallel labelling...\n")

    processed = 0

    accepted = 0

    skipped = Counter()

    depths = Counter()

    colours = Counter()

    worker_positions = Counter()

    completed_batches = set()

    seen_records = set()

    score_sum = 0

    minimum_score = None

    maximum_score = None

    try:

        with partial_path.open(
            "x",
            encoding="utf-8"
        ) as output_file:

            with closing(
                parallel_jobs(
                    label_batch_worker,
                    jobs(),
                    workers=workers
                )
            ) as results:

                for result in results:

                    batch_id = result["batch_id"]

                    if batch_id in completed_batches:

                        raise RuntimeError(
                            "Duplicate completed batch"
                        )

                    samples = result["samples"]

                    batch_skipped = Counter(
                        result["skipped"]
                    )

                    if result["processed"] != (
                        len(samples)
                        + sum(batch_skipped.values())
                    ):

                        raise RuntimeError(
                            "Invalid batch totals"
                        )

                    for sample in samples:

                        record = (
                            sample["game_id"],
                            sample["ply"]
                        )

                        if record in seen_records:

                            raise RuntimeError(
                                "Duplicate training record"
                            )

                        seen_records.add(record)

                        output_file.write(
                            sample_to_json(sample)
                            + "\n"
                        )

                        depths[sample["depth"]] += 1

                        colours[
                            sample["side_to_move"]
                        ] += 1

                        score = sample["score_cp"]

                        score_sum += score

                        if (
                            minimum_score is None
                            or score < minimum_score
                        ):

                            minimum_score = score

                        if (
                            maximum_score is None
                            or score > maximum_score
                        ):

                            maximum_score = score

                    output_file.flush()

                    os.fsync(
                        output_file.fileno()
                    )

                    completed_batches.add(batch_id)

                    processed += result["processed"]

                    accepted += len(samples)

                    skipped.update(batch_skipped)

                    worker_positions[
                        result["worker_pid"]
                    ] += result["processed"]

                    print(
                        f"Batch {batch_id} completed | "
                        f"Worker {result['worker_pid']} | "
                        f"Processed: {processed} | "
                        f"Accepted: {accepted} | "
                        f"Skipped: {sum(skipped.values())}",
                        flush=True
                    )

        expected_batches = set(
            range(
                1,
                scheduled["batches"] + 1
            )
        )

        if completed_batches != expected_batches:

            raise RuntimeError(
                "Missing completed batches"
            )

        if processed != scheduled["positions"]:

            raise RuntimeError(
                "Position count mismatch"
            )

        if processed != (
            accepted + sum(skipped.values())
        ):

            raise RuntimeError(
                "Final accounting mismatch"
            )

        if accepted == 0:

            raise RuntimeError(
                "No accepted training samples"
            )

        if len(seen_records) != accepted:

            raise RuntimeError(
                "Training record count mismatch"
            )

        verify_saved_file(
            partial_path,
            seen_records
        )

        partial_path.rename(output_path)

    except KeyboardInterrupt:

        print("\nLABELLING INTERRUPTED")

        print(
            "Accepted samples in completed batches:",
            accepted
        )

        print("Partial file:", partial_path)

        raise SystemExit(130)

    except Exception:

        print("\nLABELLING FAILED")

        print("Partial file:", partial_path)

        raise

    elapsed = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 60)

    print("FINAL PARALLEL LABELLING STATISTICS")

    print("=" * 60)

    print("Configured workers:", workers)

    print(
        "Unique worker processes:",
        len(worker_positions)
    )

    print(
        "Completed batches:",
        len(completed_batches)
    )

    print("Processed positions:", processed)

    print("Accepted samples:", accepted)

    print("Skipped samples:", sum(skipped.values()))

    print(
        "Acceptance rate:",
        round(accepted / processed * 100, 2),
        "%"
    )

    print("\nSKIPPED SAMPLE REASONS")

    if skipped:

        for reason, count in skipped.most_common():

            print(f"{reason}: {count}")

    else:

        print("None")

    print("\nSEARCH DEPTH DISTRIBUTION")

    for depth, count in sorted(depths.items()):

        print(f"Depth {depth}: {count}")

    average_depth = sum(
        depth * count
        for depth, count in depths.items()
    ) / accepted

    print(
        "Average depth:",
        round(average_depth, 2)
    )

    print("\nCOLOUR DISTRIBUTION")

    print("White:", colours["white"])

    print("Black:", colours["black"])

    print("\nEVALUATION STATISTICS")

    print("Minimum score:", minimum_score)

    print("Maximum score:", maximum_score)

    print(
        "Average score:",
        round(score_sum / accepted, 2)
    )

    print("\nWORKER DISTRIBUTION")

    for pid, count in sorted(
        worker_positions.items()
    ):

        print(f"Worker {pid}: {count} positions")

    print("\nPERFORMANCE")

    print(
        "Total time:",
        round(elapsed, 2),
        "seconds"
    )

    print(
        "Processed positions per second:",
        round(processed / elapsed, 2)
    )

    print(
        "Accepted samples per second:",
        round(accepted / elapsed, 2)
    )

    print("\nBatch completion: PASSED")

    print("Position accounting: PASSED")

    print("Duplicate record protection: PASSED")

    print("Saved file verification: PASSED")

    print("Labels saved to:", output_path)

    print("\nPARALLEL LABELLING COMPLETED")


if __name__ == "__main__":

    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pgn",
        type=Path,
        default=DEFAULT_PGN
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE
    )

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    parser.add_argument(
        "--max-positions",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.batch_size < 1:

        parser.error(
            "Batch size must be positive"
        )

    if (
        args.max_positions is not None
        and args.max_positions < 1
    ):

        parser.error(
            "Position limit must be positive"
        )

    try:

        validate_worker_count(
            args.workers
        )

    except ValueError as error:

        parser.error(str(error))

    run_parallel_labelling(
        pgn_path=args.pgn,
        workers=args.workers,
        batch_size=args.batch_size,
        smoke_test=args.smoke,
        max_positions=args.max_positions
    )
