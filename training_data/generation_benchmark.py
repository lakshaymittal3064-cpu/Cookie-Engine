
import json
import time
import uuid
import argparse
import multiprocessing

from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter

from training_data.engine_workers import (
    parallel_jobs,
    validate_worker_count
)

from training_data.position_generator import (
    generate_opening_seeds
)

from training_data.position_labeller import (
    extract_positions,
    LABEL_TIME,
    MIN_DEPTH
)

from training_data.parallel_self_play import (
    self_play_worker
)

from training_data.parallel_labeller import (
    label_batch_worker,
    generate_batches,
    DEFAULT_PGN
)

from training_data.storage_config import (
    RESULTS_ROOT
)


WORKER_CONFIGURATIONS = [1, 2, 4, 8]

SELF_PLAY_GAMES = 16

SELF_PLAY_MAX_PLIES = 8

POSITIONS_PER_GAME = 8

BATCH_SIZE = 4

RANDOM_SEED = 42

TARGET_LABELS = 100000


BENCHMARK_DIRECTORY = (
    RESULTS_ROOT / "benchmarks"
)


def prepare_benchmark_positions(pgn_path):

    grouped = defaultdict(list)

    for board, game_id in extract_positions(
        pgn_path,
        False
    ):

        grouped[game_id].append(board)

    if len(grouped) < 3:

        raise RuntimeError(
            "Insufficient source game diversity"
        )

    selected = []

    for game_id in sorted(grouped):

        boards = grouped[game_id]

        count = min(
            POSITIONS_PER_GAME,
            len(boards)
        )

        # Select evenly spaced positions
        # throughout each source game.

        if count == 1:

            indices = [0]

        else:

            indices = [

                i * (len(boards) - 1)
                // (count - 1)

                for i in range(count)

            ]

        for index in indices:

            selected.append(
                (boards[index], game_id)
            )

    batches = list(
        generate_batches(
            selected,
            BATCH_SIZE
        )
    )

    jobs = list(
        enumerate(batches, start=1)
    )

    return jobs, len(selected), len(grouped)


def benchmark_self_play(workers, opening_seeds):

    run_id = uuid.uuid4().hex

    jobs = []

    for index, opening_seed in enumerate(
        opening_seeds,
        start=1
    ):

        jobs.append((

            index,

            f"benchmark_{run_id}_{index}",

            opening_seed.opening,

            [
                move.uci()
                for move in
                opening_seed.board.move_stack
            ],

            SELF_PLAY_MAX_PLIES,

            RANDOM_SEED,

            workers

        ))

    start_time = time.perf_counter()

    results = list(
        parallel_jobs(
            self_play_worker,
            jobs,
            workers=workers
        )
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    expected_ids = {
        job[1] for job in jobs
    }

    returned_ids = {
        result["game_id"]
        for result in results
    }

    if (
        len(results) != len(jobs)
        or returned_ids != expected_ids
    ):

        raise RuntimeError(
            "Self-play benchmark accounting failed"
        )

    positions = sum(
        result["plies"]
        for result in results
    )

    if positions <= 0:

        raise RuntimeError(
            "No self-play positions generated"
        )

    return {

        "games": len(results),

        "positions": positions,

        "seconds": elapsed,

        "positions_per_second": (
            positions / elapsed
        ),

        "worker_processes": len({

            result["worker_pid"]
            for result in results

        })

    }


def benchmark_labelling(
    workers,
    jobs,
    expected_positions
):

    start_time = time.perf_counter()

    results = list(
        parallel_jobs(
            label_batch_worker,
            jobs,
            workers=workers
        )
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    expected_ids = {
        job[0] for job in jobs
    }

    returned_ids = {
        result["batch_id"]
        for result in results
    }

    if (
        len(results) != len(jobs)
        or expected_ids != returned_ids
    ):

        raise RuntimeError(
            "Labelling batch verification failed"
        )

    samples = []

    skipped = Counter()

    processed = 0

    for result in results:

        samples.extend(
            result["samples"]
        )

        skipped.update(
            result["skipped"]
        )

        processed += result["processed"]

    accepted = len(samples)

    if processed != expected_positions:

        raise RuntimeError(
            "Benchmark position count mismatch"
        )

    if processed != (
        accepted + sum(skipped.values())
    ):

        raise RuntimeError(
            "Benchmark accounting failed"
        )

    records = {

        (sample["game_id"], sample["ply"])

        for sample in samples

    }

    expected_records = {

        (position["game_id"], position["ply"])

        for _, batch in jobs

        for position in batch

    }

    if (
        len(records) != accepted
        or not records.issubset(expected_records)
    ):

        raise RuntimeError(
            "Benchmark record verification failed"
        )

    depths = Counter(
        sample["depth"]
        for sample in samples
    )

    depth_3_plus = sum(

        count

        for depth, count in depths.items()

        if depth >= 3

    )

    depth_4_plus = sum(

        count

        for depth, count in depths.items()

        if depth >= 4

    )

    average_depth = (

        sum(
            sample["depth"]
            for sample in samples
        ) / accepted

        if accepted else 0

    )

    return {

        "processed": processed,

        "accepted": accepted,

        "skipped": sum(skipped.values()),

        "skip_reasons": dict(skipped),

        "acceptance_rate": (
            accepted / processed * 100
        ),

        "average_depth": average_depth,

        "depth_distribution": dict(depths),

        "depth_3_plus": depth_3_plus,

        "depth_4_plus": depth_4_plus,

        "depth_3_plus_per_second": (
            depth_3_plus / elapsed
        ),

        "depth_4_plus_per_second": (
            depth_4_plus / elapsed
        ),

        "seconds": elapsed,

        "processed_per_second": (
            processed / elapsed
        ),

        "accepted_per_second": (
            accepted / elapsed
        ),

        "worker_processes": len({

            result["worker_pid"]
            for result in results

        })

    }


def calculate_combined_speed(
    self_play,
    labelling
):

    acceptance = (
        labelling["acceptance_rate"] / 100
    )

    seconds_per_position = (

        1 / self_play["positions_per_second"]

        + 1 / labelling["processed_per_second"]

    )

    return (
        acceptance / seconds_per_position
    )


def main(pgn_path):

    if not pgn_path.is_file():

        raise FileNotFoundError(pgn_path)

    for workers in WORKER_CONFIGURATIONS:

        validate_worker_count(workers)

    opening_seeds = generate_opening_seeds(
        count=SELF_PLAY_GAMES,
        seed=RANDOM_SEED
    )

    jobs, position_count, source_games = (
        prepare_benchmark_positions(pgn_path)
    )

    print("=" * 60)

    print("COOKIE ENGINE GENERATION BENCHMARK")

    print("=" * 60)

    print("Source PGN:", pgn_path)

    print("Source games:", source_games)

    print(
        "Worker configurations:",
        WORKER_CONFIGURATIONS
    )

    print(
        "Self-play games per configuration:",
        SELF_PLAY_GAMES
    )

    print(
        "Maximum self-play plies:",
        SELF_PLAY_MAX_PLIES
    )

    print(
        "Labelling positions per configuration:",
        position_count
    )

    print("Labelling time:", LABEL_TIME)

    print("Minimum accepted depth:", MIN_DEPTH)

    print("Batch size:", BATCH_SIZE)

    report = []

    start_time = time.perf_counter()

    for workers in WORKER_CONFIGURATIONS:

        print("\n" + "=" * 60)

        print(f"BENCHMARK: {workers} WORKER(S)")

        print("=" * 60, flush=True)

        print(
            "Running self-play benchmark...",
            flush=True
        )

        self_play = benchmark_self_play(
            workers,
            opening_seeds
        )

        print(
            "Self-play positions:",
            self_play["positions"]
        )

        print(
            "Self-play time:",
            round(self_play["seconds"], 2)
        )

        print(
            "Self-play positions/sec:",
            round(
                self_play["positions_per_second"],
                3
            )
        )

        print(
            "\nRunning labelling benchmark...",
            flush=True
        )

        labelling = benchmark_labelling(
            workers,
            jobs,
            position_count
        )

        combined_speed = calculate_combined_speed(
            self_play,
            labelling
        )

        projected_hours = (

            TARGET_LABELS
            / combined_speed
            / 3600

            if combined_speed > 0

            else None

        )

        result = {

            "workers": workers,

            "self_play": self_play,

            "labelling": labelling,

            "combined_labels_per_second":
                combined_speed,

            "projected_100k_hours":
                projected_hours

        }

        report.append(result)

        print(
            "Processed:",
            labelling["processed"]
        )

        print(
            "Accepted:",
            labelling["accepted"]
        )

        print(
            "Skipped:",
            labelling["skipped"]
        )

        print(
            "Skip reasons:",
            labelling["skip_reasons"]
        )

        print(
            "Acceptance rate:",
            round(
                labelling["acceptance_rate"], 2
            ),
            "%"
        )

        print(
            "Average depth:",
            round(
                labelling["average_depth"], 2
            )
        )

        print(
            "Depth distribution:",
            labelling["depth_distribution"]
        )

        print(
            "Accepted labels/sec:",
            round(
                labelling["accepted_per_second"],
                3
            )
        )

        print(
            "Depth 3+ labels/sec:",
            round(
                labelling["depth_3_plus_per_second"],
                3
            )
        )

        print(
            "Depth 4+ labels/sec:",
            round(
                labelling["depth_4_plus_per_second"],
                3
            )
        )

        print(
            "Estimated combined labels/sec:",
            round(combined_speed, 3)
        )

        print(
            "Projected 100k hours:",
            round(projected_hours, 2)
            if projected_hours is not None
            else "Unavailable"
        )

    baseline = report[0]

    baseline_speed = baseline[
        "combined_labels_per_second"
    ]

    print("\n" + "=" * 60)

    print("FINAL BENCHMARK COMPARISON")

    print("=" * 60)

    print(
        f"{'Workers':>7} "
        f"{'Play/s':>8} "
        f"{'Labels/s':>9} "
        f"{'Accept%':>8} "
        f"{'Depth':>6} "
        f"{'D4+/s':>7} "
        f"{'Combined':>9} "
        f"{'Speedup':>8} "
        f"{'Eff%':>7}"
    )

    for result in report:

        workers = result["workers"]

        self_play = result["self_play"]

        labelling = result["labelling"]

        combined = result[
            "combined_labels_per_second"
        ]

        speedup = (
            combined / baseline_speed
            if baseline_speed > 0
            else 0
        )

        efficiency = (
            speedup / workers * 100
        )

        result["speedup"] = speedup

        result["parallel_efficiency"] = (
            efficiency
        )

        print(

            f"{workers:>7} "

            f"{self_play['positions_per_second']:>8.3f} "

            f"{labelling['accepted_per_second']:>9.3f} "

            f"{labelling['acceptance_rate']:>8.2f} "

            f"{labelling['average_depth']:>6.2f} "

            f"{labelling['depth_4_plus_per_second']:>7.3f} "

            f"{combined:>9.3f} "

            f"{speedup:>7.2f}x "

            f"{efficiency:>7.2f}"

        )

    fastest = max(

        report,

        key=lambda result:
            result["combined_labels_per_second"]

    )

    deepest = max(

        report,

        key=lambda result:
            result["labelling"]["average_depth"]

    )

    best_deep_throughput = max(

        report,

        key=lambda result:
            result["labelling"][
                "depth_4_plus_per_second"
            ]

    )

    print(
        "\nFastest combined configuration:",
        fastest["workers"],
        "workers"
    )

    print(
        "Highest average depth:",
        deepest["workers"],
        "workers"
    )

    print(
        "Highest depth-4+ throughput:",
        best_deep_throughput["workers"],
        "workers"
    )

    print(
        "Total benchmark time:",
        round(
            time.perf_counter() - start_time,
            2
        ),
        "seconds"
    )

    BENCHMARK_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (

        BENCHMARK_DIRECTORY

        / f"generation_benchmark_{timestamp}.json"

    )

    with output_path.open(
        "x",
        encoding="utf-8"
    ) as output_file:

        json.dump(

            {

                "source_pgn": str(
                    pgn_path.resolve()
                ),

                "random_seed": RANDOM_SEED,

                "positions_per_configuration":
                    position_count,

                "positions_per_game":
                    POSITIONS_PER_GAME,

                "self_play_games":
                    SELF_PLAY_GAMES,

                "self_play_max_plies":
                    SELF_PLAY_MAX_PLIES,

                "batch_size": BATCH_SIZE,

                "label_time": LABEL_TIME,

                "minimum_depth": MIN_DEPTH,

                "results": report

            },

            output_file,

            indent=4

        )

    print("\nBenchmark report:", output_path)

    print("Training datasets: UNCHANGED")

    print("\nGENERATION BENCHMARK COMPLETED")


if __name__ == "__main__":

    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pgn",
        type=Path,
        default=DEFAULT_PGN
    )

    args = parser.parse_args()

    main(args.pgn)
