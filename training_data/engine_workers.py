
import os
import sys
import time
import multiprocessing

import chess
import chess.engine

from contextlib import contextmanager

from concurrent.futures import (
    ProcessPoolExecutor,
    wait,
    FIRST_COMPLETED
)

from training_data.storage_config import (
    ENGINE_DIRECTORY
)

from training_data.position_generator import (
    generate_opening_seeds
)


LOGICAL_CPUS = os.cpu_count() or 1

MAX_WORKERS = min(8, LOGICAL_CPUS)

DEFAULT_WORKERS = min(2, MAX_WORKERS)


def validate_worker_count(workers):

    if type(workers) is not int:

        raise ValueError(
            "Worker count must be an integer"
        )

    if not 1 <= workers <= MAX_WORKERS:

        raise ValueError(
            f"Worker count must be between "
            f"1 and {MAX_WORKERS}"
        )

    return workers


@contextmanager
def open_engine():

    # Each worker launches an independent
    # Cookie Engine process.

    with chess.engine.SimpleEngine.popen_uci(
        [sys.executable, "uci.py"],
        cwd=str(ENGINE_DIRECTORY),
        timeout=30
    ) as engine:

        engine.ping()

        yield engine

        engine.quit()


def parallel_jobs(
    worker_function,
    jobs,
    workers=DEFAULT_WORKERS
):

    workers = validate_worker_count(
        workers
    )

    context = multiprocessing.get_context(
        "spawn"
    )

    job_iterator = iter(jobs)

    pending = set()

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context
    ) as executor:

        def submit_next():

            try:

                job = next(job_iterator)

            except StopIteration:

                return False

            future = executor.submit(
                worker_function,
                job
            )

            pending.add(future)

            return True

        try:

            # Keep the number of queued jobs bounded.

            for _ in range(workers * 2):

                if not submit_next():

                    break

            while pending:

                completed, _ = wait(
                    pending,
                    return_when=FIRST_COMPLETED
                )

                for future in completed:

                    pending.remove(future)

                    result = future.result()

                    yield result

                    submit_next()

        finally:

            # Cancel jobs that have not started.

            for future in pending:

                future.cancel()


def test_engine_worker(job):

    job_id, opening, moves = job

    worker_pid = os.getpid()

    board = chess.Board()

    # Reconstruct complete move history.

    for uci_move in moves:

        board.push_uci(uci_move)

    original_fen = board.fen()

    start_time = time.perf_counter()

    with open_engine() as engine:

        result = engine.play(
            board,
            chess.engine.Limit(depth=2),
            game=object(),
            info=chess.engine.INFO_ALL
        )

        move = result.move

        if move not in board.legal_moves:

            raise RuntimeError(
                "Worker returned an illegal move"
            )

        depth = result.info.get(
            "depth", 0
        )

        if depth < 2:

            raise RuntimeError(
                "Worker search depth too low"
            )

        score = result.info.get(
            "score"
        )

        if score is None:

            raise RuntimeError(
                "Worker returned no evaluation"
            )

        if board.fen() != original_fen:

            raise RuntimeError(
                "Board modified during search"
            )

        return {

            "job_id": job_id,

            "opening": opening,

            "worker_pid": worker_pid,

            "best_move": move.uci(),

            "depth": depth,

            "score": str(
                score.pov(board.turn)
            ),

            "elapsed": round(
                time.perf_counter() - start_time,
                3
            )

        }


def main():

    print("=" * 60)

    print("COOKIE ENGINE MULTIPROCESSING TEST")

    print("=" * 60)

    print("Logical CPUs:", LOGICAL_CPUS)

    print("Maximum configured workers:", MAX_WORKERS)

    print("Selected workers:", DEFAULT_WORKERS)

    print("Main process ID:", os.getpid())

    print("Start method: spawn")

    # Test invalid worker counts.

    for invalid in (
        0,
        -1,
        MAX_WORKERS + 1,
        1.5
    ):

        try:

            validate_worker_count(
                invalid
            )

        except ValueError:

            pass

        else:

            raise AssertionError(
                "Invalid worker count accepted"
            )

    print("\nWorker count validation: PASSED")

    openings = generate_opening_seeds(
        count=4,
        seed=42
    )

    jobs = []

    for index, opening_seed in enumerate(
        openings,
        start=1
    ):

        jobs.append((

            index,

            opening_seed.opening,

            [
                move.uci()
                for move in opening_seed.board.move_stack
            ]

        ))

    print("\nScheduled jobs:", len(jobs))

    results = []

    start_time = time.perf_counter()

    for result in parallel_jobs(
        test_engine_worker,
        jobs,
        workers=DEFAULT_WORKERS
    ):

        results.append(result)

        print("\nJob:", result["job_id"])

        print("Opening:", result["opening"])

        print("Worker PID:", result["worker_pid"])

        print("Best move:", result["best_move"])

        print("Depth:", result["depth"])

        print("Evaluation:", result["score"])

        print(
            "Elapsed:",
            result["elapsed"],
            "seconds",
            flush=True
        )

    elapsed = (
        time.perf_counter() - start_time
    )

    expected_ids = {
        job[0]
        for job in jobs
    }

    returned_ids = {
        result["job_id"]
        for result in results
    }

    assert len(results) == len(jobs)

    assert returned_ids == expected_ids

    print("\nJob completion test: PASSED")

    print("Duplicate job test: PASSED")

    assert all(
        result["worker_pid"] != os.getpid()
        for result in results
    )

    print("Separate process test: PASSED")

    worker_pids = {
        result["worker_pid"]
        for result in results
    }

    assert len(worker_pids) <= DEFAULT_WORKERS

    print("Worker limit test: PASSED")

    print("Legal move test: PASSED")

    print("Search evaluation test: PASSED")

    print("Board integrity test: PASSED")

    print("\n" + "=" * 60)

    print("FINAL MULTIPROCESSING STATISTICS")

    print("=" * 60)

    print("Jobs scheduled:", len(jobs))

    print("Jobs completed:", len(results))

    print(
        "Unique worker processes:",
        len(worker_pids)
    )

    print(
        "Worker process IDs:",
        sorted(worker_pids)
    )

    print(
        "Total time:",
        round(elapsed, 3),
        "seconds"
    )

    print(
        "Jobs per second:",
        round(len(results) / elapsed, 2)
    )

    print("\nALL MULTIPROCESSING TESTS PASSED")


if __name__ == "__main__":

    multiprocessing.freeze_support()

    main()
