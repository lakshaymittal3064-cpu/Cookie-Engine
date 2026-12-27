
import chess

import os
import io
import time
import uuid
import argparse
import multiprocessing

from datetime import datetime

from contextlib import (
    closing,
    redirect_stdout
)

from training_data.engine_workers import (
    open_engine,
    parallel_jobs,
    validate_worker_count
)

from training_data.position_generator import (
    OpeningSeed,
    generate_opening_seeds
)

from training_data.self_play import (
    play_self_game,
    validate_saved_games,
    MOVE_TIME,
    MAX_PLIES
)

from training_data.storage_config import (
    SELF_PLAY_DIRECTORY
)

from training_data.schema import (
    TEACHER_VERSION
)


DEFAULT_GAMES = 10

DEFAULT_SEED = 99

DEFAULT_WORKERS = 2


def self_play_worker(job):

    (
        game_number,
        game_id,
        opening,
        opening_moves,
        max_plies,
        random_seed,
        workers
    ) = job

    worker_pid = os.getpid()

    # Reconstruct complete opening history.

    board = chess.Board()

    for move in opening_moves:

        board.push_uci(move)

    if not board.is_valid():

        raise RuntimeError(
            "Invalid opening position"
        )

    if board.is_game_over(claim_draw=True):

        raise RuntimeError(
            "Terminal opening position"
        )

    opening_seed = OpeningSeed(
        opening=opening,
        board=board
    )

    # Each worker has its own engine instance.

    with open_engine() as engine:

        # Prevent overlapping progress messages
        # from multiple worker processes.

        with redirect_stdout(io.StringIO()):

            game, result, plies, elapsed = (
                play_self_game(
                    engine=engine,
                    opening_seed=opening_seed,
                    game_id=game_id,
                    game_number=game_number,
                    max_plies=max_plies,
                    random_seed=random_seed
                )
            )

    game.headers["GenerationMode"] = (
        "ParallelSelfPlay"
    )

    game.headers["Workers"] = str(workers)

    return {

        "game_number": game_number,

        "game_id": game_id,

        "opening": opening,

        "worker_pid": worker_pid,

        "result": result,

        "plies": plies,

        "elapsed": elapsed,

        "pgn": str(game)

    }


def run_parallel_self_play(
    games,
    workers,
    random_seed,
    smoke_test
):

    validate_worker_count(workers)

    max_plies = MAX_PLIES

    if smoke_test:

        games = 4

        max_plies = 6

    if games < 1:

        raise ValueError(
            "Games must be positive"
        )

    start_time = time.perf_counter()

    opening_seeds = generate_opening_seeds(
        count=games,
        seed=random_seed
    )

    SELF_PLAY_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_id = uuid.uuid4().hex

    prefix = (
        "parallel_self_play_smoke"
        if smoke_test
        else "parallel_self_play"
    )

    output_path = (
        SELF_PLAY_DIRECTORY
        / f"{prefix}_{timestamp}.pgn"
    )

    # The partial file remains available
    # if the run is interrupted.

    partial_path = output_path.with_suffix(
        ".pgn.part"
    )

    jobs = []

    for index, opening_seed in enumerate(
        opening_seeds,
        start=1
    ):

        game_id = (
            f"{run_id}_{index:06d}"
        )

        opening_moves = [

            move.uci()

            for move in
            opening_seed.board.move_stack

        ]

        jobs.append((

            index,

            game_id,

            opening_seed.opening,

            opening_moves,

            max_plies,

            random_seed,

            workers

        ))

    print("=" * 60)

    print("COOKIE ENGINE PARALLEL SELF-PLAY")

    print("=" * 60)

    print("Engine version:", TEACHER_VERSION)

    print("Scheduled games:", games)

    print("Selected workers:", workers)

    print("Move time:", MOVE_TIME)

    print("Maximum plies:", max_plies)

    print("Random seed:", random_seed)

    print("Smoke test:", smoke_test)

    print("Output file:", output_path)

    print("\nStarting parallel workers...\n")

    completed_games = set()

    worker_pids = set()

    total_positions = 0

    expected_game_ids = {

        job[0]: job[1]

        for job in jobs

    }

    try:

        # Only the main process writes PGN data.

        with partial_path.open(
            "x",
            encoding="utf-8"
        ) as output_file:

            with closing(
                parallel_jobs(
                    self_play_worker,
                    jobs,
                    workers=workers
                )
            ) as results:

                for result in results:

                    game_number = result[
                        "game_number"
                    ]

                    if game_number in completed_games:

                        raise RuntimeError(
                            "Duplicate completed game"
                        )

                    if expected_game_ids.get(
                        game_number
                    ) != result["game_id"]:

                        raise RuntimeError(
                            "Unexpected game identifier"
                        )

                    # Save each returned game immediately.

                    output_file.write(
                        result["pgn"] + "\n\n"
                    )

                    output_file.flush()

                    os.fsync(
                        output_file.fileno()
                    )

                    completed_games.add(
                        game_number
                    )

                    worker_pids.add(
                        result["worker_pid"]
                    )

                    total_positions += (
                        result["plies"]
                    )

                    print("=" * 60)

                    print(
                        f"COMPLETED: "
                        f"{len(completed_games)}/{games}"
                    )

                    print("Game:", game_number)

                    print(
                        "Opening:",
                        result["opening"]
                    )

                    print(
                        "Worker PID:",
                        result["worker_pid"]
                    )

                    print(
                        "Result:",
                        result["result"]
                    )

                    print(
                        "Self-play plies:",
                        result["plies"]
                    )

                    print(
                        "Game time:",
                        round(result["elapsed"], 2),
                        "seconds"
                    )

                    print(
                        "Total candidate positions:",
                        total_positions,
                        flush=True
                    )

        if len(completed_games) != games:

            raise RuntimeError(
                "Not all games were completed"
            )

        # Reopen the PGN and validate all games.

        statistics, validated_positions = (
            validate_saved_games(
                partial_path,
                expected_games=games,
                max_plies=max_plies
            )
        )

        if validated_positions != total_positions:

            raise RuntimeError(
                "Position count mismatch"
            )

        # Promote the partial file only
        # after successful validation.

        partial_path.rename(output_path)

    except KeyboardInterrupt:

        print("\nSELF-PLAY INTERRUPTED")

        print(
            "Confirmed saved games:",
            len(completed_games)
        )

        print(
            "Partial PGN:",
            partial_path
        )

        raise SystemExit(130)

    except Exception:

        print("\nSELF-PLAY RUN FAILED")

        print(
            "Confirmed saved games:",
            len(completed_games)
        )

        print(
            "Partial PGN:",
            partial_path
        )

        raise

    elapsed = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 60)

    print("FINAL PARALLEL SELF-PLAY STATISTICS")

    print("=" * 60)

    print("Scheduled games:", games)

    print(
        "Games generated:",
        len(completed_games)
    )

    print("Configured workers:", workers)

    print(
        "Unique worker processes:",
        len(worker_pids)
    )

    print(
        "Worker process IDs:",
        sorted(worker_pids)
    )

    print("White wins:", statistics["1-0"])

    print("Black wins:", statistics["0-1"])

    print("Draws:", statistics["1/2-1/2"])

    print("Unfinished:", statistics["*"])

    print(
        "Candidate positions:",
        total_positions
    )

    print(
        "Positions per game:",
        round(total_positions / games, 2)
    )

    print(
        "Total time:",
        round(elapsed, 2),
        "seconds"
    )

    print(
        "Positions per second:",
        round(total_positions / elapsed, 2)
    )

    print("Game ID verification: PASSED")

    print("Position count verification: PASSED")

    print("PGN validation: PASSED")

    print("PGN saved to:", output_path)

    print("\nPARALLEL SELF-PLAY COMPLETED")


if __name__ == "__main__":

    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--games",
        type=int,
        default=DEFAULT_GAMES
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED
    )

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    if args.games < 1:

        parser.error(
            "Games must be positive"
        )

    try:

        validate_worker_count(
            args.workers
        )

    except ValueError as error:

        parser.error(str(error))

    run_parallel_self_play(
        games=args.games,
        workers=args.workers,
        random_seed=args.seed,
        smoke_test=args.smoke
    )
