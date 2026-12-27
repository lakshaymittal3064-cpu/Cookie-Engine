
import chess
import chess.engine
import chess.pgn
import sys
import argparse
import uuid
import time

from pathlib import Path
from datetime import datetime
from collections import Counter

from training_data.position_generator import (
    generate_opening_seeds
)

from training_data.schema import TEACHER_VERSION


ENGINE_DIRECTORY = Path(
    __file__
).resolve().parents[1]

from training_data.storage_config import RESULTS_ROOT


RESULTS_DIRECTORY = (
    RESULTS_ROOT / "self_play"
)

MOVE_TIME = 0.5

MAX_PLIES = 160

DEFAULT_GAMES = 10


def play_self_game(
    engine,
    opening_seed,
    game_id,
    game_number,
    max_plies,
    random_seed
):

    board = opening_seed.board.copy()

    opening_plies = board.ply()

    played_plies = 0

    game_token = object()

    start_time = time.perf_counter()

    while played_plies < max_plies:

        if board.is_game_over(
            claim_draw=True
        ):

            break

        result = engine.play(
            board,
            chess.engine.Limit(
                time=MOVE_TIME
            ),
            game=game_token
        )

        move = result.move

        if move not in board.legal_moves:

            raise RuntimeError(
                f"Illegal engine move: {move}"
            )

        board.push(move)

        played_plies += 1

        # Display game progress.

        if played_plies % 10 == 0:

            print(
                f"  Played plies: "
                f"{played_plies}/{max_plies}",
                flush=True
            )

    outcome = board.outcome(
        claim_draw=True
    )

    if outcome is None:

        game_result = "*"

        termination = "MOVE_LIMIT"

    else:

        game_result = outcome.result()

        termination = outcome.termination.name

    # Construct PGN with complete move history.

    game = chess.pgn.Game.from_board(
        board
    )

    game.headers["Event"] = (
        "Cookie Engine Self-Play"
    )

    game.headers["Site"] = "Local"

    game.headers["Date"] = (
        datetime.now().strftime("%Y.%m.%d")
    )

    game.headers["Round"] = str(
        game_number
    )

    game.headers["White"] = (
        "Cookie " + TEACHER_VERSION
    )

    game.headers["Black"] = (
        "Cookie " + TEACHER_VERSION
    )

    game.headers["Result"] = game_result

    game.headers["GameId"] = game_id

    game.headers["Opening"] = (
        opening_seed.opening
    )

    game.headers["OpeningPlies"] = str(
        opening_plies
    )

    game.headers["SelfPlayPlies"] = str(
        played_plies
    )

    game.headers["RandomSeed"] = str(
        random_seed
    )

    game.headers["TeacherVersion"] = (
        TEACHER_VERSION
    )

    game.headers["MoveTimeMs"] = str(
        int(MOVE_TIME * 1000)
    )

    game.headers["Termination"] = (
        termination
    )

    elapsed = (
        time.perf_counter() - start_time
    )

    return game, game_result, played_plies, elapsed


def validate_saved_games(
    pgn_path,
    expected_games,
    max_plies
):

    game_count = 0

    game_ids = set()

    total_positions = 0

    results = Counter()

    with pgn_path.open(
        encoding="utf-8"
    ) as pgn_file:

        while True:

            game = chess.pgn.read_game(
                pgn_file
            )

            if game is None:

                break

            if game.errors:

                raise RuntimeError(
                    f"PGN parsing errors: {game.errors}"
                )

            game_id = game.headers["GameId"]

            if game_id in game_ids:

                raise RuntimeError(
                    "Duplicate game ID"
                )

            game_ids.add(game_id)

            board = game.board()

            for move in game.mainline_moves():

                if move not in board.legal_moves:

                    raise RuntimeError(
                        "Illegal recorded move"
                    )

                board.push(move)

            opening_plies = int(
                game.headers["OpeningPlies"]
            )

            self_play_plies = int(
                game.headers["SelfPlayPlies"]
            )

            if not (
                1 <= self_play_plies <= max_plies
            ):

                raise RuntimeError(
                    "Invalid self-play length"
                )

            if board.ply() != (
                opening_plies + self_play_plies
            ):

                raise RuntimeError(
                    "Move count mismatch"
                )

            outcome = board.outcome(
                claim_draw=True
            )

            expected_result = (
                outcome.result()
                if outcome is not None
                else "*"
            )

            if game.headers["Result"] != expected_result:

                raise RuntimeError(
                    "Incorrect game result"
                )

            if outcome is None and self_play_plies != max_plies:

                raise RuntimeError(
                    "Unexpected unfinished game"
                )

            results[expected_result] += 1

            total_positions += self_play_plies

            game_count += 1

    if game_count != expected_games:

        raise RuntimeError(
            "Incorrect number of saved games"
        )

    return results, total_positions


def run_self_play(
    games,
    random_seed,
    smoke_test
):

    max_plies = MAX_PLIES

    if smoke_test:

        games = 2

        max_plies = 6

    opening_seeds = generate_opening_seeds(
        count=games,
        seed=random_seed
    )

    RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_id = uuid.uuid4().hex

    prefix = (
        "self_play_smoke"
        if smoke_test
        else "self_play"
    )

    pgn_path = RESULTS_DIRECTORY / (
        f"{prefix}_{timestamp}.pgn"
    )

    print("=" * 60)

    print("COOKIE ENGINE AUTOMATED SELF-PLAY")

    print("=" * 60)

    print("Engine version:", TEACHER_VERSION)

    print("Scheduled games:", games)

    print("Move time:", MOVE_TIME)

    print("Maximum plies:", max_plies)

    print("Random seed:", random_seed)

    print("PGN path:", pgn_path)

    total_start = time.perf_counter()

    with chess.engine.SimpleEngine.popen_uci(
        [sys.executable, "uci.py"],
        cwd=str(ENGINE_DIRECTORY),
        timeout=30
    ) as engine:

        engine.ping()

        with pgn_path.open(
            "x",
            encoding="utf-8"
        ) as pgn_file:

            for index, opening_seed in enumerate(
                opening_seeds,
                start=1
            ):

                game_id = (
                    f"{run_id}_{index:06d}"
                )

                print("\n" + "=" * 60)

                print(f"GAME {index}/{games}")

                print(
                    "Opening:",
                    opening_seed.opening,
                    flush=True
                )

                game, result, plies, elapsed = (
                    play_self_game(
                        engine=engine,
                        opening_seed=opening_seed,
                        game_id=game_id,
                        game_number=index,
                        max_plies=max_plies,
                        random_seed=random_seed
                    )
                )

                print(
                    game,
                    file=pgn_file,
                    end="\n\n"
                )

                pgn_file.flush()

                print("Result:", result)

                print("Self-play plies:", plies)

                print(
                    "Game time:",
                    round(elapsed, 2),
                    "seconds"
                )

        engine.quit()

    # Reopen and validate every saved game.

    results, positions = validate_saved_games(
        pgn_path,
        expected_games=games,
        max_plies=max_plies
    )

    total_elapsed = (
        time.perf_counter() - total_start
    )

    print("\n" + "=" * 60)

    print("FINAL SELF-PLAY STATISTICS")

    print("=" * 60)

    print("Games generated:", games)

    print("White wins:", results["1-0"])

    print("Black wins:", results["0-1"])

    print("Draws:", results["1/2-1/2"])

    print("Unfinished:", results["*"])

    print("Candidate positions:", positions)

    print(
        "Positions per game:",
        round(positions / games, 2)
    )

    print(
        "Total time:",
        round(total_elapsed, 2),
        "seconds"
    )

    print(
        "Positions per second:",
        round(positions / total_elapsed, 2)
    )

    print("PGN validation: PASSED")

    print("PGN saved to:", pgn_path)

    print("\nALL SELF-PLAY TESTS PASSED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--games",
        type=int,
        default=DEFAULT_GAMES
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    if args.games < 1:

        parser.error(
            "Games must be a positive integer"
        )

    run_self_play(
        games=args.games,
        random_seed=args.seed,
        smoke_test=args.smoke
    )
