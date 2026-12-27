
import chess
import chess.engine
import sys
import argparse

from pathlib import Path
from datetime import datetime
from contextlib import ExitStack

import cookie_championship as championship

from cookie_championship import (
    OPENINGS,
    play_game,
    get_statistics
)


COOKIE_VERSION = "v0.11.0"

from cookie_paths import configured_path, VERSIONS_ROOT, BENCHMARK_RESULTS

COOKIE_DIRECTORY = str(configured_path(
    "COOKIE_BENCHMARK_ENGINE_DIR",
    VERSIONS_ROOT / COOKIE_VERSION
))

MOVE_TIME = 0.5

MAX_PLIES = 200


def run_benchmark(stockfish_path, smoke_test):

    championship.MOVE_TIME = MOVE_TIME

    stockfish_path = Path(stockfish_path).resolve()

    if not stockfish_path.is_file():

        raise FileNotFoundError(
            f"Stockfish executable not found: {stockfish_path}"
        )

    results_folder = BENCHMARK_RESULTS

    results_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    prefix = (
        "stockfish_smoke"
        if smoke_test
        else "stockfish_benchmark"
    )

    pgn_path = results_folder / (
        f"{prefix}_{timestamp}.pgn"
    )

    with ExitStack() as stack:

        # Launch Cookie Engine

        cookie = chess.engine.SimpleEngine.popen_uci(
            [sys.executable, "uci.py"],
            cwd=COOKIE_DIRECTORY,
            timeout=15
        )

        stack.callback(cookie.close)
        stack.callback(cookie.quit)

        # Launch Stockfish

        stockfish = chess.engine.SimpleEngine.popen_uci(
            [str(stockfish_path)],
            cwd=str(stockfish_path.parent),
            timeout=15
        )

        stack.callback(stockfish.close)
        stack.callback(stockfish.quit)

        cookie.ping()
        stockfish.ping()

        stockfish_name = stockfish.id.get(
            "name", "Stockfish"
        )

        print("Cookie version:", COOKIE_VERSION)
        print("Opponent:", stockfish_name)

        required_options = [
            "UCI_LimitStrength",
            "UCI_Elo"
        ]

        for option in required_options:

            if option not in stockfish.options:

                raise RuntimeError(
                    f"Stockfish option unavailable: {option}"
                )

        elo_option = stockfish.options["UCI_Elo"]

        minimum_elo = elo_option.min

        maximum_elo = elo_option.max

        print("Minimum supported Elo:", minimum_elo)
        print("Maximum supported Elo:", maximum_elo)

        first_level = min(
            maximum_elo,
            max(minimum_elo, 1320)
        )

        second_level = min(
            maximum_elo,
            first_level + 200
        )

        levels = sorted({
            first_level,
            second_level
        })

        # Configure Stockfish resources

        options = {
            "UCI_LimitStrength": True
        }

        if "Threads" in stockfish.options:

            options["Threads"] = 1

        if "Hash" in stockfish.options:

            options["Hash"] = 64

        stockfish.configure(options)

        openings = OPENINGS

        max_plies = MAX_PLIES

        if smoke_test:

            levels = levels[:1]

            openings = {
                "Starting position": []
            }

            max_plies = 4

        total_games = (
            len(levels)
            * len(openings)
            * 2
        )

        game_number = 0

        summaries = []

        print("\nTarget ratings:", levels)
        print("Scheduled games:", total_games)
        print("Time per move:", MOVE_TIME)
        print("PGN file:", pgn_path)

        with pgn_path.open(
            "x", encoding="utf-8"
        ) as pgn_file:

            for elo in levels:

                stockfish.configure({
                    "UCI_Elo": elo
                })

                opponent = f"Stockfish {elo}"

                engines = {
                    COOKIE_VERSION: cookie,
                    opponent: stockfish
                }

                records = []

                print("\n" + "=" * 60)

                print(
                    "STOCKFISH TARGET ELO:", elo,
                    flush=True
                )

                print("=" * 60)

                for index, (
                    opening,
                    opening_moves
                ) in enumerate(openings.items()):

                    assignments = [
                        (COOKIE_VERSION, opponent),
                        (opponent, COOKIE_VERSION)
                    ]

                    if index % 2:

                        assignments.reverse()

                    for white, black in assignments:

                        game_number += 1

                        print(
                            f"\nGame {game_number}/{total_games}",
                            flush=True
                        )

                        print("Opening:", opening)
                        print("White:", white)
                        print("Black:", black, flush=True)

                        game, result, reason, plies = play_game(
                            engines,
                            white,
                            black,
                            opening,
                            opening_moves,
                            game_number,
                            max_plies
                        )

                        # Correct PGN player names

                        game.headers["Event"] = (
                            "Cookie vs Stockfish Benchmark"
                        )

                        game.headers["White"] = (
                            "Cookie " + COOKIE_VERSION
                            if white == COOKIE_VERSION
                            else stockfish_name + f" (Target {elo})"
                        )

                        game.headers["Black"] = (
                            "Cookie " + COOKIE_VERSION
                            if black == COOKIE_VERSION
                            else stockfish_name + f" (Target {elo})"
                        )

                        game.headers["StockfishTargetElo"] = str(elo)

                        print(
                            game,
                            file=pgn_file,
                            end="\n\n"
                        )

                        pgn_file.flush()

                        records.append({
                            "white": white,
                            "black": black,
                            "result": result
                        })

                        print("Result:", result)
                        print("Plies:", plies)
                        print(
                            "Termination:", reason,
                            flush=True
                        )

                stats = get_statistics(
                    records,
                    COOKIE_VERSION
                )

                summaries.append((elo, stats))

        print("\n" + "=" * 60)
        print("FINAL STOCKFISH BENCHMARK RESULTS")
        print("=" * 60)

        for elo, stats in summaries:

            print("\nStockfish target Elo:", elo)

            print("Cookie wins:", stats["wins"])

            print("Cookie draws:", stats["draws"])

            print("Cookie losses:", stats["losses"])

            print("Unfinished:", stats["unfinished"])

            print("Points:", stats["points"])

            print(
                "Completed games:",
                stats["completed"]
            )

            print(
                "Score percentage:",
                round(stats["percentage"], 2)
            )

    print("\nPGN saved to:", pgn_path)

    print("ALL STOCKFISH BENCHMARK GAMES COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "stockfish",
        help="Path to the Stockfish executable"
    )

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    run_benchmark(
        args.stockfish,
        args.smoke
    )
