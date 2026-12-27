
import chess
import chess.engine
import sys

from time import perf_counter
from contextlib import ExitStack

from profile_engine import positions


from cookie_paths import VERSIONS_ROOT

VERSIONS = {
    "v0.9.0": str(VERSIONS_ROOT / "v0.9.0"),
    "v0.10.0": str(VERSIONS_ROOT / "v0.10.0"),
    "v0.11.0": str(VERSIONS_ROOT / "v0.11.0")
}


# Copy existing benchmark positions
benchmark_positions = {
    name: board.copy()
    for name, board in positions.items()
}


# Add a Spanish middlegame
spanish = chess.Board()

spanish_moves = [
    "e4", "e5",
    "Nf3", "Nc6",
    "Bb5", "a6",
    "Ba4", "Nf6",
    "O-O", "Be7",
    "Re1", "b5",
    "Bb3", "d6",
    "c3", "O-O"
]

for move in spanish_moves:

    spanish.push_san(move)


benchmark_positions["Spanish middlegame"] = spanish


def run_search(engine, board, limit):

    original_fen = board.fen()

    original_stack = list(board.move_stack)

    start = perf_counter()

    info = engine.analyse(
        board,
        limit,
        game=object(),
        info=chess.engine.INFO_ALL
    )

    elapsed = perf_counter() - start

    assert board.fen() == original_fen

    assert board.move_stack == original_stack

    pv = info.get("pv", [])

    best_move = "Unavailable"

    if pv:

        assert pv[0] in board.legal_moves

        best_move = board.san(pv[0])

    score = info.get("score")

    if score is not None:

        score = str(score.pov(board.turn))

    else:

        score = "Unavailable"

    return {
        "move": best_move,
        "score": score,
        "depth": info.get("depth"),
        "nodes": info.get("nodes"),
        "nps": info.get("nps"),
        "engine_time": info.get("time"),
        "wall_time": elapsed
    }


def print_result(version, result):

    print("\nEngine:", version)

    print("Best move:", result["move"])

    print("Score:", result["score"])

    print("Completed depth:", result["depth"])

    print("Nodes:", result["nodes"])

    print("NPS:", result["nps"])

    print("Engine time:", result["engine_time"])

    print(
        "Wall time:",
        round(result["wall_time"], 3)
    )


def run_benchmarks(engines):

    results = {
        "Fixed depth": {
            version: [] for version in VERSIONS
        },

        "Fixed time": {
            version: [] for version in VERSIONS
        }
    }

    versions = list(VERSIONS)

    for mode in ("Fixed depth", "Fixed time"):

        print("\n" + "=" * 50)

        print(mode.upper())

        print("=" * 50)

        for index, (name, board) in enumerate(
            benchmark_positions.items()
        ):

            print("\n" + "-" * 45)

            print(name)

            print("-" * 45)

            print(
                "Side to move:",
                "White" if board.turn else "Black"
            )

            # Rotate execution order
            offset = index % len(versions)

            order = (
                versions[offset:]
                + versions[:offset]
            )

            if mode == "Fixed time":

                order.reverse()

            for version in order:

                if mode == "Fixed depth":

                    limit = chess.engine.Limit(
                        depth=4
                    )

                else:

                    limit = chess.engine.Limit(
                        time=5
                    )

                result = run_search(
                    engines[version],
                    board,
                    limit
                )

                results[mode][version].append(
                    result
                )

                print_result(version, result)

    return results


def print_summary(results):

    print("\n" + "=" * 50)

    print("FINAL VERSION COMPARISON")

    print("=" * 50)

    for mode, version_results in results.items():

        print("\n" + mode.upper())

        for version, searches in version_results.items():

            print("\nEngine:", version)

            depths = [
                r["depth"] for r in searches
                if r["depth"] is not None
            ]

            nodes = [
                r["nodes"] for r in searches
                if r["nodes"] is not None
            ]

            times = [
                r["engine_time"] for r in searches
                if r["engine_time"] is not None
            ]

            total_wall_time = sum(
                r["wall_time"] for r in searches
            )

            if len(depths) == len(searches):

                print("Completed depths:", depths)

            if len(nodes) == len(searches):

                print("Total reported nodes:", sum(nodes))

            if len(times) == len(searches):

                print(
                    "Total reported search time:",
                    round(sum(times), 3)
                )

            if (
                len(nodes) == len(searches)
                and len(times) == len(searches)
                and sum(times) > 0
            ):

                print(
                    "Aggregate reported NPS:",
                    int(sum(nodes) / sum(times))
                )

            print(
                "Total wall time:",
                round(total_wall_time, 3)
            )


if __name__ == "__main__":

    with ExitStack() as stack:

        engines = {}

        for version, directory in VERSIONS.items():

            print("Launching:", version)

            engine = chess.engine.SimpleEngine.popen_uci(
                [sys.executable, "uci.py"],
                cwd=directory,
                timeout=120
            )

            stack.callback(engine.close)
            stack.callback(engine.quit)

            engine.ping()

            engines[version] = engine

        results = run_benchmarks(engines)

        print_summary(results)

    print("\nALL VERSION BENCHMARKS COMPLETED")
