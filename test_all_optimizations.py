
import chess
import random
import re
import io
import evaluation
import king_safety
import mobility
import pawn_structure

from time import perf_counter, process_time
from statistics import median
from contextlib import redirect_stdout

from iterative import iterative_deepening
from search_stats import get_stats
from profile_engine import positions


EXPECTED_NODES = 57346

EXPECTED_RESULTS = {
    "Starting position": ("Nf3", 0, 2991),
    "Regression position": ("Ng5", -6, 37016),
    "Stockfish match continuation": ("Qd8", -22, 17066),
    "Pawn-only endgame": ("Kd3", 0, 273)
}


def set_configuration(enabled):

    evaluation.KING_SAFETY_ENABLED = True
    evaluation.MOBILITY_ENABLED = True
    evaluation.PAWN_STRUCTURE_ENABLED = True

    pawn_structure.PAWN_CACHE_ENABLED = enabled

    king_safety.KING_SAFETY_OPTIMIZED = enabled

    mobility.MOBILITY_OPTIMIZED = enabled

    evaluation.PIECE_MAP_OPTIMIZED = enabled

    pawn_structure.clear_pawn_cache()


def run_search(board, time_limit=None):

    original_fen = board.fen()
    original_stack = list(board.move_stack)

    output = io.StringIO()

    with redirect_stdout(output):

        move = iterative_deepening(
            board,
            max_depth=4 if time_limit is None else 64,
            time_limit=time_limit,
            uci_info=True
        )

    stats = get_stats()

    assert board.fen() == original_fen
    assert board.move_stack == original_stack
    assert move in board.legal_moves

    matches = re.findall(
        r"^info depth (\d+) score cp (-?\d+)",
        output.getvalue(),
        re.MULTILINE
    )

    if matches:

        depth = int(matches[-1][0])
        score = int(matches[-1][1])

    else:

        depth = 0
        score = None

    return {
        "move": board.san(move),
        "depth": depth,
        "score": score,
        "nodes": stats["nodes"],
        "time": stats["time"],
        "tt_hits": stats["tt_hits"]
    }


# ----------------------------------------
# FIXED-DEPTH BENCHMARK
# ----------------------------------------

def fixed_depth_benchmark():

    results = {
        False: [],
        True: []
    }

    for round_number in range(4):

        order = (
            (False, True)
            if round_number % 2 == 0
            else (True, False)
        )

        print(f"\nROUND {round_number + 1}")
        print("=" * 45)

        for enabled in order:

            set_configuration(enabled)

            label = "OPTIMIZED" if enabled else "ORIGINAL"

            total_nodes = 0
            position_results = []

            start_wall = perf_counter()
            start_cpu = process_time()

            for name, board in positions.items():

                result = run_search(board)

                expected = EXPECTED_RESULTS[name]

                assert result["depth"] == 4

                assert (
                    result["move"],
                    result["score"],
                    result["nodes"]
                ) == expected, (
                    f"Search mismatch: {name}, {result}"
                )

                total_nodes += result["nodes"]

                position_results.append((name, result))

            wall_time = perf_counter() - start_wall
            cpu_time = process_time() - start_cpu

            assert total_nodes == EXPECTED_NODES

            nps = int(total_nodes / wall_time)

            results[enabled].append({
                "wall": wall_time,
                "cpu": cpu_time,
                "nps": nps
            })

            print(f"\n{label}")

            for name, result in position_results:

                print(
                    name,
                    "| Move:", result["move"],
                    "| Score:", result["score"],
                    "| Nodes:", result["nodes"]
                )

            print("Total nodes:", total_nodes)
            print("Wall time:", round(wall_time, 3))
            print("CPU time:", round(cpu_time, 3))
            print("NPS:", nps)

            if enabled:

                print(
                    "Pawn cache:",
                    pawn_structure.get_pawn_cache_stats()
                )

    print("\nFIXED-DEPTH BENCHMARK SUMMARY")
    print("=" * 45)

    for enabled in (False, True):

        label = "OPTIMIZED" if enabled else "ORIGINAL"

        wall = median(
            r["wall"] for r in results[enabled]
        )

        cpu = median(
            r["cpu"] for r in results[enabled]
        )

        print(f"\n{label}")

        print("Median wall time:", round(wall, 3))

        print("Median CPU time:", round(cpu, 3))

        print(
            "Median-time NPS:",
            int(EXPECTED_NODES / wall)
        )

    old_time = median(
        r["wall"] for r in results[False]
    )

    new_time = median(
        r["wall"] for r in results[True]
    )

    print(
        "\nOverall speed multiplier:",
        round(old_time / new_time, 3)
    )

    print(
        "Search time reduction:",
        round((1 - new_time / old_time) * 100, 2),
        "%"
    )

    print(
        "NPS improvement:",
        round((old_time / new_time - 1) * 100, 2),
        "%"
    )

    print("ALL FIXED-DEPTH CORRECTNESS TESTS PASSED")


# ----------------------------------------
# INDIVIDUAL OPTIMIZATION MICROBENCHMARKS
# ----------------------------------------

def individual_benchmark():

    rng = random.Random(42)

    boards = []

    for game in range(10):

        board = chess.Board()

        for move_number in range(60):

            if board.is_game_over():
                break

            board.push(
                rng.choice(list(board.legal_moves))
            )

            boards.append(board.copy(stack=False))

    cases = [
        (
            "Pawn structure caching",
            pawn_structure,
            "PAWN_CACHE_ENABLED",
            pawn_structure.pawn_structure_difference
        ),
        (
            "King safety",
            king_safety,
            "KING_SAFETY_OPTIMIZED",
            king_safety.king_safety_difference
        ),
        (
            "Mobility",
            mobility,
            "MOBILITY_OPTIMIZED",
            mobility.mobility_difference
        ),
        (
            "Piece map (complete evaluation)",
            evaluation,
            "PIECE_MAP_OPTIMIZED",
            evaluation.evaluate_position
        )
    ]

    print("\nINDIVIDUAL OPTIMIZATION BENCHMARK")
    print("=" * 45)

    print("Positions:", len(boards))
    print("Calls per measurement:", len(boards) * 12)

    for name, module, flag, function in cases:

        timings = {
            False: [],
            True: []
        }

        reference = None

        for round_number in range(4):

            order = (
                (False, True)
                if round_number % 2 == 0
                else (True, False)
            )

            for enabled in order:

                set_configuration(True)

                setattr(module, flag, enabled)

                start = perf_counter()

                scores = [
                    function(board)
                    for repetition in range(12)
                    for board in boards
                ]

                elapsed = perf_counter() - start

                timings[enabled].append(elapsed)

                if reference is None:

                    reference = scores

                else:

                    assert scores == reference, (
                        f"Score mismatch: {name}"
                    )

        original_time = median(timings[False])

        optimized_time = median(timings[True])

        print(f"\n{name}")

        print(
            "Original median:",
            round(original_time * 1000, 3),
            "ms"
        )

        print(
            "Optimized median:",
            round(optimized_time * 1000, 3),
            "ms"
        )

        print(
            "Speed multiplier:",
            round(original_time / optimized_time, 3)
        )

        print("Score equivalence: PASSED")

    print("\nALL INDIVIDUAL OPTIMIZATION TESTS PASSED")


# ----------------------------------------
# FIXED-TIME BENCHMARK
# ----------------------------------------

def fixed_time_benchmark():

    print("\nFIXED-TIME BENCHMARK")
    print("=" * 45)

    print("Time limit: 5 seconds per search")

    for index, (name, board) in enumerate(
        positions.items()
    ):

        print(f"\n{name}")

        order = (
            (False, True)
            if index % 2 == 0
            else (True, False)
        )

        for enabled in order:

            set_configuration(enabled)

            result = run_search(
                board,
                time_limit=5
            )

            label = (
                "OPTIMIZED"
                if enabled
                else "ORIGINAL"
            )

            print(
                label,
                "| Depth:", result["depth"],
                "| Move:", result["move"],
                "| Score:", result["score"],
                "| Nodes:", result["nodes"],
                "| Time:", result["time"]
            )

    print("\nALL FIXED-TIME BOARD INTEGRITY TESTS PASSED")


# ----------------------------------------
# MAIN PROGRAM
# ----------------------------------------

if __name__ == "__main__":

    try:

        fixed_depth_benchmark()

        individual_benchmark()

        fixed_time_benchmark()

        print("\n" + "=" * 45)

        print("ALL OPTIMIZATION BENCHMARKS COMPLETED")

        print("=" * 45)

    finally:

        set_configuration(True)
