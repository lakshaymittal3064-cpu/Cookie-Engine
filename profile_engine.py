
import chess
import cProfile
import pstats
import evaluation

from time import perf_counter
from iterative import iterative_deepening
from search_stats import get_stats


evaluation.KING_SAFETY_ENABLED = True
evaluation.MOBILITY_ENABLED = True
evaluation.PAWN_STRUCTURE_ENABLED = True


positions = {
    "Starting position": chess.Board(),

    "Regression position": chess.Board(),

    "Stockfish match continuation": chess.Board(),

    "Pawn-only endgame": chess.Board(
        "8/8/4k3/4p3/4P3/4K3/8/8 w - - 0 1"
    )
}


regression_moves = [
    "Nf3", "d5",
    "Nc3", "d4",
    "Nb5", "Nc6",
    "e3", "e5",
    "exd4", "exd4",
    "Qe2+", "Be6"
]


for move in regression_moves:

    positions["Regression position"].push_san(move)

    positions["Stockfish match continuation"].push_san(move)


for move in [
    "Ng5", "Qxg5",
    "Nxc7+", "Kd7",
    "Nxa8"
]:

    positions["Stockfish match continuation"].push_san(move)


def run_benchmark():

    total_nodes = 0

    start_time = perf_counter()

    for name, board in positions.items():

        print(f"\n{'=' * 45}")
        print(name)
        print("=" * 45)

        original_fen = board.fen()

        original_stack = list(board.move_stack)

        move = iterative_deepening(
            board,
            max_depth=4,
            uci_info=True
        )

        stats = get_stats()

        assert board.fen() == original_fen
        assert board.move_stack == original_stack
        assert move in board.legal_moves

        total_nodes += stats["nodes"]

        print("Best move:", board.san(move))
        print("Search stats:", stats)

    elapsed = perf_counter() - start_time

    print("\nTOTAL NODES:", total_nodes)
    print("TOTAL TIME:", round(elapsed, 3))
    print("AVERAGE NPS:", int(total_nodes / elapsed))

    print("ALL BOARD INTEGRITY TESTS PASSED")


if __name__ == "__main__":

    print("\nBASELINE BENCHMARK")
    print("=" * 45)

    run_benchmark()

    print("\nPROFILED BENCHMARK")
    print("=" * 45)

    profiler = cProfile.Profile()

    profiler.enable()

    try:
        run_benchmark()

    finally:
        profiler.disable()

    stats = pstats.Stats(profiler)

    stats.strip_dirs()

    print("\nTOP 25 FUNCTIONS BY INTERNAL TIME")
    print("=" * 45)

    stats.sort_stats("tottime").print_stats(25)

    print("\nTOP 25 FUNCTIONS BY CUMULATIVE TIME")
    print("=" * 45)

    stats.sort_stats("cumtime").print_stats(25)

    print("\nPROFILING COMPLETED")
