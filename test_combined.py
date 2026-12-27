
import sys
from pathlib import Path

engine_path = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(engine_path))

import chess
import search

from iterative import iterative_deepening
from search_stats import get_stats


print("Engine folder:", engine_path)


positions = {
    "Starting position": chess.Board(),

    "Regression position": chess.Board(),

    "Middlegame position": chess.Board(),

    "Pawn-only endgame": chess.Board(
        "8/8/4k3/4p3/4P3/4K3/8/8 w - - 0 1"
    )
}


for move in [
    "Nf3", "d5",
    "Nc3", "d4",
    "Nb5", "Nc6",
    "e3", "e5",
    "exd4", "exd4",
    "Qe2+", "Be6"
]:
    positions["Regression position"].push_san(move)


for move in [
    "e4", "e5",
    "Nf3", "Nc6",
    "Bb5", "a6",
    "Ba4", "Nf6",
    "O-O", "Be7",
    "Re1", "b5",
    "Bb3", "d6",
    "c3", "O-O"
]:
    positions["Middlegame position"].push_san(move)


for name, board in positions.items():

    print(f"\n{'=' * 45}")
    print(name)
    print("=" * 45)

    original_fen = board.fen()
    original_stack = list(board.move_stack)

    for mode in ["Fixed depth", "Fixed time"]:

        print(f"\n--- {mode} ---")

        if hasattr(search, "null_move_stats"):
            search.null_move_stats.update(
                attempts=0,
                cutoffs=0
            )

        if hasattr(search, "lmr_stats"):
            search.lmr_stats.update(
                reductions=0,
                researches=0
            )

        if mode == "Fixed depth":

            move = iterative_deepening(
                board,
                max_depth=5,
                uci_info=True
            )

        else:

            move = iterative_deepening(
                board,
                max_depth=64,
                time_limit=5,
                uci_info=True
            )

        print("Best move:", board.san(move))
        print("Search stats:", get_stats())

        if hasattr(search, "null_move_stats"):
            print("NMP:", search.null_move_stats)

        if hasattr(search, "lmr_stats"):
            print("LMR:", search.lmr_stats)

        assert board.fen() == original_fen
        assert board.move_stack == original_stack
        assert move in board.legal_moves


print("\nALL BOARD INTEGRITY TESTS PASSED")
