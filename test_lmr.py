
import chess
import search

from iterative import iterative_deepening
from search_stats import get_stats


positions = {
    "Starting position": chess.Board(),

    "Regression position": chess.Board(),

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


search.NULL_MOVE_ENABLED = True


for name, board in positions.items():

    print(f"\n--- {name} ---")

    original_fen = board.fen()
    original_stack = list(board.move_stack)

    for enabled in [False, True]:

        search.LMR_ENABLED = enabled

        search.lmr_stats.update(
            reductions=0,
            researches=0
        )

        print(f"\nLMR enabled: {enabled}")

        move = iterative_deepening(
            board,
            max_depth=5,
            uci_info=True
        )

        print("Best move:", board.san(move))
        print("Search stats:", get_stats())
        print("LMR stats:", search.lmr_stats)

        assert board.fen() == original_fen
        assert board.move_stack == original_stack
        assert move in board.legal_moves

        if not enabled or name == "Pawn-only endgame":
            assert search.lmr_stats["reductions"] == 0


print("\nBOARD INTEGRITY TESTS PASSED")
