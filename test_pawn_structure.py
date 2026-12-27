
import chess
import evaluation

from iterative import iterative_deepening
from search_stats import get_stats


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

evaluation.KING_SAFETY_ENABLED = True
evaluation.MOBILITY_ENABLED = True

original_setting = evaluation.PAWN_STRUCTURE_ENABLED

try:

    for name, board in positions.items():

        print(f"\n{'=' * 45}")
        print(name)
        print("=" * 45)

        original_fen = board.fen()
        original_stack = list(board.move_stack)

        print(
            "Side to move:",
            "White" if board.turn else "Black"
        )

        for enabled in [False, True]:

            evaluation.PAWN_STRUCTURE_ENABLED = enabled

            print(f"\nPawn structure enabled: {enabled}")

            print(
                "Static evaluation:",
                evaluation.evaluate_position(board)
            )

            for mode in ["Fixed depth", "Fixed time"]:

                print(f"\n--- {mode} ---")

                if mode == "Fixed depth":

                    move = iterative_deepening(
                        board,
                        max_depth=4,
                        uci_info=True
                    )

                else:

                    move = iterative_deepening(
                        board,
                        max_depth=64,
                        time_limit=5,
                        uci_info=True
                    )

                assert board.fen() == original_fen
                assert board.move_stack == original_stack
                assert move in board.legal_moves

                print("Best move:", board.san(move))
                print("Search stats:", get_stats())

finally:

    evaluation.PAWN_STRUCTURE_ENABLED = original_setting


print("\nALL BOARD INTEGRITY TESTS PASSED")
