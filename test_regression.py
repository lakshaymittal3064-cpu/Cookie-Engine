
import chess
from search import find_best_move

board = chess.Board()

moves = [
    "Nf3", "d5",
    "Nc3", "d4",
    "Nb5", "Nc6",
    "e3", "e5",
    "exd4", "exd4",
    "Qe2+", "Be6"
]

for move in moves:
    board.push_san(move)

print("Original match position:")
print(board)

for depth in range(1, 5):

    move, score = find_best_move(
        board,
        depth=depth,
        return_score=True
    )

    print(
        f"Depth {depth}: "
        f"{board.san(move)}, "
        f"Score: {score / 100:.2f}"
    )

    if move.uci() == "f3g5":
        print("WARNING: Original tactical mistake repeated!")
    else:
        print("Original mistake avoided.")

print("\n--- DETAILED TACTICAL ANALYSIS ---")

for candidate in ["d3", "Ng5"]:

    board.push_san(candidate)

    try:
        reply, score = find_best_move(
            board,
            depth=3,
            return_score=True
        )

        print(f"\nWhite plays: {candidate}")
        print(f"Black's best reply: {board.san(reply)}")
        print(f"White's evaluation: {-score / 100:.2f}")

    finally:
        board.pop()

print("\n--- FORCED MOVE ANALYSIS ---")

from transposition import get_pv

board.push_san("Ng5")

for black_move in ["Qe7", "Qxg5"]:

    board.push_san(black_move)

    try:
        print(f"\nBlack plays: {black_move}")

        for depth in range(1, 4):

            move, score = find_best_move(
                board,
                depth=depth,
                return_score=True
            )

            pv = get_pv(board, move, depth)

            print(
                f"Depth {depth}: "
                f"Best move: {board.san(move)}, "
                f"White evaluation: {score / 100:.2f}, "
                f"PV: {' '.join(pv)}"
            )

    finally:
        board.pop()

board.pop()

print("\n--- DEEP TACTICAL INVESTIGATION ---")

from iterative import iterative_deepening

positions = [
    (
        "After Ng5 Qxg5",
        ["Ng5", "Qxg5"]
    ),
    (
        "Actual Stockfish match continuation",
        ["Ng5", "Qxg5", "Nxc7+", "Kd7", "Nxa8"]
    ),
    (
        "Cookie's predicted continuation",
        ["Ng5", "Qxg5", "Nxc7+", "Kd8", "Nxa8"]
    )
]

for name, moves in positions:

    test_board = board.copy()

    for move in moves:
        test_board.push_san(move)

    print(f"\nPosition: {name}")
    print(test_board)

    print(
        "Side to move:",
        "White" if test_board.turn else "Black"
    )

    best_move = iterative_deepening(
        test_board,
        max_depth=8,
        time_limit=15,
        uci_info=True
    )

    print("Best move:", test_board.san(best_move))


