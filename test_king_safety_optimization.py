
import chess
import random

from king_safety import (
    king_safety_score,
    optimized_king_safety_score
)


rng = random.Random(42)

positions = [
    chess.Board(),

    chess.Board(
        "8/8/4k3/4p3/4P3/4K3/8/8 w - - 0 1"
    ),

    chess.Board(
        "q6k/8/8/8/8/4K3/8/8 w - - 0 1"
    ),

    chess.Board(
        "k4r2/8/8/8/8/8/8/6K1 w - - 0 1"
    )
]


# Generate random legal positions
for game in range(20):

    board = chess.Board()

    for move_number in range(60):

        if board.is_game_over():
            break

        move = rng.choice(list(board.legal_moves))

        board.push(move)

        positions.append(board.copy(stack=False))


comparisons = 0


for board in positions:

    for position in (board, board.mirror()):

        original_fen = position.fen()

        for color in (chess.WHITE, chess.BLACK):

            old_score = king_safety_score(position, color)

            new_score = optimized_king_safety_score(
                position, color
            )

            assert old_score == new_score, (
                f"Mismatch: {position.fen()}, "
                f"Color: {color}, "
                f"Old: {old_score}, "
                f"New: {new_score}"
            )

            comparisons += 1

        assert position.fen() == original_fen


print("Positions tested:", len(positions))

print("Score comparisons:", comparisons)

print("ALL KING SAFETY OPTIMIZATION TESTS PASSED")
