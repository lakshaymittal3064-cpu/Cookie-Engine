
import chess
import random

from mobility import (
    enemy_pawn_attack_mask,
    fast_enemy_pawn_attack_mask,
    total_mobility_score,
    optimized_mobility_score
)


rng = random.Random(42)

positions = [
    chess.Board(),

    chess.Board(
        "8/8/4k3/4p3/4P3/4K3/8/8 w - - 0 1"
    ),

    chess.Board(
        "7k/3p4/8/8/3N4/8/8/K7 w - - 0 1"
    ),

    chess.Board(
        "8/7k/8/8/1P1P4/2B5/1P1P4/K7 w - - 0 1"
    ),

    chess.Board(
        "7k/p6p/8/8/8/8/P6P/K7 w - - 0 1"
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

            # Verify pawn attack masks
            old_mask = enemy_pawn_attack_mask(
                position, color
            )

            new_mask = fast_enemy_pawn_attack_mask(
                position, color
            )

            assert old_mask == new_mask, (
                f"Pawn attack mismatch: "
                f"{position.fen()}, Color: {color}"
            )

            # Verify mobility scores
            old_score = total_mobility_score(
                position, color
            )

            new_score = optimized_mobility_score(
                position, color
            )

            assert old_score == new_score, (
                f"Mobility mismatch: {position.fen()}, "
                f"Color: {color}, "
                f"Old: {old_score}, "
                f"New: {new_score}"
            )

            comparisons += 1

        assert position.fen() == original_fen


print("Positions tested:", len(positions))

print("Pawn attack mask comparisons:", comparisons)

print("Mobility score comparisons:", comparisons)

print("ALL MOBILITY OPTIMIZATION TESTS PASSED")
