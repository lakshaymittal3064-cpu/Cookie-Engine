
import chess
import random
import evaluation

from piece_map_optimization import fast_piece_map


rng = random.Random(42)

positions = [
    chess.Board(),

    chess.Board(
        "8/8/4k3/4p3/4P3/4K3/8/8 w - - 0 1"
    ),

    chess.Board(
        "7k/3p4/8/8/3N4/8/8/K7 w - - 0 1"
    )
]


# Test a promoted piece
promotion_board = chess.Board(
    "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1"
)

promotion_board.push_san("a8=Q+")

positions.append(promotion_board)


# Generate random legal positions
for game in range(20):

    board = chess.Board()

    for move_number in range(60):

        if board.is_game_over():
            break

        move = rng.choice(list(board.legal_moves))

        board.push(move)

        positions.append(board.copy(stack=False))


map_comparisons = 0
score_comparisons = 0

original_setting = evaluation.PIECE_MAP_OPTIMIZED


try:

    for board in positions:

        for position in (board, board.mirror()):

            original_fen = position.fen()

            original_stack = list(position.move_stack)

            # Compare piece maps
            old_map = position.piece_map()

            new_map = fast_piece_map(position)

            assert old_map == new_map, (
                f"Piece map mismatch: {position.fen()}"
            )

            map_comparisons += 1

            # Compare complete evaluation
            evaluation.PIECE_MAP_OPTIMIZED = False

            old_score = evaluation.evaluate_position(position)

            evaluation.PIECE_MAP_OPTIMIZED = True

            new_score = evaluation.evaluate_position(position)

            assert old_score == new_score, (
                f"Evaluation mismatch: {position.fen()}, "
                f"Old: {old_score}, New: {new_score}"
            )

            score_comparisons += 1

            # Verify board integrity
            assert position.fen() == original_fen

            assert position.move_stack == original_stack

finally:

    evaluation.PIECE_MAP_OPTIMIZED = original_setting


print("Positions tested:", len(positions))

print("Piece map comparisons:", map_comparisons)

print("Evaluation comparisons:", score_comparisons)

print("ALL PIECE MAP OPTIMIZATION TESTS PASSED")
