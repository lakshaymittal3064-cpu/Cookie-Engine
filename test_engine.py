
import chess
import time
from iterative import iterative_deepening


def test_board_integrity():

    board = chess.Board()

    original_fen = board.fen()
    original_stack = list(board.move_stack)

    start_time = time.perf_counter()

    best_move = iterative_deepening(
        board,
        max_depth=64,
        verbose=True,
        time_limit=5
    )

    elapsed = time.perf_counter() - start_time

    print("\n--- TEST RESULTS ---")

    assert board.fen() == original_fen, "Board changed!"
    print("Board integrity: PASSED")

    assert board.move_stack == original_stack, "Move history changed!"
    print("Move history: PASSED")

    assert best_move in board.legal_moves, "Illegal move!"
    print("Legal move test: PASSED")

    assert elapsed <= 5.5, "Time limit exceeded!"
    print("Time management: PASSED")

    print("Best move:", best_move)
    print("Thinking time:", round(elapsed, 3), "seconds")

    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    test_board_integrity()
