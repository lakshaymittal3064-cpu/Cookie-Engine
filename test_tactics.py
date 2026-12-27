
import chess
from iterative import iterative_deepening


def test_mate_in_one():

    board = chess.Board(
        "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"
    )

    move = iterative_deepening(board, 1)

    board.push(move)

    assert board.is_checkmate(), "Missed checkmate!"
    print("Mate in one: PASSED")


def test_free_queen():

    board = chess.Board(
        "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"
    )

    move = iterative_deepening(board, 1)

    assert move == chess.Move.from_uci("e4d5"), \
        "Missed free queen!"

    print("Free queen capture: PASSED")


def test_poisoned_capture():

    board = chess.Board(
        "3r2k1/8/8/3p4/8/8/8/3Q2K1 w - - 0 1"
    )

    move = iterative_deepening(board, 1)

    assert move != chess.Move.from_uci("d1d5"), \
        "Fell for poisoned capture!"

    print("Poisoned capture avoidance: PASSED")


def test_stalemate():

    board = chess.Board(
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
    )

    move = iterative_deepening(board, 1)

    assert move is None, "Failed to recognize stalemate!"

    print("Stalemate recognition: PASSED")


if __name__ == "__main__":

    test_mate_in_one()
    test_free_queen()
    test_poisoned_capture()
    test_stalemate()

    print("\nALL TACTICAL TESTS PASSED")
