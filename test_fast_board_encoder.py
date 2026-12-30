import unittest
import random

import chess
import numpy as np

from neural_network.board_encoder import (
    encode_board
)

from neural_network.fast_board_encoder import (
    encode_board_numpy,
    encode_flat_numpy,
    encode_fen_numpy
)


class TestFastBoardEncoder(unittest.TestCase):

    def assert_parity(self, board):

        before = board.fen(en_passant="fen")

        stack = list(board.move_stack)

        reference = encode_board(board).numpy()

        optimized = encode_board_numpy(board)

        np.testing.assert_array_equal(
            reference,
            optimized
        )

        self.assertEqual(
            board.fen(en_passant="fen"), before
        )

        self.assertEqual(board.move_stack, stack)

    def test_starting_position(self):

        self.assert_parity(chess.Board())

    def test_random_legal_positions(self):

        rng = random.Random(53)

        count = 0

        for game in range(10):

            board = chess.Board()

            for ply in range(50):

                if board.is_game_over():
                    break

                board.push(
                    rng.choice(list(board.legal_moves))
                )

                self.assert_parity(board)

                count += 1

        self.assertGreater(count, 400)

    def test_special_positions(self):

        fens = (
            "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 150 80",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1",
            "k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "4k3/P7/8/8/8/8/7p/4K3 w - - 99 1"
        )

        for fen in fens:

            with self.subTest(fen=fen):

                self.assert_parity(chess.Board(fen))

    def test_real_game_position(self):

        board = chess.Board(
            "1r4kr/2R1Rp2/pp1p1qbp/3P2p1/"
            "3N4/P1Q5/5PPP/6K1 w - - 0 32"
        )

        self.assert_parity(board)

    def test_memory_layout(self):

        encoded = encode_board_numpy(chess.Board())

        self.assertEqual(encoded.shape, (18, 8, 8))

        self.assertEqual(encoded.dtype, np.float32)

        self.assertTrue(encoded.flags.c_contiguous)

    def test_flat_encoding(self):

        board = chess.Board()

        flattened = encode_flat_numpy(board)

        self.assertEqual(flattened.shape, (1152,))

        np.testing.assert_array_equal(
            flattened,
            encode_board(board).numpy().reshape(1152)
        )

    def test_fen_encoding(self):

        np.testing.assert_array_equal(
            encode_fen_numpy(chess.STARTING_FEN),
            encode_board_numpy(chess.Board())
        )

    def test_invalid_board_rejected(self):

        for board in (
            chess.Board(None),
            chess.Board.from_chess960_pos(518)
        ):

            with self.assertRaises(ValueError):

                encode_board_numpy(board)


if __name__ == "__main__":

    unittest.main()
