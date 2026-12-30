import unittest
import chess

from unittest.mock import Mock, patch
from contextlib import nullcontext

from search import find_best_move, negamax
from quiescence import quiescence

from search_evaluation import (
    use_search_evaluator,
    clear_search_memory,
    experimental_evaluation_active
)

from search_timer import SearchTimeout

from transposition import position_key, probe


GAME_MOVES = '''
Nc3 Nf6
d4 e6
e4 Bb4
e5 Bxc3+
bxc3 Nd5
Qg4 Kf8
Bg5 Qe8
c4 Nb4
Bd3 h6
Bf4 Nxd3+
cxd3 g5
Be3 Nc6
Nf3 Nb4
O-O Nxd3
Qe4 Nb4
a3 Nc6
d5 Ne7
Qd4 Kg8
Qc5 Qd8
Rfd1 exd5
cxd5 d6
exd6 cxd6
Qb5 Nf5
Bd4 Nxd4
Nxd4 a6
Qd3 Qf6
Re1 Bg4
Rac1 Bh5
Rc7 Bg6
Qc3 Rb8
Ree7 b6
Rc8+ Rxc8
Qxc8+ Kh7
Rxf7+ Bxf7
Qc4 Re8
Qd3+ Bg6
Qc3 Qxd4
Qc7+ Kg8
Qc1 Be4
Qe1 Rf8
Qe2 Rc8
h4 Bxd5
Qf1 Qxh4
Qb1 Be4
Qb3+ d5
Qe3 Rc2
f3 Qg3
Kf1 Bd3+
Qxd3 Qf2#
'''.split()


CRITICAL_FEN = (
    "1r4kr/2R1Rp2/pp1p1qbp/3P2p1/"
    "3N4/P1Q5/5PPP/6K1 w - - 0 32"
)


def replay_game(plies):

    board = chess.Board()

    for san in GAME_MOVES[:plies]:

        board.push_san(san)

    return board


class TestGame2Regression(unittest.TestCase):

    def setUp(self):

        clear_search_memory()

    def tearDown(self):

        clear_search_memory()

    def test_complete_game(self):

        board = replay_game(98)

        self.assertEqual(len(board.move_stack), 98)

        self.assertTrue(board.is_checkmate())

        self.assertEqual(board.result(), "0-1")

    def test_critical_position(self):

        board = replay_game(62)

        self.assertEqual(board.fen(), CRITICAL_FEN)

        self.assertTrue(board.is_valid())

    def test_original_move_is_legal(self):

        board = replay_game(62)

        move = board.parse_san("Rc8+")

        self.assertIn(move, board.legal_moves)

    def test_back_rank_mate(self):

        board = replay_game(74)

        board.push_san("Qxd4")

        board.push_san("Re1#")

        self.assertTrue(board.is_checkmate())

        self.assertEqual(board.result(), "0-1")

    def test_search_finds_back_rank_mate(self):

        board = replay_game(74)

        board.push_san("Qxd4")

        model = Mock()

        model.evaluate.return_value = 123

        for evaluator in (None, model):

            with self.subTest(
                experimental=evaluator is not None
            ):

                context = (
                    nullcontext()
                    if evaluator is None
                    else use_search_evaluator(evaluator)
                )

                with context:

                    move, score = find_best_move(
                        board,
                        depth=1,
                        return_score=True
                    )

                self.assertEqual(score, 99999)

                result = board.copy()

                result.push(move)

                self.assertTrue(result.is_checkmate())

    def test_critical_position_search_preserved(self):

        board = replay_game(62)

        before = board.fen()

        stack = list(board.move_stack)

        move, score = find_best_move(
            board,
            depth=2,
            return_score=True
        )

        self.assertIn(move, board.legal_moves)

        self.assertEqual(board.fen(), before)

        self.assertEqual(board.move_stack, stack)

    def test_timeout_after_root_push(self):

        board = replay_game(62)

        before = board.fen()

        stack = list(board.move_stack)

        with patch(
            "search.check_time",
            side_effect=[None, SearchTimeout()]
        ):

            with self.assertRaises(SearchTimeout):

                find_best_move(board, depth=2)

        self.assertEqual(board.fen(), before)

        self.assertEqual(board.move_stack, stack)

    def test_quiescence_timeout_restoration(self):

        board = chess.Board(
            "4k3/8/8/3r4/3Q4/8/8/4K3 w - - 0 1"
        )

        self.assertTrue(board.is_valid())

        before = board.fen()

        stack = list(board.move_stack)

        with patch(
            "quiescence.check_time",
            side_effect=[None, SearchTimeout()]
        ):

            with self.assertRaises(SearchTimeout):

                quiescence(
                    board,
                    float("-inf"),
                    float("inf")
                )

        self.assertEqual(board.fen(), before)

        self.assertEqual(board.move_stack, stack)

    def test_real_search_tt_isolation(self):

        board = chess.Board()

        key = position_key(board)

        negamax(
            board, 1,
            float("-inf"),
            float("inf")
        )

        self.assertIsNotNone(probe(key))

        evaluator = Mock()

        evaluator.evaluate.return_value = 123

        with use_search_evaluator(evaluator):

            self.assertIsNone(probe(key))

            negamax(
                board, 1,
                float("-inf"),
                float("inf")
            )

            self.assertIsNotNone(probe(key))

        self.assertIsNone(probe(key))

        self.assertFalse(
            experimental_evaluation_active()
        )


if __name__ == "__main__":

    unittest.main()
