import unittest
import chess

from unittest.mock import Mock, patch

from evaluation import evaluate_position as classical

from search_evaluation import (
    evaluate_position,
    use_search_evaluator,
    experimental_evaluation_active,
    clear_search_memory
)

from search import negamax, find_best_move

from quiescence import quiescence

from transposition import (
    position_key,
    store,
    probe,
    EXACT
)

from search_timer import SearchTimeout, create_deadline


class TestSearchEvaluation(unittest.TestCase):

    def setUp(self):

        clear_search_memory()

        self.board = chess.Board()

        self.model = Mock()

        self.model.evaluate.return_value = 123

    def tearDown(self):

        clear_search_memory()

    def test_default_classical(self):

        self.assertFalse(
            experimental_evaluation_active()
        )

        self.assertEqual(
            evaluate_position(self.board),
            classical(self.board)
        )

    def test_experimental_session(self):

        with use_search_evaluator(self.model):

            self.assertTrue(
                experimental_evaluation_active()
            )

            self.assertEqual(
                evaluate_position(self.board), 123
            )

        self.assertFalse(
            experimental_evaluation_active()
        )

    def test_classical_restored(self):

        with use_search_evaluator(self.model):

            evaluate_position(self.board)

        self.assertEqual(
            evaluate_position(self.board),
            classical(self.board)
        )

        self.model.evaluate.assert_called_once()

    def test_quiescence_integration(self):

        with use_search_evaluator(self.model):

            score = quiescence(
                self.board,
                float("-inf"),
                float("inf")
            )

        self.assertEqual(score, 123)

        self.model.evaluate.assert_called()

    def test_negamax_leaf_integration(self):

        with use_search_evaluator(self.model):

            score = negamax(
                self.board, 0,
                float("-inf"),
                float("inf")
            )

        self.assertEqual(score, 123)

    def test_root_search_integration(self):

        before = self.board.fen()

        with use_search_evaluator(self.model):

            move, score = find_best_move(
                self.board,
                depth=1,
                return_score=True
            )

        self.assertIn(move, self.board.legal_moves)

        self.assertEqual(score, -123)

        self.assertEqual(self.board.fen(), before)

    @patch("search.NULL_MOVE_ENABLED", True)
    @patch("search.quiescence", return_value=0)
    def test_null_move_integration(self, qsearch):

        before = self.board.fen()

        with use_search_evaluator(self.model):

            score = negamax(
                self.board, 3, -1, 0
            )

        self.assertEqual(score, 0)

        self.model.evaluate.assert_called_once()

        qsearch.assert_called_once()

        self.assertEqual(self.board.fen(), before)

    def test_transposition_isolation(self):

        key = position_key(self.board)

        move = chess.Move.from_uci("e2e4")

        store(key, 1, 999, EXACT, move)

        self.assertIsNotNone(probe(key))

        with use_search_evaluator(self.model):

            self.assertIsNone(probe(key))

            store(key, 1, 123, EXACT, move)

            self.assertIsNotNone(probe(key))

        self.assertIsNone(probe(key))

    def test_exception_cleanup(self):

        with self.assertRaises(RuntimeError):

            with use_search_evaluator(self.model):

                raise RuntimeError("Simulated failure")

        self.assertFalse(
            experimental_evaluation_active()
        )

        self.assertEqual(
            evaluate_position(self.board),
            classical(self.board)
        )

    def test_timeout_cleanup(self):

        before = self.board.fen()

        with self.assertRaises(SearchTimeout):

            with use_search_evaluator(self.model):

                find_best_move(
                    self.board,
                    depth=3,
                    deadline=create_deadline(-1)
                )

        self.assertEqual(self.board.fen(), before)

        self.assertFalse(
            experimental_evaluation_active()
        )

    def test_checkmate_preserved(self):

        board = chess.Board(
            "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"
        )

        self.assertTrue(board.is_checkmate())

        with use_search_evaluator(self.model):

            score = negamax(
                board, 1,
                float("-inf"),
                float("inf")
            )

        self.assertEqual(score, -100000)

        self.model.evaluate.assert_not_called()

    def test_draw_preserved(self):

        board = chess.Board(
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1"
        )

        self.assertTrue(board.is_game_over())

        with use_search_evaluator(self.model):

            score = negamax(
                board, 1,
                float("-inf"),
                float("inf")
            )

        self.assertEqual(score, 0)

        self.model.evaluate.assert_not_called()

    def test_invalid_evaluator(self):

        with self.assertRaises(TypeError):

            with use_search_evaluator(object()):

                pass

    def test_nested_sessions_rejected(self):

        with use_search_evaluator(self.model):

            with self.assertRaises(RuntimeError):

                with use_search_evaluator(self.model):

                    pass

            self.assertTrue(
                experimental_evaluation_active()
            )


if __name__ == "__main__":
    unittest.main()
