import unittest
import chess

from unittest.mock import Mock

from neural_network.evaluation_cache import (
    CachedNeuralEvaluator,
    neural_position_key,
    DEFAULT_CACHE_CAPACITY
)


class TestNeuralEvaluationCache(unittest.TestCase):

    def setUp(self):

        self.board = chess.Board()

        self.model = Mock()

        self.model.evaluate.return_value = 0.5

    def test_default_capacity(self):

        cache = CachedNeuralEvaluator(self.model)

        self.assertEqual(cache.capacity, 65536)

        self.assertEqual(
            cache.capacity,
            DEFAULT_CACHE_CAPACITY
        )

    def test_cache_hit(self):

        cache = CachedNeuralEvaluator(self.model)

        self.assertEqual(cache.evaluate(self.board), 0.5)

        self.assertEqual(cache.evaluate(self.board), 0.5)

        self.model.evaluate.assert_called_once()

        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.misses, 1)
        self.assertEqual(cache.hit_rate, 0.5)

    def test_piece_placement(self):

        other = self.board.copy()

        other.push_uci("e2e4")

        self.assertNotEqual(
            neural_position_key(self.board),
            neural_position_key(other)
        )

    def test_side_to_move(self):

        other = self.board.copy()

        other.turn = chess.BLACK

        self.assertNotEqual(
            neural_position_key(self.board),
            neural_position_key(other)
        )

    def test_castling_rights(self):

        other = self.board.copy()

        other.castling_rights = 0

        self.assertNotEqual(
            neural_position_key(self.board),
            neural_position_key(other)
        )

    def test_halfmove_clock(self):

        other = self.board.copy()

        other.halfmove_clock = 50

        self.assertNotEqual(
            neural_position_key(self.board),
            neural_position_key(other)
        )

    def test_saturated_halfmove_clock(self):

        first = self.board.copy()
        second = self.board.copy()

        first.halfmove_clock = 100
        second.halfmove_clock = 150

        self.assertEqual(
            neural_position_key(first),
            neural_position_key(second)
        )

    def test_fullmove_number_ignored(self):

        other = self.board.copy()

        other.fullmove_number = 80

        self.assertEqual(
            neural_position_key(self.board),
            neural_position_key(other)
        )

    def test_legal_en_passant(self):

        first = chess.Board(
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"
        )

        second = first.copy()

        second.ep_square = None

        self.assertNotEqual(
            neural_position_key(first),
            neural_position_key(second)
        )

    def test_illegal_en_passant_ignored(self):

        first = chess.Board(
            "k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"
        )

        second = first.copy()

        second.ep_square = None

        self.assertEqual(
            neural_position_key(first),
            neural_position_key(second)
        )

    def test_lru_eviction(self):

        cache = CachedNeuralEvaluator(
            self.model, capacity=2
        )

        first = self.board.copy()

        second = self.board.copy()
        second.push_uci("e2e4")

        third = self.board.copy()
        third.push_uci("d2d4")

        cache.evaluate(first)
        cache.evaluate(second)

        cache.evaluate(first)

        cache.evaluate(third)

        self.assertEqual(cache.size, 2)
        self.assertEqual(cache.evictions, 1)

        cache.evaluate(first)

        self.assertEqual(cache.hits, 2)

        cache.evaluate(second)

        self.assertEqual(cache.misses, 4)
        self.assertEqual(cache.evictions, 2)

    def test_disabled_cache(self):

        cache = CachedNeuralEvaluator(
            self.model, capacity=0
        )

        cache.evaluate(self.board)
        cache.evaluate(self.board)

        self.assertEqual(cache.size, 0)
        self.assertEqual(cache.hits, 0)
        self.assertEqual(cache.misses, 2)

    def test_clear(self):

        cache = CachedNeuralEvaluator(self.model)

        cache.evaluate(self.board)
        cache.evaluate(self.board)

        cache.clear()

        self.assertEqual(cache.size, 0)
        self.assertEqual(cache.hits, 0)
        self.assertEqual(cache.misses, 0)
        self.assertEqual(cache.evictions, 0)

    def test_invalid_capacity(self):

        for value in (-1, 2.5, True, None, "100"):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    CachedNeuralEvaluator(
                        self.model, capacity=value
                    )

    def test_invalid_board(self):

        cache = CachedNeuralEvaluator(self.model)

        for board in (
            chess.Board(None),
            chess.Board.from_chess960_pos(518)
        ):

            with self.assertRaises(ValueError):

                cache.evaluate(board)

        self.model.evaluate.assert_not_called()

    def test_invalid_prediction_not_cached(self):

        cache = CachedNeuralEvaluator(self.model)

        self.model.evaluate.return_value = float("nan")

        with self.assertRaises(ValueError):

            cache.evaluate(self.board)

        self.assertEqual(cache.size, 0)

    def test_separate_model_caches(self):

        other_model = Mock()

        other_model.evaluate.return_value = -0.5

        first = CachedNeuralEvaluator(self.model)

        second = CachedNeuralEvaluator(other_model)

        self.assertEqual(first.evaluate(self.board), 0.5)

        self.assertEqual(second.evaluate(self.board), -0.5)


if __name__ == "__main__":
    unittest.main()
