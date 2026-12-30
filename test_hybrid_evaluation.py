import unittest
import chess

from unittest.mock import Mock, patch

from neural_network.hybrid_evaluation import (
    HybridEvaluator,
    DEFAULT_NEURAL_WEIGHT,
    EXPERIMENTAL_NEURAL_WEIGHT
)


class TestHybridEvaluation(unittest.TestCase):

    def setUp(self):

        self.board = chess.Board()

        self.neural = Mock()

        self.neural.evaluate.return_value = 0.5

    def test_default_weight(self):

        evaluator = HybridEvaluator()

        self.assertEqual(DEFAULT_NEURAL_WEIGHT, 0)

        self.assertEqual(evaluator.neural_weight, 0)

        self.assertEqual(evaluator.classical_weight, 100)

    def test_experimental_weight(self):

        self.assertEqual(EXPERIMENTAL_NEURAL_WEIGHT, 5)

    @patch(
        "neural_network.hybrid_evaluation.evaluate_position"
    )
    def test_classical_only(self, classical):

        classical.return_value = 100

        evaluator = HybridEvaluator(0, self.neural)

        self.assertEqual(
            evaluator.evaluate(self.board), 100
        )

        self.neural.evaluate.assert_not_called()

        classical.assert_called_once_with(self.board)

    @patch(
        "neural_network.hybrid_evaluation.evaluate_position"
    )
    def test_neural_only(self, classical):

        evaluator = HybridEvaluator(100, self.neural)

        self.assertEqual(
            evaluator.evaluate(self.board), 390
        )

        classical.assert_not_called()

        self.neural.evaluate.assert_called_once_with(
            self.board
        )

    @patch(
        "neural_network.hybrid_evaluation.evaluate_position"
    )
    def test_hybrid_weighting(self, classical):

        classical.return_value = 100

        evaluator = HybridEvaluator(10, self.neural)

        # 90% of 100 + 10% of 390 = 129

        self.assertEqual(
            evaluator.evaluate(self.board), 129
        )

    @patch(
        "neural_network.hybrid_evaluation.evaluate_position"
    )
    def test_negative_scores(self, classical):

        classical.return_value = -100

        self.neural.evaluate.return_value = -0.5

        evaluator = HybridEvaluator(10, self.neural)

        self.assertEqual(
            evaluator.evaluate(self.board), -129
        )

    def test_invalid_weights(self):

        for weight in (
            -1, 101, 5.5, "5", None, True
        ):

            with self.subTest(weight=weight):

                with self.assertRaises(ValueError):

                    HybridEvaluator(weight, self.neural)

    def test_integer_output(self):

        evaluator = HybridEvaluator(5, self.neural)

        self.assertIsInstance(
            evaluator.evaluate(self.board), int
        )

    def test_board_not_modified(self):

        before = self.board.fen()

        evaluator = HybridEvaluator(5, self.neural)

        evaluator.evaluate(self.board)

        self.assertEqual(
            self.board.fen(), before
        )

    def test_invalid_neural_prediction(self):

        self.neural.evaluate.return_value = float("nan")

        evaluator = HybridEvaluator(5, self.neural)

        with self.assertRaises(ValueError):

            evaluator.evaluate(self.board)


if __name__ == "__main__":
    unittest.main()
