import unittest

from neural_network.score_calibration import (
    neural_to_centipawns,
    CALIBRATION_SCALE,
    MAX_NEURAL_CP
)


class TestNeuralCalibration(unittest.TestCase):

    def test_calibration_scale(self):
        self.assertEqual(CALIBRATION_SCALE, 710.0)

    def test_zero(self):
        self.assertEqual(neural_to_centipawns(0), 0)

    def test_known_scores(self):
        examples = {
            0.25: 181,
            0.50: 390,
            0.75: 691,
            0.90: 1045,
            0.99: 1879
        }

        for prediction, expected in examples.items():
            with self.subTest(prediction=prediction):
                self.assertEqual(
                    neural_to_centipawns(prediction),
                    expected
                )

    def test_symmetry(self):
        for i in range(101):
            value = i / 100.0

            self.assertEqual(
                neural_to_centipawns(-value),
                -neural_to_centipawns(value)
            )

    def test_monotonicity(self):
        values = [
            neural_to_centipawns(i / 1000.0)
            for i in range(-1000, 1001)
        ]

        self.assertEqual(values, sorted(values))

    def test_score_limits(self):
        self.assertEqual(
            neural_to_centipawns(1.0),
            MAX_NEURAL_CP
        )

        self.assertEqual(
            neural_to_centipawns(-1.0),
            -MAX_NEURAL_CP
        )

    def test_invalid_predictions(self):
        for value in (
            float("nan"),
            float("inf"),
            float("-inf"),
            1.01,
            -1.01
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    neural_to_centipawns(value)

    def test_integer_output(self):
        self.assertIsInstance(
            neural_to_centipawns(0.5),
            int
        )


if __name__ == "__main__":
    unittest.main()
