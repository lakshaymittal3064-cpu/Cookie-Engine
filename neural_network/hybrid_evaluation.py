from evaluation import evaluate_position

from neural_network.score_calibration import (
    neural_to_centipawns
)


DEFAULT_NEURAL_WEIGHT = 0

EXPERIMENTAL_NEURAL_WEIGHT = 5


def validate_neural_weight(weight):

    if type(weight) is not int:
        raise ValueError(
            "Neural weight must be an integer"
        )

    if not 0 <= weight <= 100:
        raise ValueError(
            "Neural weight must be between 0 and 100"
        )

    return weight


class HybridEvaluator:

    def __init__(
        self,
        neural_weight=DEFAULT_NEURAL_WEIGHT,
        neural_evaluator=None
    ):

        self._neural_weight = (
            validate_neural_weight(neural_weight)
        )

        self._neural_evaluator = None

        if self._neural_weight > 0:

            if neural_evaluator is None:

                from neural_network.numpy_inference import (
                    NumpyEvaluator
                )

                neural_evaluator = NumpyEvaluator()

            self._neural_evaluator = neural_evaluator

    @property
    def neural_weight(self):

        return self._neural_weight

    @property
    def classical_weight(self):

        return 100 - self._neural_weight

    def evaluate(self, board):

        # Classical mode has no neural inference overhead.

        if self._neural_weight == 0:

            return evaluate_position(board)

        neural_score = neural_to_centipawns(
            self._neural_evaluator.evaluate(board)
        )

        # Neural-only mode skips classical evaluation.

        if self._neural_weight == 100:

            return neural_score

        classical_score = evaluate_position(board)

        weighted_score = (
            classical_score * self.classical_weight
            + neural_score * self.neural_weight
        ) / 100.0

        return int(round(weighted_score))
