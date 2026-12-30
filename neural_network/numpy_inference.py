
import chess
import numpy as np

from neural_network.fast_board_encoder import (
    encode_board_numpy
)

from neural_network.inference import (
    NeuralEvaluator,
    DEFAULT_MODEL_PATH,
    DEFAULT_MANIFEST_PATH
)


NUMPY_INFERENCE_VERSION = 1

INPUT_SHAPE = (18, 8, 8)

INPUT_FEATURES = 1152

EXPECTED_PARAMETERS = 332225

EXPECTED_LAYER_SHAPES = (

    ((256, 1152), (256,)),

    ((128, 256), (128,)),

    ((32, 128), (32,)),

    ((1, 32), (1,))

)


class NumpyEvaluator:

    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        manifest_path=DEFAULT_MANIFEST_PATH
    ):

        reference = NeuralEvaluator(

            model_path=model_path,

            manifest_path=manifest_path

        )

        self.metadata = reference.get_metadata()

        exported_layers = (
            reference.export_linear_parameters()
        )

        self._layers = []

        self._initialize_layers(
            exported_layers
        )

        self.metadata.update({

            "backend": "numpy",

            "numpy_version": str(np.__version__),

            "numpy_inference_version": (
                NUMPY_INFERENCE_VERSION
            ),

            "parameter_bytes": self.memory_bytes()

        })


    def _initialize_layers(self, layers):

        if len(layers) != 4:

            raise RuntimeError(
                "Unexpected number of linear layers"
            )

        parameter_count = 0

        for index, (weights, biases) in enumerate(
            layers
        ):

            expected_w, expected_b = (
                EXPECTED_LAYER_SHAPES[index]
            )

            if weights.shape != expected_w:

                raise RuntimeError(
                    f"Invalid weight shape: layer {index}"
                )

            if biases.shape != expected_b:

                raise RuntimeError(
                    f"Invalid bias shape: layer {index}"
                )

            weights = np.ascontiguousarray(
                weights,
                dtype=np.float32
            )

            biases = np.ascontiguousarray(
                biases,
                dtype=np.float32
            )

            if not np.isfinite(weights).all():

                raise RuntimeError(
                    "Non-finite model weights"
                )

            if not np.isfinite(biases).all():

                raise RuntimeError(
                    "Non-finite model biases"
                )

            parameter_count += (
                weights.size + biases.size
            )

            # Prevent accidental modification.

            weights.setflags(write=False)

            biases.setflags(write=False)

            self._layers.append(
                (weights, biases)
            )

        if parameter_count != EXPECTED_PARAMETERS:

            raise RuntimeError(
                "Incorrect parameter count"
            )

        self._layers = tuple(self._layers)


    def memory_bytes(self):

        return sum(

            weights.nbytes + biases.nbytes

            for weights, biases in self._layers

        )


    def _validate_output(self, predictions):

        if not np.isfinite(predictions).all():

            raise RuntimeError(
                "Non-finite neural prediction"
            )

        if np.any(predictions < -1.0):

            raise RuntimeError(
                "Prediction below valid range"
            )

        if np.any(predictions > 1.0):

            raise RuntimeError(
                "Prediction above valid range"
            )


    def predict_encoded(self, encoded):

        position = np.asarray(
            encoded,
            dtype=np.float32
        )

        if position.shape != INPUT_SHAPE:

            raise ValueError(
                f"Expected input shape {INPUT_SHAPE}, "
                f"received {position.shape}"
            )

        if not np.isfinite(position).all():

            raise ValueError(
                "Non-finite encoded position"
            )

        x = position.reshape(
            INPUT_FEATURES
        )

        # Single-position inference uses
        # matrix-vector multiplication.

        for weights, biases in self._layers[:-1]:

            x = np.einsum(

                "ij,j->i",

                weights,

                x,

                optimize=False

            )

            x += biases

            # ReLU activation.

            np.maximum(
                x,
                0.0,
                out=x
            )

        weights, biases = self._layers[-1]

        output = np.einsum(

            "ij,j->i",

            weights,

            x,

            optimize=False

        )

        output += biases

        # Tanh output activation.

        np.tanh(
            output,
            out=output
        )

        self._validate_output(output)

        return float(output[0])


    def predict_encoded_batch(self, encoded):

        positions = np.asarray(
            encoded,
            dtype=np.float32
        )

        if (
            positions.ndim != 4
            or positions.shape[1:] != INPUT_SHAPE
        ):

            raise ValueError(
                "Invalid encoded batch shape"
            )

        if not np.isfinite(positions).all():

            raise ValueError(
                "Non-finite encoded batch"
            )

        x = positions.reshape(
            positions.shape[0],
            INPUT_FEATURES
        )

        # Batch inference uses
        # matrix-matrix multiplication.

        for weights, biases in self._layers[:-1]:

            x = x @ weights.T

            x += biases

            np.maximum(
                x,
                0.0,
                out=x
            )

        weights, biases = self._layers[-1]

        output = x @ weights.T

        output += biases

        np.tanh(
            output,
            out=output
        )

        predictions = output.reshape(-1)

        self._validate_output(predictions)

        return predictions


    def evaluate(self, board: chess.Board):

        encoded = encode_board_numpy(board)

        return self.predict_encoded(
            encoded
        )


    def evaluate_batch(self, boards):

        positions = [

            encode_board_numpy(board)

            for board in boards

        ]

        if not positions:

            return []

        encoded = np.stack(
            positions,
            axis=0
        )

        predictions = (
            self.predict_encoded_batch(encoded)
        )

        return predictions.tolist()


    def get_metadata(self):

        return dict(self.metadata)
