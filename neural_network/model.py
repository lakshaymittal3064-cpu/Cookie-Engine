
import torch
from torch import nn

from neural_network.board_encoder import (
    INPUT_CHANNELS,
    BOARD_SIZE,
    INPUT_FEATURES
)


MODEL_VERSION = 1

HIDDEN_SIZES = (
    256,
    128,
    32
)

EXPECTED_PARAMETERS = 332225


class CookieNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Flatten(start_dim=1),

            nn.Linear(
                INPUT_FEATURES,
                HIDDEN_SIZES[0]
            ),

            nn.ReLU(),

            nn.Linear(
                HIDDEN_SIZES[0],
                HIDDEN_SIZES[1]
            ),

            nn.ReLU(),

            nn.Linear(
                HIDDEN_SIZES[1],
                HIDDEN_SIZES[2]
            ),

            nn.ReLU(),

            nn.Linear(
                HIDDEN_SIZES[2],
                1
            ),

            nn.Tanh()

        )

        self.initialize_weights()


    def initialize_weights(self):

        linear_layers = [

            layer

            for layer in self.network

            if isinstance(layer, nn.Linear)

        ]

        # Initialize hidden layers.

        for layer in linear_layers[:-1]:

            nn.init.kaiming_uniform_(
                layer.weight,
                nonlinearity="relu"
            )

            nn.init.zeros_(
                layer.bias
            )

        # Initialize the output layer.

        output_layer = linear_layers[-1]

        nn.init.xavier_uniform_(
            output_layer.weight,
            gain=0.1
        )

        nn.init.zeros_(
            output_layer.bias
        )


    def forward(self, positions):

        expected_shape = (
            INPUT_CHANNELS,
            BOARD_SIZE,
            BOARD_SIZE
        )

        if (
            positions.ndim != 4
            or tuple(positions.shape[1:])
            != expected_shape
        ):

            raise ValueError(

                "Expected input shape "

                f"(batch, {INPUT_CHANNELS}, "

                f"{BOARD_SIZE}, {BOARD_SIZE}), "

                f"received {tuple(positions.shape)}"

            )

        evaluations = self.network(
            positions
        )

        return evaluations.squeeze(-1)


    def count_parameters(self):

        return sum(

            parameter.numel()

            for parameter in self.parameters()

            if parameter.requires_grad

        )


    def model_size_bytes(self):

        return sum(

            parameter.numel()
            * parameter.element_size()

            for parameter in self.parameters()

        )


if __name__ == "__main__":

    import chess

    from neural_network.board_encoder import (
        encode_board
    )

    torch.manual_seed(42)

    model = CookieNet()

    model.eval()

    board = chess.Board()

    position = encode_board(
        board
    ).unsqueeze(0)

    with torch.inference_mode():

        evaluation = model(position)

    print("=" * 60)

    print("COOKIE ENGINE NEURAL NETWORK")

    print("=" * 60)

    print("Model version:", MODEL_VERSION)

    print(model)

    print(
        "Trainable parameters:",
        model.count_parameters()
    )

    assert (
        model.count_parameters()
        == EXPECTED_PARAMETERS
    )

    print(
        "Model size:",
        round(
            model.model_size_bytes()
            / 1024**2,
            4
        ),
        "MiB"
    )

    print("Input shape:", position.shape)

    print("Output shape:", evaluation.shape)

    print(
        "Initial evaluation:",
        round(evaluation.item(), 6)
    )

    print("Training status: UNTRAINED")

    print("\nNEURAL NETWORK CREATED SUCCESSFULLY")
