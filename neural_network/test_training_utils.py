
import math

import chess
import torch

from neural_network.board_encoder import (
    encode_board
)

from neural_network.model import (
    CookieNet
)

from neural_network.training_utils import (
    CP_SCALE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    MAX_GRAD_NORM,
    normalize_scores,
    calculate_depth_weights,
    loss_components,
    calculate_loss,
    create_optimizer,
    clip_gradients
)


def test_normalization():

    scores = torch.tensor([

        -1000.0,
        -400.0,
        0.0,
        400.0,
        1000.0

    ])

    actual = normalize_scores(scores)

    expected = torch.tensor([

        math.tanh(score.item() / CP_SCALE)

        for score in scores

    ])

    assert torch.allclose(
        actual,
        expected,
        atol=1e-6
    )

    assert actual[2].item() == 0

    assert actual.min().item() >= -1

    assert actual.max().item() <= 1

    assert torch.allclose(

        normalize_scores(-scores),

        -actual

    )

    print("Centipawn normalization: PASSED")


def test_depth_weights():

    depths = torch.tensor([
        2, 3, 4, 5, 6, 7, 8, 9
    ])

    expected = torch.tensor([

        1.0, 1.5, 2.0, 2.5,
        3.0, 3.0, 3.0, 3.0

    ])

    actual = calculate_depth_weights(
        depths
    )

    assert torch.equal(
        actual,
        expected
    )

    print("Search-depth weights: PASSED")


def test_zero_loss():

    scores = torch.tensor([
        -400.0, 0.0, 400.0
    ])

    predictions = normalize_scores(
        scores
    )

    loss = calculate_loss(

        predictions,

        scores

    )

    assert loss.item() == 0

    print("Perfect prediction loss: PASSED")


def test_mse_calculation():

    predictions = torch.tensor([
        0.0, 0.5, -0.5
    ])

    scores = torch.zeros(3)

    expected = (
        0.0 + 0.25 + 0.25
    ) / 3

    actual = calculate_loss(

        predictions,

        scores

    )

    assert math.isclose(

        actual.item(),

        expected,

        abs_tol=1e-6

    )

    print("Mean squared error: PASSED")


def test_weighted_loss():

    predictions = torch.tensor([
        0.2, 0.6
    ])

    scores = torch.zeros(2)

    depths = torch.tensor([2, 6])

    expected = (

        0.2**2 * 1.0

        + 0.6**2 * 3.0

    ) / 4.0

    actual = calculate_loss(

        predictions,

        scores,

        depths,

        depth_weighted=True

    )

    assert math.isclose(

        actual.item(),

        expected,

        abs_tol=1e-6

    )

    print("Weighted loss calculation: PASSED")


def test_loss_aggregation():

    predictions = torch.tensor([
        0.1, 0.2, 0.3, 0.4, 0.5
    ])

    scores = torch.zeros(5)

    depths = torch.tensor([
        2, 3, 4, 5, 6
    ])

    for weighted in [False, True]:

        complete = calculate_loss(

            predictions,

            scores,

            depths,

            depth_weighted=weighted

        )

        numerator1, denominator1 = (
            loss_components(

                predictions[:3],

                scores[:3],

                depths[:3],

                depth_weighted=weighted

            )
        )

        numerator2, denominator2 = (
            loss_components(

                predictions[3:],

                scores[3:],

                depths[3:],

                depth_weighted=weighted

            )
        )

        combined = (

            numerator1 + numerator2

        ) / (

            denominator1 + denominator2

        )

        assert torch.allclose(
            complete,
            combined
        )

    print("Epoch loss aggregation: PASSED")


def test_optimizer_configuration():

    model = CookieNet()

    optimizer = create_optimizer(model)

    assert isinstance(
        optimizer,
        torch.optim.AdamW
    )

    group = optimizer.param_groups[0]

    assert group["lr"] == LEARNING_RATE

    assert group["weight_decay"] == WEIGHT_DECAY

    parameter_count = sum(

        parameter.numel()

        for parameter in group["params"]

    )

    assert parameter_count == (
        model.count_parameters()
    )

    print("AdamW configuration: PASSED")


def test_gradient_clipping():

    model = CookieNet()

    for parameter in model.parameters():

        parameter.grad = torch.ones_like(

            parameter

        ) * 10

    original_norm = clip_gradients(model)

    clipped_norm = torch.sqrt(

        sum(

            parameter.grad.square().sum()

            for parameter in model.parameters()

        )

    )

    assert torch.isfinite(original_norm)

    assert original_norm.item() > MAX_GRAD_NORM

    assert (
        clipped_norm.item()
        <= MAX_GRAD_NORM + 1e-5
    )

    print("Gradient clipping: PASSED")


def test_learning_step(device):

    torch.manual_seed(42)

    model = CookieNet().to(device)

    optimizer = create_optimizer(model)

    position = encode_board(
        chess.Board()
    )

    positions = position.unsqueeze(0).repeat(

        8, 1, 1, 1

    ).to(device)

    # Artificial targets used only for testing.

    scores = torch.full(

        (8,),

        200.0,

        device=device

    )

    initial_weights = [

        parameter.detach().clone()

        for parameter in model.parameters()

    ]

    model.train()

    with torch.no_grad():

        initial_loss = calculate_loss(

            model(positions),

            scores

        ).item()

    for step in range(12):

        optimizer.zero_grad(
            set_to_none=True
        )

        predictions = model(positions)

        loss = calculate_loss(

            predictions,

            scores

        )

        assert torch.isfinite(loss)

        loss.backward()

        clip_gradients(model)

        optimizer.step()

    model.eval()

    with torch.inference_mode():

        final_loss = calculate_loss(

            model(positions),

            scores

        ).item()

    weights_changed = any(

        not torch.equal(before, after)

        for before, after in zip(

            initial_weights,

            model.parameters()

        )

    )

    assert weights_changed

    assert final_loss < initial_loss

    print(
        f"\n{device.type.upper()} synthetic learning test"
    )

    print(
        "Initial loss:",
        round(initial_loss, 6)
    )

    print(
        "Final loss:",
        round(final_loss, 6)
    )

    print("Parameter updates: PASSED")

    print("Loss reduction: PASSED")


def test_invalid_inputs():

    invalid_cases = [

        (
            torch.zeros(2),
            torch.zeros(3),
            None,
            False
        ),

        (
            torch.zeros(0),
            torch.zeros(0),
            None,
            False
        ),

        (
            torch.zeros(2),
            torch.zeros(2),
            None,
            True
        ),

        (
            torch.zeros(2),
            torch.zeros(2),
            torch.zeros(3),
            True
        )

    ]

    for predictions, scores, depths, weighted in invalid_cases:

        try:

            calculate_loss(

                predictions,

                scores,

                depths,

                depth_weighted=weighted

            )

        except ValueError:

            continue

        raise AssertionError(
            "Invalid input was accepted"
        )

    print("Invalid input rejection: PASSED")


if __name__ == "__main__":

    print("=" * 60)

    print("COOKIE ENGINE TRAINING UTILITY TESTS")

    print("=" * 60)

    test_normalization()

    test_depth_weights()

    test_zero_loss()

    test_mse_calculation()

    test_weighted_loss()

    test_loss_aggregation()

    test_optimizer_configuration()

    test_gradient_clipping()

    test_invalid_inputs()

    test_learning_step(
        torch.device("cpu")
    )

    if torch.cuda.is_available():
        test_learning_step(
            torch.device("cuda")
        )
    else:
        print("CUDA synthetic learning test: SKIPPED (CUDA unavailable)")

    print("\nReal dataset training: NOT STARTED")

    print("Synthetic model weights: NOT SAVED")

    print("\nALL TRAINING UTILITY TESTS PASSED")
