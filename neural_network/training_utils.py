
import torch

from torch import nn


TRAINING_UTILS_VERSION = 1

CP_SCALE = 400.0

LEARNING_RATE = 0.001

WEIGHT_DECAY = 0.0001

MAX_GRAD_NORM = 1.0

DEPTH_WEIGHTED = False


def normalize_scores(scores_cp):

    scores_cp = scores_cp.float()

    return torch.tanh(
        scores_cp / CP_SCALE
    )


def calculate_depth_weights(depths):

    depths = depths.float()

    weights = torch.clamp(
        depths,
        min=2.0,
        max=6.0
    ) / 2.0

    return weights


def loss_components(

    predictions,
    scores_cp,
    depths=None,
    depth_weighted=DEPTH_WEIGHTED

):

    if predictions.ndim != 1:

        raise ValueError(
            "Predictions must be one-dimensional"
        )

    if predictions.shape != scores_cp.shape:

        raise ValueError(
            "Prediction and target shapes must match"
        )

    if predictions.numel() == 0:

        raise ValueError(
            "Cannot calculate loss for empty batch"
        )

    targets = normalize_scores(
        scores_cp
    )

    squared_errors = (
        predictions - targets
    ).square()

    if depth_weighted:

        if depths is None:

            raise ValueError(
                "Depths required for weighted loss"
            )

        if depths.shape != predictions.shape:

            raise ValueError(
                "Depth and prediction shapes must match"
            )

        weights = calculate_depth_weights(
            depths
        )

    else:

        weights = torch.ones_like(
            squared_errors
        )

    numerator = (
        squared_errors * weights
    ).sum()

    denominator = weights.sum()

    return numerator, denominator


def calculate_loss(

    predictions,
    scores_cp,
    depths=None,
    depth_weighted=DEPTH_WEIGHTED

):

    numerator, denominator = loss_components(

        predictions,

        scores_cp,

        depths,

        depth_weighted

    )

    return numerator / denominator


def create_optimizer(

    model,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY

):

    if learning_rate <= 0:

        raise ValueError(
            "Learning rate must be positive"
        )

    if weight_decay < 0:

        raise ValueError(
            "Weight decay cannot be negative"
        )

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=learning_rate,

        weight_decay=weight_decay

    )

    return optimizer


def clip_gradients(model):

    return nn.utils.clip_grad_norm_(

        model.parameters(),

        max_norm=MAX_GRAD_NORM,

        error_if_nonfinite=True

    )


if __name__ == "__main__":

    from neural_network.model import CookieNet

    print("=" * 60)

    print("COOKIE ENGINE TRAINING UTILITIES")

    print("=" * 60)

    print(
        "Utilities version:",
        TRAINING_UTILS_VERSION
    )

    print("Centipawn scale:", CP_SCALE)

    print("Learning rate:", LEARNING_RATE)

    print("Weight decay:", WEIGHT_DECAY)

    print("Maximum gradient norm:", MAX_GRAD_NORM)

    print("Depth weighting:", DEPTH_WEIGHTED)

    scores = torch.tensor([

        -1000.0,
        -400.0,
        -100.0,
        0.0,
        100.0,
        400.0,
        1000.0

    ])

    targets = normalize_scores(scores)

    print("\nNORMALIZATION EXAMPLES")

    for score, target in zip(scores, targets):

        print(
            f"{score.item():+7.0f} cp"
            f" -> {target.item():+.6f}"
        )

    predictions = torch.zeros_like(
        scores
    )

    loss = calculate_loss(
        predictions,
        scores
    )

    model = CookieNet()

    optimizer = create_optimizer(model)

    print("\nEXAMPLE LOSS:", loss.item())

    print(
        "Optimizer:",
        type(optimizer).__name__
    )

    print(
        "Trainable parameters:",
        model.count_parameters()
    )

    print("\nTRAINING UTILITIES READY")
