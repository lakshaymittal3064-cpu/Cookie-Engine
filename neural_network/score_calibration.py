import math


# Experimental calibration for the v0.13.0 CookieNet model.
# Selected using validation RMSE over 1432 positions.

CALIBRATION_VERSION = 1

CALIBRATION_SCALE = 710.0

MAX_NEURAL_CP = 2000

PREDICTION_EPSILON = 1e-6


def neural_to_centipawns(prediction):
    prediction = float(prediction)

    if not math.isfinite(prediction):
        raise ValueError(
            "Neural prediction must be finite"
        )

    if not -1.0 <= prediction <= 1.0:
        raise ValueError(
            "Neural prediction must be within [-1, 1]"
        )

    boundary = 1.0 - PREDICTION_EPSILON

    bounded = max(
        -boundary,
        min(boundary, prediction)
    )

    score = CALIBRATION_SCALE * math.atanh(bounded)

    score = max(
        -MAX_NEURAL_CP,
        min(MAX_NEURAL_CP, score)
    )

    return int(round(score))
