"""Point-wise accuracy and NMSE for a frozen test prediction."""
import numpy as np


def score_predictions(target, prediction, thresholds=(0.01, 0.001)):
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if target.shape != prediction.shape or target.ndim != 1 or not len(target):
        raise ValueError("Target and prediction must be nonempty vectors with identical shape.")
    if not np.isfinite(target).all():
        raise ValueError("The test target must be finite.")
    near_zero = np.isclose(target, 0)
    error = np.abs(prediction[~near_zero] - target[~near_zero])
    relative_error = error / np.abs(target[~near_zero])
    zero_hits = int(np.count_nonzero(np.abs(prediction[near_zero] - target[near_zero]) <= 1e-9))
    correct = {
        str(tau): zero_hits + int(np.count_nonzero(relative_error < tau))
        for tau in thresholds
    }
    mse = float(np.mean((prediction - target) ** 2)) if np.isfinite(prediction).all() else float("inf")
    variance = float(np.var(target))
    nmse = mse / variance if variance else (0.0 if mse == 0.0 else float("inf"))
    return {
        "n_points": len(target),
        "correct_points": correct,
        "point_acc": {tau: hits / len(target) for tau, hits in correct.items()},
        "nmse": nmse,
    }
