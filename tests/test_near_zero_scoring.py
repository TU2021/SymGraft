import numpy as np

from results.score_predictions import score_predictions
from s1sr.metrics import metrics


def test_small_nonzero_targets_use_absolute_prediction_error():
    target = np.array([1e-8, -1e-8, 5e-9, 0.0, 2.0])
    prediction = np.array([1e-8, -1e-8, 0.0, 1e-9, 2.01])
    assert score_predictions(target, prediction)["correct_points"] == {"0.01": 4, "0.001": 3}
    assert score_predictions(target, target)["correct_points"] == {"0.01": 5, "0.001": 5}
    assert metrics(target, target)["acc_0.001"] == 1.0
