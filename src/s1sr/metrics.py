import math
import numpy as np

def metrics(y, prediction):
    y, p = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if p.shape != y.shape or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("prediction must match target shape and be finite")
    error = p - y
    mse = float(np.mean(error ** 2))
    var = float(np.var(y))
    nmse = mse / var if not np.isclose(var, 0) else (0.0 if np.isclose(mse, 0) else None)
    zero = np.isclose(y, 0)
    nonzero = ~zero
    mape = float(np.mean(np.abs(error[nonzero] / y[nonzero]))) if nonzero.any() else (0.0 if np.allclose(p, 0) else None)
    result = {"mse":mse,"nmse":nmse,"mape":mape}
    for threshold in [0.1, 0.01, 0.001]:
        correct = (np.abs(error) <= 1e-9) & zero
        correct[nonzero] = np.abs(error[nonzero] / y[nonzero]) < threshold
        result[f"acc_{threshold}"] = float(np.mean(correct) > 0.95)
    return result

def reward_from_mape(mape):
    if mape is None or not math.isfinite(mape) or mape < 0: return 0.0
    if np.isclose(mape, 0): return 1.0
    return float(np.clip(-math.log10(mape) / 3.0, 0, 1))

def select_candidate(candidates):
    valid = [c for c in candidates if c.get('valid') and c.get('mse') is not None and math.isfinite(c['mse'])]
    return min(valid, key=lambda c: c['mse']) if valid else None
