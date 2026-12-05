"""Evaluate exported compositions at their construction parameters."""
import numpy as np

import original_A as baseline
from s1sr.formula import compile_formula
from s1sr.metrics import metrics, reward_from_mape, select_candidate


def fixed_metrics(code, params, points):
    equation = compile_formula(code, points.shape[1] - 1)
    with np.errstate(all='ignore'):
        pred = np.asarray(equation(*points[:, 1:].T, np.asarray(params)), dtype=float)
    if pred.ndim == 0:
        pred = np.full(len(points), float(pred))
    return metrics(points[:, 0], pred)


def evaluate_exports(search, task, outer):
    points = np.load(task['ground_truth']['fit_path'])['points']
    candidates, audit = [], []
    for item in search['candidates']:
        # Both exporters encode the constructed coefficients and feature values at all ones.
        params = [1.0] * 10
        try:
            fit = fixed_metrics(item['code'], params, points)
        except (ValueError, ArithmeticError) as exc:
            audit.append(dict(**item, valid=False, error=str(exc), post_composition_fit=False))
            continue
        audit.append(dict(**item, valid=True, params=params, fit=fit, post_composition_fit=False))
        candidates.append(dict(code=item['code'], params=params, mse=fit['mse'], mape=fit['mape'],
                               valid=True, outer_round=outer, origin='G-feature-'+item['route'],
                               feature_ids=item['feature_ids'], fixed_composition_export=True))
    return dict(candidates=candidates, audit=audit)


def terminal_without_composition_refit(pool, task, folder):
    candidate = select_candidate(pool)
    if candidate is None or not candidate.get('fixed_composition_export'):
        return baseline.refit_terminal(pool, task, folder)
    from run_llmsrbench_four_groups import heldout_metrics

    terminal = dict(selected_code=candidate['code'], selected_params=candidate['params'],
                    fit_diagnostics={'post_composition_fit': False})
    try:
        stats = fixed_metrics(candidate['code'], candidate['params'],
                              np.load(task['ground_truth']['reward_path'])['points'])
    except (ValueError, ArithmeticError) as exc:
        terminal.update(score=0., valid=False, metrics={}, error=str(exc))
    else:
        terminal.update(score=reward_from_mape(stats['mape']), valid=True, metrics=stats, error=None)
    terminal['benchmark_metrics'] = heldout_metrics({'terminal': terminal}, task)
    return terminal
