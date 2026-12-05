"""Visible-MSE stagnation controller; no benchmark reward enters decisions."""

def fresh_next(enabled,stagnation):
    return bool(enabled and stagnation>=3)


def update(stagnation,before,after,was_fresh,first=False):
    if first or was_fresh:return 0
    improvement=(before-after)/max(abs(before),1e-300)
    return 0 if improvement>=.01 else stagnation+1


def best_mse(pool):
    return min((c['mse'] for c in pool if c.get('valid')),default=float('inf'))
