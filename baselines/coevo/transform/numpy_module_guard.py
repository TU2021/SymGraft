"""Restore the NumPy type binding after generated-code evaluation.

The native evaluator, optimizer, result tuple and candidate source are untouched.
Restoration happens only after the complete original evaluator returns/raises.
"""
import functools
import numpy as np

ORIGINAL_NDARRAY = np.ndarray
assert isinstance(ORIGINAL_NDARRAY, type)


def guarded(function):
    @functools.wraps(function)
    def call(*args, **kwargs):
        assert np.ndarray is ORIGINAL_NDARRAY, 'Unexpected prior NumPy contamination'
        try:
            return function(*args, **kwargs)
        finally:
            np.ndarray = ORIGINAL_NDARRAY
    return call


def install(evaluator_class):
    evaluator_class.evaluate_task = guarded(evaluator_class.evaluate_task)
    evaluator_class._evaluate_with_fixed_params = guarded(evaluator_class._evaluate_with_fixed_params)
