"""Scoped interventions for the three module-level ablations."""
import hashlib
import json
import os
from pathlib import Path

from ablation import compose as full_compose, freeze_internal
import module_composer
from compose_effective import compose as original_compose

ROOT = Path(__file__).resolve().parent
ARM = os.environ['ABLATION_ARM']
_verified = False


def guard_extension():
    global _verified
    if not _verified:
        pins = json.loads((ROOT / 'extension-pins.json').read_text())
        for name, expected in pins.items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
        _verified = True


def compose(bank, fit_path, names, folder, seed, use_pysr=True, policy=None, best=None):
    if ARM == 'NE':
        return full_compose(bank, fit_path, names, folder, seed, use_pysr, policy, best)
    if ARM == "NoAdapt":
        result = module_composer.compose(bank, fit_path, names, folder, seed, use_pysr, policy, best)
        result["candidates"] = [freeze_internal(item) for item in result["candidates"]]
        result["shape_profile"] = dict(profiled_families=0, accepted_initializations=0)
        result["ablation_arm"] = ARM
        return result
    assert ARM == 'NoD'
    result = original_compose(bank, fit_path, names, folder, seed, use_pysr, policy, best)
    result['shape_profile'] = dict(profiled_families=0, accepted_initializations=0)
    result['ablation_arm'] = ARM
    return result
