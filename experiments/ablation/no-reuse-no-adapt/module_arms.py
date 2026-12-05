"""Scoped interventions for the three module-level ablations."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ablation import freeze_internal
from compose_effective import compose as original_compose
import module_composer
import repair_json
from shape_profile import profile_bank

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
    outer = int(Path(folder).name.split('-')[-1])
    if ARM == 'NoD':
        result = original_compose(bank, fit_path, names, folder, seed, use_pysr, policy, best)
        result['shape_profile'] = dict(profiled_families=0, accepted_initializations=0)
        result['ablation_arm'] = ARM
        return result

    if ARM == 'NoAdapt':
        result = module_composer.compose(bank, fit_path, names, folder, seed, use_pysr, policy, best)
        result['candidates'] = [freeze_internal(item) for item in result['candidates']]
        result['shape_profile'] = dict(profiled_families=0, accepted_initializations=0)
        result['ablation_arm'] = ARM
        return result

    assert ARM == 'RandomScreen'
    profiled, audit = profile_bank(bank, np.load(fit_path)['points'], best, seed, outer)
    Path(folder, 'shape-screen-audit.json').write_text(repair_json.dumps(audit, indent=2, allow_nan=False))
    ordered = sorted(profiled, key=lambda f: not any(
        s.get('kind') == 'shape_profile' and s.get('outer_round') == outer for s in f['sources']))
    # A private stream preserves the composition and solver seeds.
    screen_seed = int.from_bytes(hashlib.sha256(f'RandomScreen:{seed}'.encode()).digest()[:8], 'big')
    result = module_composer.compose(
        ordered, fit_path, names, folder, seed, use_pysr, policy, best,
        screen_rng=np.random.default_rng(screen_seed))
    result.update(profiled_bank=profiled, shape_profile=audit, ablation_arm=ARM, screen_seed=screen_seed)
    result['seconds'] += audit['seconds']
    return result
