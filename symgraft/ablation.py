"""Single mechanism interventions; unchanged exports retain original slot budgets."""
import ast
import repair_json
import copy
import numpy as np
from features import digest


def archive_view(bank, incumbent, outer):
    by_id = {f['id']: f for f in bank}
    incumbent_hash = digest(incumbent['code']) if incumbent else None
    def allowed(fid, visiting):
        if fid in visiting or fid not in by_id:
            return False
        for source in by_id[fid]['sources']:
            if (source.get('kind') == 'raw'
                or source.get('code_sha256') == incumbent_hash and incumbent_hash is not None
                or source.get('kind') == 'proposed' and source.get('outer_round') == outer):
                return True
            if source.get('kind') == 'shape_profile' and allowed(source.get('source_feature'), visiting | {fid}):
                return True
        return False
    retained = [copy.deepcopy(f) for f in bank if allowed(f['id'], set())]
    return retained, dict(outer_round=outer, input_ids=list(by_id),
                         retained_ids=[f['id'] for f in retained], incumbent_hash=incumbent_hash)


def marginal_selection(features, Z, points, best, maximum=24, family_limit=2):
    y = points[:, 0]; centered = y - y.mean()
    best_hash = digest(best['code']) if best else None
    selected = []; counts = {}; audit = []
    def add(i, reason):
        f = features[i]; family = f['structure_id']
        if i in selected or len(selected) >= maximum or counts.get(family, 0) >= family_limit:
            return False
        if any(features[j]['structure_id'] == family and abs(float(Z[:, i] @ Z[:, j])) > .995 for j in selected):
            return False
        selected.append(i); counts[family] = counts.get(family, 0) + 1
        audit.append(dict(feature_id=f['id'], family_id=family, reason=reason))
        return True
    for i, f in enumerate(features):
        if any(s.get('kind') == 'raw' for s in f['sources']):
            add(i, 'raw_input')
    if best_hash:
        order = sorted(range(len(features)), key=lambda i: min(
            [s.get('fit_mse', float('inf')) for s in features[i]['sources']
             if s.get('code_sha256') == best_hash] + [float('inf')]))
        for i in order:
            if any(s.get('code_sha256') == best_hash for s in features[i]['sources']):
                add(i, 'incumbent_component')
    gains = np.square(Z.T @ centered) / max(float(centered @ centered), 1e-30)
    for i in sorted(range(len(features)), key=lambda i: (-float(gains[i]), i)):
        if add(i, 'marginal_target_correlation'):
            audit[-1]['screen_gain'] = float(gains[i])
    from s1sr.formula import compile_formula
    residual = centered
    if best:
        pred = np.asarray(compile_formula(best['code'], points.shape[1]-1)(
            *points[:, 1:].T, np.asarray(best['params'])), dtype=float)
        residual = y - pred; residual -= residual.mean()
        if not np.isfinite(residual).all():
            raise ValueError('Nonfinite incumbent residual')
    return selected, audit, float(np.mean(residual ** 2))


def freeze_internal(item):
    result = copy.deepcopy(item)
    registry = item['parameter_registry']
    internal = {slot for key, slot in registry.items()
                if not key.startswith(('amplitude:', 'pysr_constant:')) and key != 'intercept'}
    class Freeze(ast.NodeTransformer):
        def visit_Subscript(self, node):
            if (isinstance(node.value, ast.Name) and node.value.id == 'params'
                and isinstance(node.slice, ast.Constant) and node.slice.value in internal):
                return ast.copy_location(ast.Constant(1.0), node)
            return self.generic_visit(node)
    tree = Freeze().visit(ast.parse(item['code']))
    result['code'] = ast.unparse(ast.fix_missing_locations(tree))
    result['internal_freeze_audit'] = dict(original_code=item['code'], frozen_slots=sorted(internal),
        parameter_registry=registry, original_parameter_count=item['parameter_count'],
        policy='Keep original feasibility budget and external slot identities; internal runtime coordinates fixed at one')
    return result


def install(arm):
    import compose_effective
    if arm == 'S':
        compose_effective.active_selection = marginal_selection


def compose(bank, fit_path, names, folder, seed, use_pysr=True, policy=None, best=None):
    import json
    import os
    from pathlib import Path
    from shape_profile import profile_bank
    import compose_effective
    arm = os.environ['ABLATION_ARM']; install(arm)
    outer = int(Path(folder).name.split('-')[-1])
    if arm == 'H':
        bank, removal = archive_view(bank, best, outer)
        Path(folder, 'archive-composition-audit.json').write_text(json.dumps(removal, indent=2))
    profiled, audit = profile_bank(bank, np.load(fit_path)['points'], best, seed, outer)
    Path(folder, 'shape-screen-audit.json').write_text(repair_json.dumps(audit, indent=2, allow_nan=False))
    ordered = sorted(profiled, key=lambda f: not any(s.get('kind') == 'shape_profile'
        and s.get('outer_round') == outer for s in f['sources']))
    result = compose_effective.compose(ordered, fit_path, names, folder, seed, use_pysr, policy, best)
    if arm == 'P':
        result['candidates'] = [freeze_internal(item) for item in result['candidates']]
    result.update(profiled_bank=profiled, shape_profile=audit, ablation_arm=arm)
    result['seconds'] += audit['seconds']
    return result
