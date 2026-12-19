"""Install an isolated boundary diagnostic; do not change completed runs."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
STAGE = Path(__file__).resolve().parent
HOME = Path('D:/2026Spring/Coarse-to-Fine/FEM')
ROOT = HOME / 'v016_learning/boundary_gp_v57'
DATA = HOME / 'v016_dataset/gp_boundary_v57'
PRIOR = HOME / 'v016_learning/independent_gp_v56'
FROZEN = HOME / 'v016_learning/backups/frozen/single_body_gp36_v54_v56_20261010'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def main():
    assert read(PRIOR / 'outcome.json')['decision']['passed']
    assert read(FROZEN / 'VERIFY.json')['passed']
    expected = read(FROZEN / 'FREEZE.json')['model_sha256']
    assert sha(FROZEN / 'model/model.joblib') == expected
    for entry in read(FROZEN / 'MANIFEST.json')['files']:
        if Path(entry['archive']).parent == Path('model'):
            assert sha(FROZEN / entry['archive']) == entry['sha256']
    if ROOT.exists() or DATA.exists():
        raise RuntimeError('Destination exists; no overwrite or automatic restart')
    canonical = read(HOME / 'v016_learning/geometry_protocol_v32/selection.json')
    records = canonical['records'] | read(PRIOR / 'selection.json')['records']
    train = read(FROZEN / 'model/normalization.json')['fitted_cases']
    from design import select, tests
    rows, audit = select(records, train)
    assert (rows, audit) == select(records, train)
    assert len(train) == 36 and len(rows) == 8 and tests()['passed']
    code = ROOT / 'code'; code.mkdir(parents=True)
    for name in ('base_run.py', 'body_gp.py', 'exact_backend.py', 'contact_features.py',
                 'pipeline.py', 'audit_helpers.py', 'online.py', 'diagnostic_helpers.py',
                 'contact_descriptor.cpp', 'nurbs_gpts_bridge.cpp', 'grouped_backend.py'):
        shutil.copy2(PRIOR / 'code' / name, code / name)
    shutil.copy2(PRIOR / 'code/run.py', code / 'frozen_run.py')
    for name in ('run.py', 'design.py', 'diagnose.py', 'install.py'):
        shutil.copy2(STAGE / name, code / name)
    shutil.copy2(STAGE / 'PROTOCOL.md', ROOT / 'PROTOCOL.md')
    (ROOT / 'native').mkdir()
    shutil.copy2(PRIOR / 'native/contact_descriptor.dll', ROOT / 'native/contact_descriptor.dll')
    arm = ROOT / 'arms/local36'; arm.mkdir(parents=True)
    for name in ('model.joblib', 'normalization.json', 'fit.json'):
        shutil.copy2(FROZEN / 'model' / name, arm / name)
    assert sha(arm / 'model.joblib') == expected
    write(ROOT / 'candidate_source.json', dict(arm='local36', source=str(FROZEN),
        model_files={str(arm / n): sha(arm / n) for n in ('model.joblib', 'normalization.json', 'fit.json')},
        selected_before_diagnostics=True))
    ids = [r['case_id'] for r in rows]
    write(ROOT / 'selection.json', dict(new_train=train, old_train=train, validation=ids,
        test=ids, full_FEM_cases=ids, records={r['case_id']: r for r in rows},
        selected_model='local36', role='development_boundary_diagnostic',
        legacy_test_key_is_loader_routing_only=True))
    write(ROOT / 'design_audit.json', audit)
    write(ROOT / 'tests/design.json', dict(**tests(), deterministic_repeat=True,
        paired_single_axis_extrapolation=True, selected_case_count=8))
    (ROOT / 'contact_cache').mkdir()
    for cid in ('G000', 'S017'):
        for suffix in ('.npz', '.json'):
            src = PRIOR / 'contact_cache' / (cid + suffix)
            shutil.copy2(src, ROOT / 'contact_cache' / src.name)
    DATA.mkdir(parents=True)
    for path in code.glob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    subprocess.run([sys.executable, '-B', str(code / 'run.py'), '--prepare'], check=True)
    print(json.dumps(dict(root=str(ROOT), dataset=str(DATA), cases=ids)), flush=True)


if __name__ == '__main__':
    main()
