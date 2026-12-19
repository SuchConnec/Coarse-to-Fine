"""Anchored finite-difference conditioning using real perturbation trajectories."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HOME = Path('D:/2026Spring/Coarse-to-Fine/FEM')
ROOT = HOME / 'v016_learning/anchored_secant_gp_v106'
MATRICES = HOME / 'v016_learning/group_kernel_calibration_v104'
PERTURB = HOME / 'v016_learning/eccentric_perturbation_v96'
PERTURB_DATA = HOME / 'v016_dataset/eccentric_perturbation_v96'
SOURCE = HOME / 'v016_learning/eccentric_coverage_gp_v93'
DATA = HOME / 'v016_dataset/eccentric_coverage_gp_v93'
FROZEN = HOME / 'v016_learning/backups/frozen/eccentric_coverage_gp_v93_20261021'
sys.path.append(str(SOURCE / 'code'))
import support as old
from support import np, read, load, sha

TAU, END = 6e-6, .002394
MAX_FITS, MAX_N6, WALL_S = 2, 32, 7200
NOMINAL_TRAIN = ('T006', 'T010', 'T014', 'E020')
NEW = ('P010_pos','P010_neg','P014_pos','P014_neg')
PARENTS = dict(zip(NEW,('T010','T010','T014','T014')))
DYNAMIC_TRAIN = NOMINAL_TRAIN + NEW
CANDIDATES = (('A',2e-6),('B',2e-4))
Q_SCALE, V_SCALE = .0001, 1.


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def prepared_path(name):
    if name in NEW:
        return PERTURB/'prepared'/(name+'.npz')
    receipt = SOURCE / 'prepared' / (name + '_source.json')
    return Path(read(receipt)['source']) if receipt.exists() else SOURCE / 'prepared' / (name + '.npz')


def physical_dir(name, n):
    return data_root(name) / 'physical' / name / f'n{n}'


def data_root(name):
    return PERTURB_DATA if name in NEW else DATA


def label_dir(name):
    return data_root(name)/'labels'/name


def scene(name):
    if name not in NEW:
        return old.scene(name)
    value=old.scene(PARENTS[name])
    x=old.base.r74.V73.coordinates(physical_dir(name,6)/'CONTACT_0000.rad')
    np.testing.assert_allclose(x,value.x0,atol=1e-12,rtol=0)
    return value


RECORDS=dict(old.RECORDS,**{name:dict(old.RECORDS[parent],id=name,parent=parent,split='train')
    for name,parent in PARENTS.items()})


class BudgetStop(RuntimeError):
    pass


def budget():
    return read(ROOT / 'state/budget.json')


def guard(reserve=0):
    if (ROOT / 'STOP_REQUESTED').exists():
        raise BudgetStop('User stop requested')
    if budget()['deadline'] - time.time() <= reserve:
        raise BudgetStop('Global two-hour deadline / cleanup reserve')


def status(stage, **kwargs):
    value = dict(stage=stage, updated=time.time(), pid=os.getpid(), **kwargs)
    write(ROOT / 'state/status.json', value)
    with (ROOT / 'events.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(value) + '\n')
    print(stage, kwargs, flush=True)


def verify_sources():
    for name in ('source_manifest.json', 'run_manifest.json'):
        for p, digest in read(ROOT / name).items():
            if sha(p) != digest:
                raise ValueError('Bound input/code changed: ' + p)


_EXECUTE = old.base.r74.execute


def execute(folder, engine, names, budget=1200):
    if (folder / 'run_complete.json').exists():
        return _EXECUTE(folder, engine, names, budget=budget)
    guard(300)
    count = len(old.base.r74.V73.coordinates(folder / 'CONTACT_0000.rad'))
    if count != 98:
        raise ValueError('This round permits only existing-data n6 runs')
    b = globals()['budget']()
    if b['n6_calls'] >= MAX_N6:
        raise BudgetStop('32 native n6 launches exhausted')
    cap = min(int(budget), int(b['deadline'] - time.time() - 270))
    if cap < 1:
        raise BudgetStop('Insufficient native launch/cleanup time')
    b['n6_calls'] += 1
    b['calls'].append(dict(folder=str(folder), engine=str(engine), started=time.time(), timeout_s=cap))
    write(ROOT / 'state/budget.json', b)
    return _EXECUTE(folder, engine, names, budget=cap)


def configure(name=None):
    old.configure()
    old.base.ROOT = ROOT
    old.base.DATA = data_root(name)
    old.base.physical_dir,old.base.label_dir = physical_dir,label_dir
    old.base.status = status
    old.base.r74.ROOT = ROOT
    old.base.r74.SOURCE = data_root(name)/'physical'
    old.base.r74.DATA = data_root(name)/'labels'
    old.base.r74.execute = execute


def evaluator(name=None):
    value = old.evaluator()
    value.ROOT, value.DATA = ROOT, data_root(name)
    value.RECORDS = RECORDS
    value.CASES = dict(old.CASES,**{n:('circle','circle') for n in NEW})
    value.scene = scene
    value.configure = lambda: configure(name)
    value.verify = lambda: None
    value.report = lambda: None
    return value
