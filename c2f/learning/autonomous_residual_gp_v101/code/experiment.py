"""Isolated residual-kernel experiment with global, persistent budgets."""
import importlib.util
import json
import sys
from pathlib import Path

HOME = Path('D:/2026Spring/Coarse-to-Fine/FEM')
SOURCE = HOME / 'v016_learning/eccentric_coverage_gp_v93'
ROOT = HOME / 'v016_learning/autonomous_residual_gp_v101'
DATA = HOME / 'v016_dataset/eccentric_coverage_gp_v93'
FRESH = HOME / 'v016_dataset/autonomous_residual_gp_v101'
FROZEN = HOME / 'v016_learning/backups/frozen/eccentric_coverage_gp_v93_20261021'
PREVIOUS = HOME / 'v016_learning/eccentric_feedback_v94'
PHASE = HOME / 'v016_learning/eccentric_feedback_v95'
sys.path.append(str(SOURCE / 'code'))
sys.path.extend((str(PREVIOUS / 'code'), str(PHASE / 'code')))
import support as old
from support import np, read, write, load, sha, time, os

TAU, END = 6e-6, .002394
M, OUTPUTS = 16, 98
MAX_UPDATES, MAX_N6, HOST_BUDGET_S = 24, 200, 14400
DYNAMIC_TRAIN = ('T002', 'T006', 'E010', 'T010', 'T014', 'E020',
                 'L1_CC_train_00', 'L1_CC_train_01')
TAGS = ('force_only', 'force_qv')
Q_SCALE, V_SCALE, FORCE_SCALE = .0001, 1., .01
PRIOR = 1e-3
FRESH_RECORDS = {f'F{mm:02d}_V{v:02d}': dict(id=f'F{mm:02d}_V{v:02d}',
    pair='CC', split='fresh_test', offset_m=mm/1000, radius_m=.08,
    relative_speed_m_s=float(v), initial_surface_gap_m=.005,
    initial_angles_deg=[0., 0.], friction=0.) for mm in (5, 9, 13) for v in (72, 88)}
RECORDS = dict(old.RECORDS, **FRESH_RECORDS)
CASES = dict(old.CASES, **{n: ('circle', 'circle') for n in FRESH_RECORDS})


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def data_root(name):
    return FRESH if name in FRESH_RECORDS else DATA


def physical_dir(name, n):
    return data_root(name) / 'physical' / name / f'n{n}'


def label_dir(name):
    return data_root(name) / 'labels' / name


def scene(name):
    x = old.base.r74.V73.coordinates(physical_dir(name, 6) / 'CONTACT_0000.rad')
    edge = old.old_geometry.edges()
    return old.Scene(np.arange(1, 99), x, np.concatenate((edge, edge+49), axis=1),
        [old.Body(str(b), tuple(range(49*b+1, 49*(b+1)+1)), 0.,
            dict(kind=k, ratio=1., parameter=1.)) for b, k in enumerate(CASES[name])])


def prepared_path(name):
    if name in FRESH_RECORDS:
        return ROOT / 'prepared' / (name+'.npz')
    receipt = SOURCE / 'prepared' / (name+'_source.json')
    return Path(read(receipt)['source']) if receipt.exists() else SOURCE / 'prepared' / (name+'.npz')


def records():
    return read(SOURCE / 'models/circle/fit.json')['per_body_trajectory']


class BudgetStop(RuntimeError):
    pass


def budget():
    p = ROOT / 'state/budget.json'
    if not p.exists():
        raise RuntimeError('Host must initialize the global budget before work')
    return read(p)


def remaining():
    return budget()['deadline']-time.time()


def guard(reserve=0.):
    if (ROOT / 'STOP_REQUESTED').exists():
        raise BudgetStop('User stop requested')
    if remaining() <= reserve:
        raise BudgetStop('Four-hour wall-clock budget / cleanup reserve exhausted')


def status(stage, **kw):
    value = dict(stage=stage, updated=time.time(), pid=os.getpid(), **kw)
    write(ROOT / 'state/status.json', value)
    with (ROOT / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value)+'\n')
    print(stage, kw, flush=True)


def verify_sources():
    for f in ('source_manifest.json', 'run_manifest.json'):
        p = ROOT / f
        if p.exists():
            for name, digest in read(p).items():
                if sha(name) != digest:
                    raise ValueError('Bound source changed: '+name)


_EXECUTE = old.base.r74.execute


def execute(folder, engine, names, budget=1200):
    """Count every actual n6 Engine launch, including probe/replay/validation."""
    if (folder / 'run_complete.json').exists():
        return _EXECUTE(folder, engine, names, budget=budget)
    guard(300.)
    count = len(old.base.r74.V73.coordinates(folder / 'CONTACT_0000.rad'))
    b = globals()['budget']()
    if count == 98 and b['n6_calls'] >= MAX_N6:
        raise BudgetStop('200 n6 solves exhausted')
    b['n6_calls'] += int(count == 98)
    b['other_calls'] += int(count != 98)
    b['calls'].append(dict(folder=str(folder), nodes=count, engine=str(engine), started=time.time()))
    write(ROOT / 'state/budget.json', b)
    # Existing launcher has a 180 s Starter timeout and 240 s wrapper allowance.
    # Reserve this overhead before assigning the native Linux Engine timeout.
    cap = min(int(budget), int(remaining()-270))
    if cap < 1:
        raise BudgetStop('Insufficient time for a safely bounded native launch')
    return _EXECUTE(folder, engine, names, budget=cap)


def configure(name=None):
    old.configure()
    base = old.base
    base.ROOT, base.DATA = ROOT, data_root(name)
    base.physical_dir, base.label_dir, base.status = physical_dir, label_dir, status
    base.r74.ROOT = ROOT
    base.r74.SOURCE = data_root(name) / 'physical'
    base.r74.DATA = data_root(name) / 'labels'
    base.r74.contact = base.offline_contact
    base.r74.execute = execute


def evaluator(name=None):
    result = old.evaluator()
    result.ROOT, result.DATA = ROOT, data_root(name)
    result.RECORDS, result.CASES, result.scene = RECORDS, CASES, scene
    result.configure = lambda: configure(name)
    result.verify = lambda: None  # Full hashes checked at phase boundaries, not every solve.
    result.report = lambda: None
    return result
