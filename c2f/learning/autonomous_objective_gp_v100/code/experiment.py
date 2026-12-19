"""Bounded true-FEM objective experiment based on the immutable v93 GP."""
import importlib.util
import json
import sys
from pathlib import Path

HOME = Path('D:/2026Spring/Coarse-to-Fine/FEM')
SOURCE = HOME / 'v016_learning/eccentric_coverage_gp_v93'
ROOT = HOME / 'v016_learning/autonomous_objective_gp_v100'
DATA = HOME / 'v016_dataset/eccentric_coverage_gp_v93'
FROZEN = HOME / 'v016_learning/backups/frozen/eccentric_coverage_gp_v93_20261021'
PREVIOUS = HOME / 'v016_learning/eccentric_feedback_v94'
PHASE = HOME / 'v016_learning/eccentric_feedback_v95'
sys.path.insert(0, str(SOURCE / 'code'))
sys.path.extend((str(PREVIOUS / 'code'), str(PHASE / 'code')))
import support as old
from support import np, read, write, load, sha, time, os

scene, physical_dir, label_dir = old.scene, old.physical_dir, old.label_dir
TAU = 6e-6
DYNAMIC_TRAIN = ('T006', 'T010', 'T014')
DIM = 4
FD_STEP = .002
BOUND = .03
TRUST = .005
FORCE_SCALE = .01
Q_SCALE = .0001
V_SCALE = 1.
MAX_ITERATIONS = 2
MAX_TRAIN_RUNS = 63
HOST_BUDGET_S = 7200
TAGS = ('force_only', 'force_qv')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def prepared_path(name):
    receipt = SOURCE / 'prepared' / (name+'_source.json')
    return Path(read(receipt)['source']) if receipt.exists() else SOURCE / 'prepared' / (name+'.npz')


def records():
    return read(SOURCE / 'models/circle/fit.json')['per_body_trajectory']


def status(stage, **kw):
    if (ROOT / 'STOP_REQUESTED').exists():
        raise RuntimeError('Stop requested at a stage boundary')
    value = dict(stage=stage, updated=time.time(), pid=os.getpid(), **kw)
    write(ROOT / 'state/status.json', value)
    with (ROOT / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value)+'\n')
    print(stage, kw, flush=True)


def verify_sources():
    for filename in ('source_manifest.json', 'run_manifest.json'):
        path = ROOT / filename
        if path.exists():
            for p, expected in read(path).items():
                if sha(p) != expected:
                    raise ValueError('Bound source changed: '+p)


def evaluator():
    result = old.evaluator()
    result.ROOT, result.DATA = ROOT, DATA
    def configure():
        old.configure()
        old.base.ROOT = ROOT
        old.base.r74.ROOT = ROOT
    result.configure = configure
    result.verify = verify_sources
    result.report = lambda: None
    return result
