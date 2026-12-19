"""Four new cases and frozen autonomous GP evaluation; no fitting."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

sys.dont_write_bytecode = True
import base_run as parent

p = parent.p
ROOT, CODE = parent.ROOT, parent.CODE
HOME = ROOT.parents[1]
DATA = HOME / 'v016_dataset/gp_independent_v56'
BASE = ROOT.parent / 'local_contact_gp_coverage_v51'
PRIOR = ROOT.parent / 'grouped_gp_v55'
SELECTION = parent.SELECTION
read, write, sha = p.read, p.write, p.sha
GENERATOR = Path('C:/Users/win10/Documents/Codex/solid_ellipse_contact_eval/contact_enhancement_v01/fem/nurbs_impulse_label/run_v016_batch.py')
_generator = None
_original_selection, _original_dataset = p.base.selection, p.base.dataset_for


def selection_for_loader():
    source = _original_selection()
    return source | {'records': source['records'] | read(ROOT / 'selection.json')['records']}


def dataset_for(cid):
    return DATA if cid in SELECTION['test'] else _original_dataset(cid)


p.base.selection = selection_for_loader
p.base.dataset_for = dataset_for


def generator():
    global _generator
    if _generator is None:
        spec = importlib.util.spec_from_file_location('independent_v56_generator', GENERATOR)
        _generator = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = _generator
        spec.loader.exec_module(_generator)
        _generator.EXTENDED.install()
        original = _generator.status
        def relay(root, stage, **extra):
            extra['total'] = 4
            original(root, stage, **extra)
            p.status('generation_' + stage, **extra)
        _generator.status = relay
        sys.path.insert(0, str(CODE))
    return _generator


def report():
    lines = ['# Independent GP physical-combination test v56', '',
        'Frozen candidate: ' + SELECTION['selected_model'],
        'New test cases are not used for fitting, normalization or model choice.',
        f"Data READY: {len(list((DATA / 'cases').glob('*/READY')))}/4.", '',
        '| Case | Arm | q RMS mm | v RMS m/s | Final q mm | Query mean ms | Engine s | Pass |',
        '|---|---|---:|---:|---:|---:|---:|---|']
    for cid in SELECTION['test']:
        for arm in ('exact24', 'candidate'):
            path = ROOT / 'fem' / arm / cid / '1896us/summary.json'
            if path.exists():
                r = read(path); e = r['result']['error']
                lines.append(f"| {cid} | {arm} | {e['position_rms_mm']:.6f} | {e['velocity_rms_m_s']:.6f} | {e['last_position_rms_mm']:.6f} | {r['latency']['mean_ms']:.3f} | {parent.engine_time(r):.3f} | {r['gate']['passed']} |")
    lines += ['', 'Detailed raw/true-label/GP comparison: diagnostics/REPORT.md.',
        'Same mesh convention/material/frictionless regime; four cases are a small independent test.']
    if (ROOT / 'outcome.json').exists():
        lines += ['', '```json', json.dumps(read(ROOT / 'outcome.json'), indent=2), '```']
    (ROOT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


parent.report = p.report = report


def prepare():
    if (ROOT / 'manifest.json').exists():
        raise RuntimeError('Protocol already frozen')
    frozen = read(ROOT / 'candidate_source.json')
    for path, expected in frozen['model_files'].items():
        assert sha(path) == expected
    g = generator()
    selected = read(ROOT / 'selection.json')
    for cid, row in selected['records'].items():
        row['geometry'] = g.solve_geometry(row)
    write(ROOT / 'selection.json', selected)
    SELECTION.update(selected)
    cfg = read(BASE / 'config.json')
    cfg.update(protocol='independent-physical-combinations-v56', train_ids=p.TRAIN,
        dev_ids=[], test_ids=SELECTION['test'], fem_cases=SELECTION['test'], max_fits=0, max_fem=8,
        max_generated_cases=4, max_host_s=4*3600, max_memory_gib=16, auto_retries=0,
        candidate_source=frozen, independent_test=True, minimum_free_motion_s=.001,
        final_no_regression_ratio_max=1.10, normalization='frozen model TRAIN statistics',
        stop_on_data_quality_failure=True, automatic_retuning=False)
    write(ROOT / 'config.json', cfg)
    dc = read(HOME / 'v016_dataset/geometry_protocol_v32/config.json')
    dc.update(experiment='independent_physical_combinations_v56', dataset_root=str(DATA),
        case_count=4, cases=SELECTION['test'], seed=20261010, training_autostart=False,
        normalization_policy='read-only transforms from frozen models; no new statistics',
        execution_policy='four independent tests; no automatic retraining or failed-case replacement',
        parameter_ranges={name: [lo, hi] for name, lo, hi in zip(
            ['relative_speed_m_s', 'axis_ratio_1', 'axis_ratio_2', 'angle_1_deg', 'angle_2_deg'],
            [95., 1.55, 1.20, 17.5, -12.5], [105., 1.65, 1.30, 22.5, -7.5])})
    write(DATA / 'config.json', dc)
    g.write_manifest(DATA, list(SELECTION['records'].values()))
    preflight = g.preflight(DATA)
    from diagnostic_helpers import numerical_tests
    write(ROOT / 'tests/prelaunch.json', dict(mechanics=numerical_tests(), generator=preflight,
        candidate_hashes_verified=True, no_test_trajectory_exists=not (DATA / 'cases').exists()))
    sources = [PRIOR / 'outcome.json', PRIOR / 'final_candidate.json', p.SOURCE / 'code/run.py',
        p.JOINT / 'code/online.py', p.JOINT / 'code/fem_runtime.py', p.JOINT / 'selection.json',
        p.base.ENGINE, GENERATOR, g.BASE.ENGINE, g.REPLAY_ENGINE, g.BASE.legacy.NATIVE_DLL,
        Path(dc['paths']['starter']), Path(dc['paths']['engine']), Path(dc['paths']['probe_engine'])]
    sources += [Path(f) for f in frozen['model_files']]
    for module in list(sys.modules.values()):
        file = getattr(module, '__file__', None)
        if file and Path(file).suffix == '.py' and ('solid_ellipse_contact_eval' in str(file) or str(file).startswith(str(HOME))):
            sources.append(Path(file))
    write(ROOT / 'source_snapshot.json', dict(files={str(f): sha(f) for f in set(sources)}))
    files = [f for f in CODE.glob('*') if f.is_file()]
    files += [ROOT / n for n in ('config.json', 'selection.json', 'design_audit.json', 'candidate_source.json',
        'source_snapshot.json', 'PROTOCOL.md', 'native/contact_descriptor.dll')]
    files += [DATA / 'config.json', DATA / 'manifests/cases.jsonl']
    files += list((ROOT / 'contact_cache').glob('*')) + list((ROOT / 'arms').glob('*/*'))
    write(ROOT / 'manifest.json', dict(files={str(f): sha(f) for f in files}, created=time.time()))
    with zipfile.ZipFile(ROOT / 'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.suffix != '.joblib':
                prefix = 'dataset/' if f.is_relative_to(DATA) else ''
                z.write(f, prefix + str(f.relative_to(DATA if f.is_relative_to(DATA) else ROOT)))
    write(ROOT / 'progress.json', dict(status='prepared', updated=time.time()))
    report()


def parity(arm):
    parent.ARM = arm
    p.TRAIN = read(ROOT / 'arms' / arm / 'normalization.json')['fitted_cases']
    try:
        parent.parity()
        (ROOT / 'tests/deployment').rename(ROOT / 'tests' / ('deployment_' + arm))
        (ROOT / 'tests/deployment_parity.json').rename(ROOT / 'tests' / ('deployment_parity_' + arm + '.json'))
    finally:
        p.TRAIN = SELECTION['new_train']


def worker():
    begun = time.perf_counter(); completed = []
    try:
        with (ROOT / 'WORKER_STARTED').open('x') as f:
            f.write(str(os.getpid()))
        p.verify_manifest(); p.preflight()
        for arm in ('exact24', 'candidate'):
            parity(arm)
        g = generator()
        p.verify_manifest()
        subprocess.run(['wsl.exe', '-d', 'Ubuntu', '--', '/bin/true'], check=True, timeout=40)
        for cid in SELECTION['test']:
            if shutil.disk_usage(DATA).free < 25*2**30:
                raise RuntimeError('Less than 25 GiB free data space')
            folder = DATA / 'cases' / cid
            if folder.exists():
                raise RuntimeError('Case directory already exists; inspect before any retry')
            tic = time.perf_counter()
            g.run_case(DATA, read(DATA / 'config.json'), SELECTION['records'][cid], len(completed))
            quality = read(folder / 'quality.json')
            if quality['contact']['free_motion_s'] < .001:
                write(folder / 'INDEPENDENT_QUALITY_FAILED.json', dict(reason='Less than 1 ms free motion'))
                raise RuntimeError('Free motion gate failed: ' + cid)
            write(folder / 'generation_timing.json', dict(wall_s=time.perf_counter() - tic))
            completed.append(cid); report()
        data_files = list((DATA / 'processed').glob('*.npz'))
        data_files += [f for c in completed for f in (DATA / 'cases' / c).rglob('*.json')]
        write(ROOT / 'generated_data_manifest.json', dict(files={str(f): sha(f) for f in data_files}))
        for arm in ('exact24', 'candidate'):
            p.evaluate(arm)
        for j, cid in enumerate(SELECTION['test']):
            for arm in (('exact24', 'candidate') if j % 2 == 0 else ('candidate', 'exact24')):
                metric = read(ROOT / 'arms' / arm / 'offline' / cid / 'metrics.json')
                if metric['relative_l2'] > read(ROOT / 'config.json')['offline_FEM_limit']:
                    write(ROOT / 'fem' / arm / cid / 'SKIPPED.json', dict(reason='Frozen offline safety limit'))
                    continue
                row = p.fem(arm, cid, p.FULL_END)
                if not row['stability_passed']:
                    write(ROOT / 'outcome.json', dict(status='stopped', reason='FEM stability failed', case=cid, arm=arm))
                    return
        from diagnose import main as diagnose
        decision = diagnose()
        p.verify_manifest()
        write(ROOT / 'outcome.json', dict(status='completed', elapsed_s=time.perf_counter() - begun,
            generated_cases=completed, fits=0, independent_test=True, decision=decision, automatic_retuning=False))
    except BaseException:
        write(ROOT / 'outcome.json', dict(status='failed', traceback=traceback.format_exc(),
            completed_cases=completed, elapsed_s=time.perf_counter() - begun, independent_test=True))
        raise
    finally:
        report()
        write(ROOT / 'progress.json', dict(status=read(ROOT / 'outcome.json')['status'], updated=time.time()))


def host():
    parent.host()
    if not (ROOT / 'outcome.json').exists():
        write(ROOT / 'outcome.json', dict(status='stopped', reason='Host guard or abnormal worker exit', host=read(ROOT / 'host_exit.json')))
        report()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    for name in ('prepare', 'worker', 'host', 'launch'):
        mode.add_argument('--' + name, action='store_true')
    args = ap.parse_args()
    if args.prepare:
        prepare()
    elif args.worker:
        worker()
    elif args.host:
        host()
    else:
        if (ROOT / 'LAUNCHED').exists():
            raise RuntimeError('Already launched')
        with (ROOT / 'LAUNCHED').open('x') as f:
            f.write(str(time.time()))
        with (ROOT / 'host.log').open('w') as log:
            child = subprocess.Popen([sys.executable, '-B', '-u', str(CODE / 'run.py'), '--host'],
                cwd=CODE, stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
        print(json.dumps(dict(host_pid=child.pid, root=str(ROOT), dataset=str(DATA))), flush=True)
