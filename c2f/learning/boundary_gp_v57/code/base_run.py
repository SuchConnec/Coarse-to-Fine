"""One fixed 18-case fit followed by two full autonomous FEM evaluations."""
from __future__ import annotations
import argparse
import gc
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
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import pipeline as p
import joblib
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'code'
OLD = ROOT.parent / 'local_contact_gp_v45'
ARM = 'local18'
read, write, sha = p.read, p.write, p.sha
SELECTION = read(ROOT / 'selection.json')
p.ROOT = p.base.ROOT = ROOT
p.CODE = CODE
p.TRAIN = SELECTION['new_train']
p.DEV = SELECTION['validation']


def report():
    lines = ['# Local-contact GP v46: 18-case controlled expansion', '',
             'Development validation only. One fit; fixed features, kernel and labels.', '',
             '| Cases | Rows | Input width | Setup s | Fit s | Maximum train force % |',
             '|---:|---:|---:|---:|---:|---:|']
    path = ROOT / 'arms' / ARM / 'fit.json'
    if path.exists():
        r = read(path)
        lines += [f"| {len(r['training_cases'])} | {r['rows']} | {r['features']} | {r['setup_s']:.3f} | {r['fitting_s']:.3f} | {100*r['max_train_force']:.5f} |"]
    lines += ['', '| Case | 12-case offline force % | 18-case offline force % |', '|---|---:|---:|']
    for path in sorted((ROOT / 'arms' / ARM / 'offline').glob('*/metrics.json')):
        r = read(path)
        old = read(OLD / 'arms/pilot_local_contact/offline' / r['case'] / 'metrics.json')
        lines += [f"| {r['case']} | {100*old['relative_l2']:.5f} | {100*r['relative_l2']:.5f} |"]
    lines += ['', '| Case | Training cases | q RMS mm | v RMS m/s | Final q mm | Prediction ms | Engine s | Accepted |',
              '|---|---:|---:|---:|---:|---:|---:|---|']
    for cid in SELECTION['full_FEM_cases']:
        for root, arm, count in ((OLD, 'pilot_local_contact', 12), (ROOT, ARM, 18)):
            path = root / 'fem' / arm / cid / '1896us/summary.json'
            if not path.exists():
                continue
            r = read(path); e = r['result']['error']
            # Result timing schema is kept verbatim in the accompanying JSON.
            lines += [f"| {cid} | {count} | {e['position_rms_mm']:.6f} | {e['velocity_rms_m_s']:.6f} | {e['last_position_rms_mm']:.6f} | {r['latency']['mean_ms']:.3f} | {engine_time(r):.3f} | {r['gate']['passed']} |"]
    lines += ['', 'FEM errors use the projected n120 target. Engine wall time includes IPC and outputs.',
              'See diagnostics/REPORT.md for S017 impulse and separation-velocity accounting.',
              'V001 remains a regression case; compare its actual numbers even if both runs pass.']
    if (ROOT / 'outcome.json').exists():
        lines += ['', '```json', json.dumps(read(ROOT / 'outcome.json'), indent=2), '```']
    (ROOT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def engine_time(row):
    timing = row['result'].get('timing', {})
    return float(timing.get('engine_wall_s', row['result'].get('engine_wall_s', float('nan'))))


p.report = report


def prepare():
    if (ROOT / 'manifest.json').exists():
        raise RuntimeError('Prepared source cannot be overwritten')
    original = read(OLD / 'config.json')
    allowed = p.base.selection()['train']
    assert len(set(p.TRAIN)) == 18 and set(p.TRAIN) <= set(allowed)
    assert not set(p.TRAIN) & set(p.DEV)
    assert set(SELECTION['old_train']) <= set(p.TRAIN)
    cfg = {k: original[k] for k in ('theta', 'noise', 'train_gate', 'offline_FEM_limit',
            'position_rms_gate_mm', 'velocity_rms_gate_m_s', 'mass_change_max',
            'cycle_ratio_max', 'median_dt_ratio_min')}
    cfg.update(protocol='local-contact-GP-v46-coverage-only', train_ids=p.TRAIN,
        dev_ids=p.DEV, fem_cases=SELECTION['full_FEM_cases'], variant='local_contact',
        max_fits=1, max_fem=2, max_host_s=1800, max_memory_gib=16, auto_retries=0,
        threads=2, prediction_threads=8, normalization='pooled 18 TRAIN cases only',
        no_new_independent_tests=True, baseline_read_only=True,
        no_contact_changes=True, no_label_changes=True, no_hyperparameter_search=True,
        no_state_resets=True, no_force_clipping=True)
    write(ROOT / 'config.json', cfg)
    deps = [p.SOURCE / 'code/run.py', p.JOINT / 'code/online.py', p.JOINT / 'code/fem_runtime.py',
            p.JOINT / 'selection.json', p.base.ENGINE, OLD / 'config.json',
            OLD / 'arms/pilot_local_contact/model.joblib',
            OLD / 'arms/pilot_local_contact/normalization.json',
            OLD / 'diagnostics/S017_v01/next_training_selection.json']
    deps += list((OLD / 'code').glob('*'))
    for cid in p.TRAIN + p.DEV:
        folder = p.base.dataset_for(cid) / 'cases' / cid
        deps += [p.base.dataset_for(cid) / 'processed' / f'{cid}.npz', folder / 'quality.json',
                 folder / 'replay/corrected/trajectory.npz', p.contact_path(cid)]
        cache = OLD / 'contact_cache' / f'{cid}.npz'
        if cache.exists():
            (ROOT / 'contact_cache').mkdir(exist_ok=True)
            for src in (cache, cache.with_suffix('.json')):
                shutil.copy2(src, ROOT / 'contact_cache' / src.name)
                deps.append(src)
    for cid in p.DEV:
        deps += [OLD / 'arms/pilot_local_contact/offline' / cid / 'metrics.json']
    for cid in SELECTION['full_FEM_cases']:
        folder = OLD / 'fem/pilot_local_contact' / cid / '1896us'
        deps += [folder / 'summary.json', folder / 'neural/trajectory.npz']
    folder = OLD / 'fem/pilot_local_contact/S017/1896us/neural'
    deps += [folder / 'otto_gpts_history.csv', folder / 'online_history.npz']
    case = p.base.dataset_for('S017') / 'cases/S017'
    deps += [case / 'reference_n120_projected/projected_trajectory.npz',
             case / 'replay/corrected/otto_gpts_history.csv',
             case / 'replay/baseline/trajectory.npz']
    write(ROOT / 'source_snapshot.json', dict(files={str(f): sha(f) for f in deps if f.is_file()}))
    files = list(CODE.glob('*')) + [ROOT / n for n in
             ('config.json', 'selection.json', 'PROTOCOL.md', 'native/contact_descriptor.dll', 'source_snapshot.json')]
    files += list((ROOT / 'contact_cache').glob('*'))
    write(ROOT / 'manifest.json', dict(files={str(f): sha(f) for f in files}, created=time.time()))
    with zipfile.ZipFile(ROOT / 'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, str(f.relative_to(ROOT)))
    write(ROOT / 'environment.json', dict(python=sys.executable, numpy=np.__version__,
          memory=psutil.virtual_memory()._asdict(), disk_D=shutil.disk_usage(ROOT)._asdict()))
    write(ROOT / 'progress.json', dict(status='prepared', updated=time.time()))
    report()


def parity():
    from online import Predictor
    work = ROOT / 'tests/deployment'
    c = p.install(ARM, 'S017', work)
    predictor = Predictor(work / 'bundle')
    c['contact'] = p.get_case('S017')['contact']
    norm = read(ROOT / 'arms' / ARM / 'normalization.json')
    assert norm['fitted_cases'] == p.TRAIN
    x, par = p.feature_case(c, norm, 'local_contact')
    table = p.restore_force(predictor.gp.predict(x, par, np.repeat([0, 1], 316)), c['record'], norm)
    selected = [0, 10, 40, 75, 120, 200, 315]
    errors = []; j = 0
    try:
        tr = c['tr']
        for t, xx, vv in zip(tr['times'], tr['x'], tr['v']):
            predictor.observe(t, xx, vv)
            if j < len(selected) and abs(t-c['data']['label_starts'][selected[j]]) < 2e-12:
                force = predictor.predict(float(t))
                np.testing.assert_allclose(force, table[selected[j]], atol=.03, rtol=1e-5)
                errors.append(float(np.max(np.abs(force-table[selected[j]]))))
                j += 1
        assert j == len(selected)
        write(ROOT / 'tests/deployment_parity.json', dict(passed=True, case='S017',
              max_force_error_N=max(errors), training_only_normalization=True, selected_frames=selected))
    finally:
        predictor.evaluator.close()
        predictor.compute_limits.restore_original_limits()
    del c, predictor
    gc.collect()


def worker():
    begun = time.perf_counter()
    try:
        with (ROOT / 'WORKER_STARTED').open('x') as f:
            f.write(str(os.getpid()))
        p.verify_manifest()
        p.preflight()
        fit = p.fit(ARM, p.TRAIN, 'local_contact')
        if not fit['passed']:
            write(ROOT / 'outcome.json', dict(status='stopped', reason='training interpolation gate failed'))
            return
        assert fit['rows'] == 11376 and fit['features'] == 3491
        p.evaluate(ARM)
        parity()
        wsl = subprocess.run(['wsl.exe', '-d', 'Ubuntu', '--', '/bin/true'], capture_output=True, timeout=40)
        if wsl.returncode:
            write(ROOT / 'outcome.json', dict(status='FEM_pending', returncode=wsl.returncode,
                  stdout=wsl.stdout.decode(errors='replace'), stderr=wsl.stderr.decode(errors='replace')))
            return
        rows = []
        for cid in SELECTION['full_FEM_cases']:
            metric = read(ROOT / 'arms' / ARM / 'offline' / cid / 'metrics.json')
            if metric['relative_l2'] > read(ROOT / 'config.json')['offline_FEM_limit']:
                write(ROOT / 'fem' / ARM / cid / 'SKIPPED.json', dict(reason='offline force exceeds frozen safety gate'))
                continue
            row = p.fem(ARM, cid, p.FULL_END)
            rows.append(row)
            if not row['stability_passed']:
                break
        if any(r['case'] == 'S017' for r in rows):
            p.status('S017_impulse_diagnosis')
            from diagnose import main as diagnose
            diagnose()
        p.verify_manifest()
        write(ROOT / 'outcome.json', dict(status='completed', elapsed_s=time.perf_counter()-begun,
              training_cases=18, fits=1, FEM_cases=[r['case'] for r in rows],
              acceptance_passed=len(rows)==2 and all(r['gate']['passed'] for r in rows),
              new_independent_tests=False, baseline_replaced=False, automatic_iteration=False))
    except BaseException:
        write(ROOT / 'outcome.json', dict(status='failed', traceback=traceback.format_exc(), elapsed_s=time.perf_counter()-begun))
        raise
    finally:
        report()
        outcome = read(ROOT / 'outcome.json')
        write(ROOT / 'progress.json', dict(status=outcome['status'], updated=time.time()))


def host():
    cfg = read(ROOT / 'config.json'); start = time.monotonic(); peak = 0; reason = None
    with (ROOT / 'worker.log').open('w') as log:
        child = subprocess.Popen([sys.executable, '-B', '-u', str(CODE / 'run.py'), '--worker'],
            cwd=CODE, stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
        write(ROOT / 'host.json', dict(host_pid=os.getpid(), worker_pid=child.pid, started=time.time()))
        while child.poll() is None:
            try:
                process = psutil.Process(child.pid)
                children = process.children(recursive=True)
                memory = 0
                for item in [process] + children:
                    try:
                        memory += item.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, memory)
                if time.monotonic()-start > cfg['max_host_s'] or memory > cfg['max_memory_gib']*2**30 or (ROOT / 'STOP_REQUESTED').exists():
                    reason = 'resource or user stop guard'
                    for item in reversed(children):
                        try:
                            item.terminate()
                        except psutil.NoSuchProcess:
                            pass
                    child.terminate()
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        child.kill(); child.wait(timeout=15)
                    break
            except psutil.NoSuchProcess:
                pass
            time.sleep(2)
        child.wait()
    write(ROOT / 'host_exit.json', dict(worker_exit_code=child.returncode, reason=reason,
          elapsed_s=time.monotonic()-start, peak_process_tree_rss_gib=peak/2**30))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    for name in ('prepare', 'worker', 'host', 'launch'):
        mode.add_argument('--'+name, action='store_true')
    args = ap.parse_args()
    if args.prepare:
        prepare()
    elif args.worker:
        worker()
    elif args.host:
        host()
    else:
        if (ROOT / 'host.json').exists() or (ROOT / 'LAUNCHED').exists():
            raise RuntimeError('Already launched; no automatic restart')
        with (ROOT / 'LAUNCHED').open('x') as f:
            f.write(str(time.time()))
        with (ROOT / 'host.log').open('w') as log:
            child = subprocess.Popen([sys.executable, '-B', '-u', str(CODE / 'run.py'), '--host'],
                cwd=CODE, stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
        print(json.dumps(dict(host_pid=child.pid, root=str(ROOT))))
