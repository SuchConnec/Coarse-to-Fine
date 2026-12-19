"""Eight bounded diagnostics with the frozen own-body GP; no new fitting."""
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
sys.modules['run'] = sys.modules[__name__]
import frozen_run as prior

p, parent = prior.p, prior.parent
ROOT, CODE, HOME, BASE = prior.ROOT, prior.CODE, prior.HOME, prior.BASE
DATA = HOME / 'v016_dataset/gp_boundary_v57'
prior.DATA = DATA
SELECTION = prior.SELECTION
ARM = 'local36'
read, write, sha = p.read, p.write, p.sha
_generator = None


def generator():
    global _generator
    if _generator is None:
        spec = importlib.util.spec_from_file_location('boundary_v57_generator', prior.GENERATOR)
        _generator = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = _generator
        spec.loader.exec_module(_generator)
        _generator.EXTENDED.install()
        original = _generator.status
        def relay(root, stage, **extra):
            extra['total'] = 8
            original(root, stage, **extra)
            p.status('generation_' + stage, **extra)
        _generator.status = relay
        sys.path.insert(0, str(CODE))
    return _generator


def report():
    lines = ['# Frozen single-body GP boundary diagnostics v57', '',
        'Eight development diagnostics, not a new fitting or final blind-test campaign.',
        'Model: local36, fixed TRAIN normalization. No target-state reset or future input.',
        f"Data READY: {len(list((DATA / 'cases').glob('*/READY')))}/8.", '',
        '| Case | Stratum | TRAIN36 hull | Speed m/s | Ratio 1 | Ratio 2 | Pose 1 deg | Pose 2 deg |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for cid in SELECTION['test']:
        r = SELECTION['records'][cid]
        lines.append(f"| {cid} | {r['stratum']} | {r['train36_hull']['inside']} | {r['relative_speed_m_s']:.6f} | {r['axis_ratio_1']:.6f} | {r['axis_ratio_2']:.6f} | {r['angle_1_deg']:.6f} | {r['angle_2_deg']:.6f} |")
    lines += ['', '| Case | q RMS mm | v RMS m/s | Final q mm | Query mean ms | Engine s | Gates passed |',
        '|---|---:|---:|---:|---:|---:|---|']
    for cid in SELECTION['test']:
        path = ROOT / 'fem' / ARM / cid / '1896us/summary.json'
        if path.exists():
            row = read(path); e = row['result']['error']
            lines.append(f"| {cid} | {e['position_rms_mm']:.6f} | {e['velocity_rms_m_s']:.6f} | {e['last_position_rms_mm']:.6f} | {row['latency']['mean_ms']:.3f} | {parent.engine_time(row):.3f} | {row['gate']['passed']} |")
    lines += ['', 'See diagnostics/REPORT.md for raw/true-label/GP and phase comparisons.',
        'Query time is one combined update of both bodies via the shared own-body model.',
        'Engine time includes inference, IPC and outputs. No model replacement or automatic tuning.']
    if (ROOT / 'outcome.json').exists():
        lines += ['', '```json', json.dumps(read(ROOT / 'outcome.json'), indent=2), '```']
    (ROOT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


prior.report = parent.report = p.report = report


def prepare():
    if (ROOT / 'manifest.json').exists():
        raise RuntimeError('Already frozen; no overwrite')
    frozen = read(ROOT / 'candidate_source.json')
    for path, expected in frozen['model_files'].items():
        assert sha(path) == expected
    g = generator()
    selected = read(ROOT / 'selection.json')
    for row in selected['records'].values():
        row['geometry'] = g.solve_geometry(row)
    write(ROOT / 'selection.json', selected); SELECTION.update(selected)
    cfg = read(BASE / 'config.json')
    cfg.update(protocol='boundary-diagnostic-v57', train_ids=p.TRAIN, dev_ids=p.DEV,
        test_ids=[], fem_cases=p.DEV, max_fits=0, max_fem=8, max_generated_cases=8,
        max_host_s=6*3600, max_memory_gib=16, auto_retries=0,
        candidate_source=frozen, independent_test=False, minimum_free_motion_s=.001,
        normalization='unchanged frozen TRAIN36 statistics',
        stop_on_data_quality_failure=True, automatic_retuning=False,
        loop_order='generate one case, offline predict, autonomous FEM, diagnose; then next case')
    write(ROOT / 'config.json', cfg)
    dc = read(HOME / 'v016_dataset/geometry_protocol_v32/config.json')
    dc.update(experiment='boundary_diagnostic_v57', dataset_root=str(DATA), case_count=8,
        cases=SELECTION['test'], seed=2026101057, training_autostart=False,
        normalization_policy='frozen TRAIN36 transforms, no new statistics',
        execution_policy='eight development diagnostics, no replacement or automatic retraining',
        original_pilot_parameter_box=read(HOME / 'v016_dataset/gp_independent_v56/config.json')['parameter_ranges'],
        frozen_train36_parameter_box={key: [low, low+span] for key, low, span in zip(
            read(ROOT/'design_audit.json')['keys'], read(ROOT/'design_audit.json')['low'],
            read(ROOT/'design_audit.json')['span'])},
        parameter_ranges={key: [min(r[key] for r in selected['records'].values()),
                               max(r[key] for r in selected['records'].values())]
                          for key in ('relative_speed_m_s', 'axis_ratio_1', 'axis_ratio_2', 'angle_1_deg', 'angle_2_deg')})
    write(DATA / 'config.json', dc)
    g.write_manifest(DATA, list(SELECTION['records'].values()))
    preflight = g.preflight(DATA)
    from diagnostic_helpers import numerical_tests
    from diagnose import metric_tests, smoke
    write(ROOT / 'tests/prelaunch.json', dict(mechanics=numerical_tests(), metrics=metric_tests(),
        generator=preflight, previous_result_metric_smoke=smoke(), candidate_hashes_verified=True,
        no_diagnostic_trajectory_exists=not (DATA / 'cases').exists()))
    sources = [p.SOURCE / 'code/run.py', p.JOINT / 'code/online.py', p.JOINT / 'code/fem_runtime.py',
        p.JOINT / 'selection.json', p.base.ENGINE, prior.GENERATOR, g.BASE.ENGINE, g.REPLAY_ENGINE,
        g.BASE.legacy.NATIVE_DLL, Path(dc['paths']['starter']), Path(dc['paths']['engine']),
        Path(dc['paths']['probe_engine'])]
    for module in list(sys.modules.values()):
        file = getattr(module, '__file__', None)
        if file and Path(file).suffix == '.py' and ('solid_ellipse_contact_eval' in str(file) or str(file).startswith(str(HOME))):
            sources.append(Path(file))
    write(ROOT / 'source_snapshot.json', dict(files={str(f): sha(f) for f in set(sources)}))
    files = [f for f in CODE.glob('*') if f.is_file()]
    files += [ROOT / name for name in ('config.json', 'selection.json', 'design_audit.json',
        'candidate_source.json', 'source_snapshot.json', 'PROTOCOL.md', 'native/contact_descriptor.dll')]
    files += [DATA / 'config.json', DATA / 'manifests/cases.jsonl']
    files += list((ROOT / 'contact_cache').glob('*'))
    files += [f for f in (ROOT / 'arms/local36').iterdir() if f.is_file()]
    write(ROOT / 'manifest.json', dict(files={str(f): sha(f) for f in files}, created=time.time()))
    with zipfile.ZipFile(ROOT / 'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.suffix != '.joblib':
                z.write(f, ('dataset/' if f.is_relative_to(DATA) else '') +
                        str(f.relative_to(DATA if f.is_relative_to(DATA) else ROOT)))
    write(ROOT / 'environment.json', dict(python=sys.executable, numpy=parent.np.__version__,
        memory=parent.psutil.virtual_memory()._asdict(), disk_D=shutil.disk_usage(ROOT)._asdict()))
    write(ROOT / 'progress.json', dict(status='prepared', updated=time.time()))
    report()


def record_data(completed):
    files = [DATA / 'processed' / (cid + '.npz') for cid in completed]
    files += [f for cid in completed for f in (DATA / 'cases' / cid).rglob('*.json')]
    write(ROOT / 'generated_data_manifest.json', dict(files={str(f): sha(f) for f in files}, completed=completed))


def worker():
    begun = time.perf_counter(); completed = []; fem_cases = []
    try:
        with (ROOT / 'WORKER_STARTED').open('x') as f:
            f.write(str(os.getpid()))
        p.verify_manifest(); p.preflight()
        parent.ARM = ARM
        parent.parity()
        g = generator(); p.verify_manifest()
        subprocess.run(['wsl.exe', '-d', 'Ubuntu', '--', '/bin/true'], check=True, timeout=40)
        from diagnose import case_metrics, summarize
        for cid in SELECTION['test']:
            if shutil.disk_usage(DATA).free < 25*2**30:
                raise RuntimeError('Less than 25 GiB free data space')
            folder = DATA / 'cases' / cid
            if folder.exists():
                raise RuntimeError('Existing case directory requires inspection; no overwrite')
            tic = time.perf_counter()
            g.run_case(DATA, read(DATA / 'config.json'), SELECTION['records'][cid], len(completed))
            quality = read(folder / 'quality.json')
            if quality['contact']['free_motion_s'] < .001:
                write(folder / 'DIAGNOSTIC_QUALITY_FAILED.json', dict(reason='Less than 1 ms free motion'))
                raise RuntimeError('Free-motion quality gate failed: ' + cid)
            write(folder / 'generation_timing.json', dict(wall_s=time.perf_counter()-tic))
            completed.append(cid); record_data(completed)
            p.DEV = [cid]
            try:
                p.evaluate(ARM)
            finally:
                p.DEV = SELECTION['validation']
            write(ROOT / 'arms' / ARM / 'offline.json',
                [read(f) for f in sorted((ROOT / 'arms' / ARM / 'offline').glob('*/metrics.json'))])
            metric = read(ROOT / 'arms' / ARM / 'offline' / cid / 'metrics.json')
            if metric['relative_l2'] > read(ROOT / 'config.json')['offline_FEM_limit']:
                write(ROOT / 'fem' / ARM / cid / 'SKIPPED.json', dict(reason='Frozen 25 percent offline safety limit'))
            else:
                row = p.fem(ARM, cid, p.FULL_END); fem_cases.append(cid)
                if not row['stability_passed']:
                    write(ROOT / 'outcome.json', dict(status='stopped', reason='FEM stability failed',
                        case=cid, generated_cases=completed, FEM_cases=fem_cases, fits=0))
                    return
            p.status('case_diagnosis', case=cid, completed=len(completed), total=8)
            case_metrics(cid); summarize(); report()
            p.verify_manifest()
        decision = summarize()
        write(ROOT / 'outcome.json', dict(status='completed', elapsed_s=time.perf_counter()-begun,
            generated_cases=completed, FEM_cases=fem_cases, fits=0, independent_test=False,
            decision=decision, automatic_retuning=False, baseline_replaced=False))
    except BaseException:
        write(ROOT / 'outcome.json', dict(status='failed', traceback=traceback.format_exc(),
            completed_cases=completed, FEM_cases=fem_cases, elapsed_s=time.perf_counter()-begun,
            fits=0, independent_test=False))
        raise
    finally:
        report()
        write(ROOT / 'progress.json', dict(status=read(ROOT / 'outcome.json')['status'],
            completed=len(completed), total=8, updated=time.time()))


def host():
    parent.host()
    if not (ROOT / 'outcome.json').exists():
        write(ROOT / 'outcome.json', dict(status='stopped', reason='Host guard or abnormal worker exit',
            host=read(ROOT / 'host_exit.json'), fits=0))
        write(ROOT / 'progress.json', dict(status='stopped', updated=time.time()))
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
            raise RuntimeError('Already launched; inspect before retrying')
        p.verify_manifest()
        with (ROOT / 'LAUNCHED').open('x') as f:
            f.write(str(time.time()))
        with (ROOT / 'host.log').open('w') as log:
            child = subprocess.Popen([sys.executable, '-B', '-u', str(CODE / 'run.py'), '--host'],
                cwd=CODE, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW)
        print(json.dumps(dict(host_pid=child.pid, root=str(ROOT), dataset=str(DATA))), flush=True)
