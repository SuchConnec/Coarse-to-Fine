"""Build the frozen speed-only W01 dataset and resume its GP evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import run_w01_speed_references as native
from run_reference_feedback import sha256, write_status


HERE = Path(__file__).resolve().parent
ARCHIVE = Path('F:/Coarse-to-Fine/W01-C2F')
TRAIN_ARCHIVE = ARCHIVE/'multicase_speed_01_retry01'
OLD_TEST = ARCHIVE/'multicase_speed_kernel_holdouts_01'
ROOT = ARCHIVE/'speed_reference_pd_20261125_01'
SPEEDS = {'speed_1p90': 1.90, 'speed_1p925': 1.925, 'speed_1p95': 1.95,
          'speed_1p975': 1.975, 'speed_2p00': 2.00, 'speed_1p9375': 1.9375, 'speed_1p9625': 1.9625}
PROMOTE = {'speed_1p925': OLD_TEST, 'speed_1p95': TRAIN_ARCHIVE, 'speed_1p975': OLD_TEST}
HOLDOUTS = ('speed_1p9375', 'speed_1p9625')
ENDPOINTS = ('speed_1p90', 'speed_2p00')
DATA_JOBS = (*HOLDOUTS, *PROMOTE)
CPU_BY_JOB = dict(zip(DATA_JOBS, (2, 4, 6, 8, 10)))
TARGET = Path('target_native_025/w01_target.bin')
FORCE = Path('labels_native/correction_native.bin')
BINS = Path('force_bins/avg2us/interval_table.npz')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def now():
    return datetime.now(timezone.utc).isoformat()


def configured_starter(repo, run, name, executable, *arguments, cpu, timeout):
    if name != 'starter':
        return ORIGINAL_NATIVE(repo, run, name, executable, *arguments, cpu=cpu, timeout=timeout)
    command = ['wsl.exe', '-d', 'Ubuntu', '--cd', '/dev/shm', '--exec', 'python3', '-B', '-u',
               native.linux(Path(__file__)), 'starter-ram', '--repo', native.linux(repo),
               '--run-dir', native.linux(run)]
    import time
    started = time.time_ns()
    with (run/'starter.log').open('xb') as stream:
        rc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout+60).returncode
    ended = time.time_ns()
    for filename, value in [('starter_start_ns.txt', started), ('starter_end_ns.txt', ended),
                            ('starter_exit_code.txt', rc)]:
        (run/filename).write_text(f'{value}\n', encoding='ascii')
    if rc:
        raise RuntimeError(f'W01 Starter exited {rc} at {run}')
    scratch_receipt = run/'starter_scratch_receipt.json'
    write_status(scratch_receipt, {**read(scratch_receipt), 'run_location': 'WSL RAM /dev/shm'})
    return dict(exit_code=0, seconds=(ended-started)*1e-9, binary_sha256=sha256(executable))


ORIGINAL_NATIVE = native.native_program


def stage_row(root, case):
    folder = root/'cases'/case
    source = (PROMOTE[case]/case if case in PROMOTE else
              TRAIN_ARCHIVE/case if case == 'speed_1p90' else folder)
    status = source/'status.json' if case == 'speed_1p90' else folder/'status.json'
    active = read(status) if status.is_file() else {}
    train = case not in HOLDOUTS
    if case == 'speed_1p90':
        complete = (active.get('phase') == 'complete' and
                    active.get('stages', {}).get('force_labels', {}).get('passed') is True)
    else:
        complete = active.get('phase') == 'complete'
    coarse, fine = source/'coarse_raw', source/'fine_f2'
    if case == 'speed_2p00':
        _, reference, raw_native = native.paths(native.REPO)
        coarse = raw_native/'matched_diag_01/r1_raw'
        fine = reference/'F2_candidate_01'
    target = source/TARGET
    label_root = source if case == 'speed_1p90' else folder
    return dict(id=case, speed_m_s=SPEEDS[case], role='train' if train else 'heldout',
                target=str(target) if train else None, native_force=str(label_root/FORCE) if train else None,
                bins=str(label_root/BINS) if train else None, coarse=str(coarse), fine=str(fine),
                source_target=str(target), scoring=str(folder/'scoring_halfstep_90ms/target.bin') if not train else None,
                status_path=str(status), phase=active.get('phase', 'pending'),
                acceptance=('accepted_for_training' if train else 'heldout_reference_complete') if complete else 'pending',
                acceptance_scope='Verified F2 and target/impulse labels for the existing reference-PD scheme'
                if train else 'Verified F2 and scoring export reserved for evaluation')


def dataset(root):
    rows = [stage_row(root, case) for case in SPEEDS]
    report = dict(schema='w01_speed_reference_pd_dataset_v1', date_beijing='2026-11-25',
                  updated_utc=now(), root=str(root), varied_parameter='prescribed_rolling_speed_m_s',
                  native_reference_step_s=native.DT, native_reference_end_s=native.STOP,
                  native_validation_end_s=.09, acquired_train=sum(r['acceptance']=='accepted_for_training' for r in rows),
                  acquired_heldout=sum(r['acceptance']=='heldout_reference_complete' for r in rows), cases=rows)
    write_status(root/'dataset.json', report)
    return report


def copy_endpoint(root):
    from fit_w01_speed_surrogates import training_cases
    source = training_cases(TRAIN_ARCHIVE)[1]
    folder = root/'cases'/'speed_2p00'
    folder.mkdir(exist_ok=False)
    receipts = {}
    for name, path, relative in [('target', source.target, TARGET), ('native_force', source.native_force, FORCE),
                                 ('bins', source.bins, BINS)]:
        out = folder/relative
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out)
        digest = sha256(path)
        if sha256(out) != digest:
            raise ValueError(f'Copied 2.00 m/s artifact changed: {out}')
        receipts[name] = dict(origin=str(path), path=str(out), sha256=digest, bytes=out.stat().st_size)
    write_status(folder/'status.json', dict(phase='complete', artifacts=receipts,
                 origin='Existing canonical 2.00 m/s audited W01 reference/probe bins'))


def promote(root, repo, case, cpu):
    source = PROMOTE[case]/case
    saved = read(source/'status.json')
    stages = saved['stages']
    if (saved['phase'] != 'complete' or saved['config']['speed_mps'] != SPEEDS[case]
            or not stages['fine_audit']['passed']):
        raise ValueError(f'Expected the completed audited {case} F2 source')
    folder = root/'cases'/case
    folder.mkdir(exist_ok=False)
    status = folder/'status.json'
    fine_target = source/TARGET
    digest = stages['target_exact_constraints']['sha256']
    if sha256(fine_target) != digest or not read(fine_target.with_name('target_audit.json'))['passed']:
        raise ValueError(f'Archived training target audit differs for {case}')
    raw = source/'coarse_raw'
    record = dict(phase='force_probe', source=str(source), target=str(fine_target), target_sha256=digest,
                  cpu=cpu, started_utc=now(), fine_audit=stages['fine_audit'], stages={})
    write_status(status, record)
    try:
        for key, call in (
                ('force_probe', lambda: native.capture_probe(repo, raw, fine_target, folder/'probe_native', cpu, digest)),
                ('force_labels', lambda: native.audited_labels(folder/'probe_native', fine_target, folder/'labels_native')),
                ('force_bins', lambda: native.prepare_bins(folder/FORCE, folder/'force_bins',
                                                          record['stages']['force_labels']['sha256']))):
            print(f'{case}: {key}', flush=True)
            record['phase'] = key
            write_status(status, record)
            record['stages'][key] = call()
        record.update(phase='complete', completed_utc=now())
    except Exception as error:
        record.update(failed_stage=record['phase'], phase='failed', error=repr(error))
        raise
    finally:
        write_status(status, record)


def worker(root, repo, case):
    cpu = CPU_BY_JOB[case]
    native.add_import_paths(repo)
    native.native_program = configured_starter
    if case in HOLDOUTS:
        args = SimpleNamespace(output=root/'cases', repo=repo, cpu=cpu, resume=False, stage='launch')
        native.process_case(args, 'heldout', case=(case, SPEEDS[case]))
    else:
        promote(root, repo, case, cpu)


def logged(root, log_name, command):
    with (root/'logs'/log_name).open('xb') as stream:
        status = subprocess.run(command, cwd=HERE.parent, stdout=stream, stderr=subprocess.STDOUT).returncode
    if status:
        raise RuntimeError(f'{log_name} exited {status}')


def evaluate(root, repo):
    manifest = dataset(root)
    if manifest['acquired_train'] != 5 or manifest['acquired_heldout'] != 2:
        raise ValueError('Evaluation needs the frozen five training speeds and two verified held-out references')
    (root/'models').mkdir(exist_ok=True)
    for case in HOLDOUTS:
        logged(root, f'{case}_fit.log', [sys.executable, '-B', '-u', str(HERE/'fit_w01_speed_dataset_gp.py'),
               '--manifest', str(root/'dataset.json'), '--speed', str(SPEEDS[case]), '--out', str(root/'models'/case)])
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = []
        for case, cpu in zip(HOLDOUTS, (2, 4)):
            command = ['wsl.exe', '-d', 'Ubuntu', '--exec', 'env', f'TMPDIR={native.linux(root)}/scratch',
                       'python3', '-B', '-u', native.linux(HERE/'run_w01_speed_dataset_gp.py'), 'solve',
                       '--root', native.linux(root), '--case', case, '--speed', str(SPEEDS[case]), '--cpu', str(cpu)]
            futures.append(pool.submit(logged, root, f'{case}_rollout.log', command))
        for result in as_completed(futures):
            result.result()
    for case in HOLDOUTS:
        logged(root, f'{case}_score.log', [sys.executable, '-B', '-u', str(HERE/'run_w01_speed_dataset_gp.py'),
               'score', '--root', str(root), '--case', case, '--speed', str(SPEEDS[case])])


def campaign(root, repo):
    for name in ('cases', 'logs', 'scratch'):
        (root/name).mkdir(exist_ok=True)
    summary = dict(phase='generating', pid=os.getpid(), started_utc=now(), jobs={})
    report = root/'campaign_status.json'
    if report.exists():
        raise FileExistsError(report)
    write_status(report, summary)
    dataset(root)
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(logged, root, f'{case}_data.log',
                     [sys.executable, '-B', '-u', str(Path(__file__)), 'worker', '--root', str(root),
                      '--repo', str(repo), '--case', case]): case for case in DATA_JOBS}
            futures[pool.submit(copy_endpoint, root)] = 'speed_2p00'
            for job in as_completed(futures):
                case = futures[job]
                try:
                    job.result()
                    summary['jobs'][case] = {'status': 'complete', 'utc': now()}
                except Exception as error:
                    summary['jobs'][case] = {'status': 'failed', 'error': repr(error), 'utc': now()}
                dataset(root)
                write_status(report, summary)
        if any(item['status'] != 'complete' for item in summary['jobs'].values()):
            raise ValueError('Dataset jobs did not all finish. See case statuses and logs.')
        summary['phase'] = 'fitting_and_verifying'
        write_status(report, summary)
        evaluate(root, repo)
        summary.update(phase='complete', completed_utc=now())
    except Exception as error:
        summary.update(phase='failed', error=repr(error), stopped_utc=now())
        raise
    finally:
        write_status(report, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('launch', 'worker', 'evaluate', 'manifest', 'starter-ram'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--repo', type=Path, default=native.REPO)
    parser.add_argument('--case', choices=DATA_JOBS)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    if args.stage == 'starter-ram':
        if os.name == 'nt' or args.run_dir is None:
            parser.error('The Starter child requires WSL and the archived run directory')
        native.TemporaryDirectory = lambda **kwargs: tempfile.TemporaryDirectory(prefix=kwargs['prefix'], dir='/dev/shm')
        sys.exit(native.starter_scratch(repo, args.run_dir.resolve()))
    root = args.root.resolve()
    if root != ROOT.resolve() or os.name != 'nt':
        parser.error(f'The Windows campaign writes only to {ROOT}')
    os.environ.update(TMP=str(root/'scratch'), TEMP=str(root/'scratch'), OPENBLAS_NUM_THREADS='2')
    if args.stage == 'worker':
        if args.case is None:
            parser.error('worker requires --case')
        worker(root, repo, args.case)
    elif args.stage == 'manifest':
        print(json.dumps(dataset(root), indent=2), flush=True)
    elif args.stage == 'evaluate':
        evaluate(root, repo)
    else:
        campaign(root, repo)


if __name__ == '__main__':
    main()
