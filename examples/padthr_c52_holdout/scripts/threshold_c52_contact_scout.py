"""Run a stock PADTHR C52 contact scout on F:."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from certify_threshold import execute
import threshold
from threshold_active_campaign import angle_tag, read_json, save
from threshold_active_fine import check_starter
from threshold_active_mesh import mesh
from threshold_contact_phases import event_report_from_run


ANGLES = tuple(range(2, 31, 2))
WIDE_ANGLES = (0., .5, 1., 1.5, *ANGLES)
ELEMENTS = 52
END_S = .100
DT_S = .4e-6
HISTORY_S = 20.e-6
HERE = Path(__file__).resolve().parent


def run_case(folder, angle, *, wide_angle=False):
    roster = WIDE_ANGLES if wide_angle else ANGLES
    if angle not in roster:
        raise ValueError('Angle is outside the selected scout roster')
    model = mesh(angle, ELEMENTS, wide_angle=wide_angle)
    receipt = threshold.prepare(folder, dt=DT_S, end=END_S, history_dt=HISTORY_S,
                                tilt_deg=angle, coarse_model=model, wide_angle=wide_angle)
    receipt.update(stage='raw_contact_scout', pad_grid_shape=list(model['grid'].shape[1:]))
    path = folder/'receipt.json'
    try:
        receipt['status'] = 'starter_running'
        save(path, receipt)
        receipt['starter_execution'] = execute(folder, 'starter_win64.exe',
            ['-i', f'{threshold.CASE}_0000.rad', '-np', '1', '-nt', '1'], 'starter.log', 300.)
        receipt['starter_warning_ids'] = check_starter(folder)
        receipt['status'] = 'engine_running'
        save(path, receipt)
        receipt['engine_execution'] = execute(folder, 'engine_win64.exe',
            ['-i', f'{threshold.CASE}_0001.rad', '-nt', '1'], 'engine.log', 1800.)
        receipt['status'] = 'native_auditing'
        save(path, receipt)
        audit = threshold.export(folder, save_trajectory=False)
        report = event_report_from_run(folder, end_s=END_S)
        save(folder/'contact_windows.json', dict(angle_deg=angle, end_s=END_S,
            fine_reference_used=False, source_t01_sha256=audit['source_t01_sha256'], **report))
        receipt.update(status='scout_completed', t01_sha256=audit['source_t01_sha256'],
                       audit_flags=[key for key, value in audit['checks'].items() if not value])
    except BaseException as error:
        receipt.update(status='failed', error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        save(path, receipt)


def format_window(bounds):
    if bounds is None:
        return '—'
    return '–'.join(f'{1000*t:.1f}' for t in bounds)


def verify_archived_windows():
    archived = (
        ('first_heel_only', HERE/'runs'/'threshold_cert_F16_r16_dt050_12p2_01', (.0072, .0119)),
        ('later_heel_only', Path('F:/Coarse-to-Fine/PADTHR-C2F/tilt_active_20261127_r01/references/a18p00'),
         (.0669, .0697)),
        ('no_overlap', HERE/'runs'/'threshold_scout_tilt12_C_dt050_100ms_01', None),
    )
    reports = []
    for expected, folder, support in archived:
        report = event_report_from_run(folder)
        got = report['windows_s'].get('shared_support')
        if report['overlap_class'] != expected or got != support and (
                got is None or support is None or any(abs(a-b) > 1e-12 for a, b in zip(got, support))):
            raise ValueError(f'Unexpected contact window on the verified archive {folder}')
        reports.append(report)
    return reports


def write_table(root, rows, failures, angles=ANGLES):
    lines = ['# C52 倾角粗筛', '',
             '以下时窗均来自 100 ms 原粗解，单位为 ms。表中星号表示窗在 100 ms 时仍活动。', '',
             '| 倾角 | 后跟第一次承载 | 前掌初触窗 | 后跟首次再接地 | 共同承载窗 |',
             '|---:|---:|---:|---:|---|']
    for angle in angles:
        if angle in failures:
            lines.append(f'| {angle:g}° | — | — | — | 求解失败 |')
        elif angle in rows:
            r = rows[angle]
            heel = r['sustained_heel_intervals_s']
            front = r['windows_s'].get('front_touch')
            recontact = f'{1000*heel[1][0]:.1f}' if len(heel) > 1 else '—'
            overlap = '；'.join(
                f'{format_window((p["start_s"], p["end_s"]))}'
                f'{"*" if p["end_s"] >= END_S-1e-12 else ""}'
                f'（{"首轮后跟" if p["heel_segment_index"] == 0 else "后跟再接地"}）'
                for p in r['overlap_intervals'])
            lines.append(f'| {angle:g}° | {format_window(heel[0] if heel else None)} | '
                         f'{format_window(front)} | {recontact} | {overlap or "缺失"} |')
    pending = root/'contact_windows.md.tmp'
    pending.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    pending.replace(root/'contact_windows.md')


def run_batch(root, workers, *, wide_angle=False, angles=None):
    if root.drive.casefold() != 'f:':
        raise ValueError('Archive the scout campaign on F:')
    if not 1 <= workers <= 4:
        raise ValueError('Use one to four single-threaded native workers')
    roster = WIDE_ANGLES if wide_angle else ANGLES
    angles = roster if angles is None else tuple(angles)
    if not angles or len(set(angles)) != len(angles) or any(angle not in roster for angle in angles):
        raise ValueError('Select distinct angles from the selected scout roster')
    cases = root/'cases'
    cases.mkdir(parents=True, exist_ok=False)
    status_path = root/'status.json'
    rows, failures = {}, {}
    save(root/'plan.json', dict(angles_deg=angles, coarse_elements=ELEMENTS, end_s=END_S,
                               native_dt_s=DT_S, history_dt_s=HISTORY_S, worker_count=workers,
                               stock_contact=True, wide_angle_placement=wide_angle,
                               source_files={name: threshold.sha256(HERE/name) for name in (
                                   'threshold_c52_contact_scout.py', 'threshold.py',
                                   'threshold_contact_phases.py', 'threshold_active_mesh.py')}))

    def publish(state):
        save(status_path, dict(state=state, pid=os.getpid(), updated=datetime.now().astimezone().isoformat(),
                               completed_angles_deg=sorted(rows), failed_angles_deg=sorted(failures),
                               pending_angles_deg=[a for a in angles if a not in rows and a not in failures]))

    def worker(angle):
        tag = angle_tag(angle)
        folder = cases/tag
        worker_options = ['--wide-angle'] if wide_angle else []
        with (root/f'{tag}.log').open('wb') as log:
            outcome = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), str(folder),
                                      '--angle', str(angle), *worker_options], cwd=root, stdout=log,
                                     stderr=subprocess.STDOUT, check=False)
        if outcome.returncode:
            raise RuntimeError(f'Exit code {outcome.returncode}. See {tag}.log')
        return read_json(folder/'contact_windows.json')

    publish('verifying_archived_windows')
    try:
        save(root/'archive_window_checks.json', verify_archived_windows())
    except Exception:
        publish('failed_archive_window_check')
        raise
    publish('running')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, angle): angle for angle in angles}
        for future in as_completed(futures):
            angle = futures[future]
            try:
                rows[angle] = future.result()
            except Exception as error:
                failures[angle] = str(error)
            save(root/'contact_windows.json', dict(cases=[rows[a] for a in sorted(rows)], failed=failures))
            write_table(root, rows, failures, angles)
            publish('running')
    publish('finished_with_failures' if failures else 'finished')
    print(json.dumps(dict(completed=len(rows), failed=failures), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--angle', type=float, choices=WIDE_ANGLES)
    selection.add_argument('--angles', type=float, nargs='+', choices=WIDE_ANGLES)
    parser.add_argument('--wide-angle', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.angle is None:
        run_batch(args.folder.resolve(), args.workers, wide_angle=args.wide_angle, angles=args.angles)
    else:
        run_case(args.folder.resolve(), args.angle, wide_angle=args.wide_angle)
