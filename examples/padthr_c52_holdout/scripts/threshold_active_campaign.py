"""Run an unattended PADTHR training-data campaign on the F drive."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np

from threshold_active_acquisition import select_next
from threshold_active_case import PhysicalGateError, case, read_json, stage_seed
from threshold_active_fine import fine_native_check, run_fine
from threshold_replay import BASE, sha


HERE = Path(__file__).resolve().parent
SEEDS_DEG = (18.0, 20.0)
DEVELOPMENT_DEG = (19.0,)
HOLDOUT_DEG = (18.25, 19.75)
GRID_DEG = tuple(round(18.0 + index * .05, 2) for index in range(41))
TRAIN_GRID_DEG = tuple(angle for angle in GRID_DEG if angle not in (*DEVELOPMENT_DEG, *HOLDOUT_DEG))
MIN_FREE_BYTES = 32 * 1024**3


def now():
    return datetime.now().astimezone()


def angle_tag(angle):
    return 'a' + format(angle, '.2f').replace('.', 'p')


def save(path, payload):
    temp = path.with_suffix('.tmp')
    BASE.write_json(temp, payload)
    temp.replace(path)


def wait_for_probe(probe):
    status = probe/'case_status.json'
    deadline = time.monotonic() + 2400
    while time.monotonic() < deadline:
        if status.is_file():
            record = read_json(status)
            if record['state'] in ('accepted', 'physics_rejected'):
                return record
            if record['state'] != 'running':
                raise RuntimeError(f'C52 gate stopped at {status}: {record}')
        time.sleep(15)
    raise TimeoutError(f'C52 gate did not produce a terminal status at {status}')


def acquisition_features(coarse, report):
    features = dict(report['acquisition_features'])
    with np.load(coarse/'data'/'nominal_2us.npz', allow_pickle=False) as nominal:
        starts = nominal['interval_start_s']
        durations = nominal['durations_s']
        linear = np.isin(nominal['dof'], ('X', 'Y'))
        if not linear.any():
            raise ValueError(f'No translational coordinates in {coarse}')
        impulses = nominal['impulse_Ns_or_Nms'][:, linear]
        efforts = np.linalg.norm(impulses, axis=1)
        for window in ('front_touch', 'shared_support'):
            start, stop = report['window_s'][window]
            overlap = np.maximum(0, np.minimum(starts + durations, stop) - np.maximum(starts, start))
            features[f'{window}_correction_impulse_norm_Ns'] = float(np.dot(efforts, overlap / durations))
    return features


def main(args):
    root = args.root.resolve(strict=True)
    if root.drive.casefold() != 'f:':
        raise ValueError('This campaign must store its results on drive F:')
    if args.until.utcoffset() is None or args.max_new < 1 or args.fine_threads < 1 or args.minimum_lead_s < 1:
        raise ValueError('Require a timezone-aware deadline and a positive case and thread budget')

    status_path = root/'campaign_status.json'
    lock_path = root/'campaign.lock'
    manifest_path = root/'dataset.json'
    if args.resume_gate:
        if read_json(status_path)['state'] != 'waiting_for_c52_gate':
            raise ValueError('Gate restart is only valid before seed processing')
    elif status_path.exists():
        raise FileExistsError(f'Preserving the previous campaign status at {root}')
    if manifest_path.exists():
        raise FileExistsError(f'Preserving the previous campaign artifacts at {root}')
    with lock_path.open('x', encoding='utf-8') as lock:
        lock.write(str(os.getpid()))
    accepted = []
    count = None
    angle = None
    folder = None
    fine = None

    def status(state, **fields):
        save(status_path, dict(state=state, pid=os.getpid(), updated=now().isoformat(),
                               coarse_elements=count, angle_deg=angle, accepted_cases=len(accepted),
                               accepted_new_cases=sum(row['role'] == 'active' for row in accepted),
                               fine_path=str(fine) if fine else None,
                               coarse_path=str(folder) if folder else None,
                               deadline=args.until.isoformat(), **fields))

    def register(report, role, fine_receipt):
        if (report['acceptance'], report['tilt_deg'], report['coarse_elements'],
                report['source_fine_t01_sha256']) != ('accepted', angle, count, fine_receipt['t01_sha256']):
            raise ValueError(f'Mismatched accepted report {folder}')
        labels = acquisition_features(folder, report)
        accepted.append(dict(angle_deg=angle, role=role, coarse_path=str(folder), fine_path=str(fine),
                             raw_path=report['raw_source'], fine_sha256=fine_receipt['t01_sha256'],
                             report=str(folder/'case_score.json'), acquisition_features=labels,
                             joint_load_transfer_pass=report['joint_load_transfer_pass'],
                             raw_baseline_diagnostic_failures=report['raw_baseline_diagnostic_failures']))
        save(manifest_path, dict(coarse_elements=count, updated=now().isoformat(), train=accepted,
                                 development_angles_deg=DEVELOPMENT_DEG, holdout_angles_deg=HOLDOUT_DEG))

    def finish(reason):
        if count != 52:
            status('finished', reason=reason)
            return
        if len(accepted) < 4:
            status('finished', reason=reason, compact_training_state='insufficient_training_angles')
            return
        from threshold_c52_compact_labels import export_dataset

        status('publishing_compact_training', reason=reason)
        compact_manifest = export_dataset(manifest_path, root/'compact_training')
        status('finished', reason=reason, compact_training_state='published',
               compact_training_manifest=str(compact_manifest))

    try:
        (root/'acquisition').mkdir(exist_ok=args.resume_gate)
        dependencies = ('threshold_replay.py', 'threshold_f16_target.py', 'threshold_pd_replay.py',
                        'threshold_tilt_gp_score.py', 'certify_threshold.py',
                        'threshold_c52_compact_labels.py', 'threshold_contact_phases.py')
        snapshot = root/'campaign_source'
        snapshot.mkdir(exist_ok=args.resume_gate)
        source_hashes = {}
        for source in sorted(set(HERE.glob('threshold_active_*.py')) | {HERE/name for name in dependencies}):
            shutil.copy2(source, snapshot/source.name)
            source_hashes[source.name] = sha(snapshot/source.name)
        save(root/'plan.json', dict(parameter='initial landing tilt in degrees',
                                    grid_deg=GRID_DEG, training_grid_deg=TRAIN_GRID_DEG,
                                    seed_angles_deg=SEEDS_DEG, development_angles_deg=DEVELOPMENT_DEG,
                                    holdout_angles_deg=HOLDOUT_DEG, fine_elements=26624,
                                    duration_s=.074, fine_dt_cap_s=.4e-6, coarse_dt_s=.4e-6,
                                    nominal_update_s=2e-6, pulse=False,
                                    acquisition='Mean integrated posterior variance reduction across normalized features',
                                    deadline=args.until.isoformat(), minimum_lead_s=args.minimum_lead_s,
                                    fine_threads=args.fine_threads, max_new_cases=args.max_new,
                                    source_path=str(HERE), source_sha256=source_hashes))
        status('waiting_for_c52_gate', gate_path=str(args.gate_dir))
        probe18 = wait_for_probe(args.gate_dir)
        score_path = args.gate_dir/'case_score.json'
        first_gate = dict(path=str(args.gate_dir), result=probe18,
                          score=str(score_path) if score_path.is_file() else None)
        decision = dict(angle_18_C52=first_gate)
        seed_probes = {}
        seed_inputs = {}
        for angle in SEEDS_DEG:
            status('verifying_f16_seed')
            source = HERE/'runs'/f'threshold_cert_tilt{int(angle)}_F16_r16_dt040_74ms_01'
            fine = stage_seed(source, root/'references'/angle_tag(angle))
            seed_inputs[angle] = (fine, fine_native_check(fine, angle))

        if probe18['state'] == 'accepted':
            seed_probes[18.0] = (args.gate_dir, read_json(score_path))
            angle = 20.0
            fine, _ = seed_inputs[angle]
            folder = root/'gate_c52_a20p00'
            status('checking_c52_at_upper_angle')
            try:
                seed_probes[angle] = (folder, case(folder, fine, angle, 52))
            except PhysicalGateError as error:
                decision['angle_20_C52'] = dict(path=str(folder), state='physics_rejected', error=str(error))
            else:
                decision['angle_20_C52'] = dict(path=str(folder), state='accepted')

        count = 52 if len(seed_probes) == len(SEEDS_DEG) else 104
        save(root/'mesh_decision.json', dict(coarse_elements=count, **decision))
        for angle in SEEDS_DEG:
            fine, receipt = seed_inputs[angle]
            folder = root/'training'/f'C{count}'/angle_tag(angle)
            if count == 52:
                folder, report = seed_probes[angle]
            else:
                raw = None
                if angle == 18.0 and args.c104_raw is not None:
                    raw_receipt = read_json(args.c104_raw/'receipt.json')
                    if raw_receipt['status'] != 'native_completed':
                        raise ValueError(f'Missing completed fallback baseline at {args.c104_raw}')
                    raw = args.c104_raw
                status('creating_seed_pair')
                report = case(folder, fine, angle, count, raw=raw)
            register(report, 'seed', receipt)
            status('seed_accepted')

        for sequence in range(1, args.max_new + 1):
            angle, folder, fine = None, None, None
            if (args.until - now()).total_seconds() < args.minimum_lead_s:
                finish('insufficient_time_to_start_another_case')
                return
            if shutil.disk_usage(root).free < MIN_FREE_BYTES:
                finish('available_storage_below_32_GiB')
                return
            observed = {row['angle_deg']: row['acquisition_features'] for row in accepted}
            eligible = [value for value in TRAIN_GRID_DEG if value not in observed]
            if not eligible:
                finish('training_grid_exhausted')
                return
            selection = select_next(observed, eligible, TRAIN_GRID_DEG)
            angle = selection['angle_deg']
            tag = angle_tag(angle)
            fine = root/'references'/tag
            folder = root/'training'/f'C{count}'/tag
            save(root/'acquisition'/f'{sequence:02d}_{tag}.json',
                 dict(**selection, selected_at=now().isoformat(), coarse_elements=count,
                      training_reports={str(row['angle_deg']): row['report'] for row in accepted}))
            status('generating_f16')
            receipt = run_fine(fine, angle, args.fine_threads)
            status('generating_coarse_and_replay')
            report = case(folder, fine, angle, count)
            register(report, 'active', receipt)
            status('active_case_accepted')
        finish('new_case_budget_reached')
    except BaseException as error:
        status('failed', error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        lock_path.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gate-dir', type=Path, required=True)
    parser.add_argument('--c104-raw', type=Path)
    parser.add_argument('--until', type=datetime.fromisoformat, required=True)
    parser.add_argument('--max-new', type=int, default=8)
    parser.add_argument('--fine-threads', type=int, default=8)
    parser.add_argument('--minimum-lead-s', type=int, default=15000)
    parser.add_argument('--resume-gate', action='store_true')
    main(parser.parse_args())
