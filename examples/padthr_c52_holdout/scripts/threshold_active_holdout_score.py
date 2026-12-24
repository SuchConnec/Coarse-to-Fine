"""Generate the score-only F16 holdout and compare three completed C52 rollouts."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np

from certify_threshold import force_metrics, rms_metrics
from threshold_active_case import completed, motion, read_json
from threshold_active_fine import NATIVE_TIMEOUT_S, fine_native_check, run_fine
import threshold_active_mesh as mesh
import threshold_replay as replay
from threshold_tilt_gp_score import FORCE_DT, SCORE_DT, event_windows, mask


HOLDOUT_ANGLES = (18.25, 19.75)
LANES = ('raw', 'nominal', 'reference_pd')
METRICS = ('local_q_um', 'local_v_mm_s', 'heel_fy_n', 'forefoot_fy_n')


def score_motion(reference, candidates, clock, *, phase_mode='legacy'):
    """Use common physical windows and the stock native force/kinematic metrics."""
    windows, contact = event_windows(reference, clock, mode=phase_mode)
    if phase_mode == 'legacy' and 'shared_support' not in windows:
        raise ValueError('The F16 holdout lacks a sustained simultaneous-support window')
    contact['source'] = 'Held-angle native F16 impulse history, opened after all three rollouts'
    scores = {}
    comparisons = {}
    for name, bounds in windows.items():
        take = mask(clock, bounds)
        if np.count_nonzero(take) < 2:
            raise ValueError(f'Insufficient scoring samples in {name}')
        per_lane = {}
        for lane, run in candidates.items():
            mv = {field: rms_metrics(run[field][take], reference[field][take], clock[take])['rms_error']
                  for field in ('local_q', 'local_v', 'global_q', 'global_v')}
            fy = force_metrics(run, reference, clock, *bounds, FORCE_DT)
            per_lane[lane] = dict(local_q_um=1e6*mv['local_q'], local_v_mm_s=1e3*mv['local_v'],
                                  heel_fy_n=fy['heel']['vertical_rms_error_n'],
                                  forefoot_fy_n=fy['forefoot']['vertical_rms_error_n'],
                                  global_q_um=1e6*mv['global_q'], global_v_mm_s=1e3*mv['global_v'])
        scores[name] = per_lane
        comparison = {}
        for baseline in ('raw', 'nominal'):
            before, feedback = per_lane[baseline], per_lane['reference_pd']
            change = {field: dict(improved=feedback[field] < before[field],
                                  reduction_percent=100*(1-feedback[field]/before[field])
                                  if before[field] else None)
                      for field in METRICS}
            change['local_q_and_v_both_improved'] = all(change[field]['improved'] for field in METRICS[:2])
            comparison[f'reference_pd_vs_{baseline}'] = change
        comparisons[name] = comparison
    return dict(windows_s=windows, contact=contact, scores=scores, comparisons=comparisons)


def wall_times(receipt):
    starter = receipt.get('starter_wall_s', (receipt.get('starter_execution') or {}).get('elapsed_s'))
    engine = receipt.get('engine_wall_s', (receipt.get('engine_execution') or {}).get('elapsed_s'))
    total = starter+engine if starter is not None and engine is not None else None
    return dict(starter=starter, engine=engine, native_total=total)


def frozen_rollouts(folder, angle):
    """Verify the sealed prediction and completed native outputs before F16 access."""
    lock_path = folder/'prediction_lock.json'
    lock = read_json(lock_path)
    training_angles = set(map(float, lock['training_angles_deg']))
    if (lock['angle_deg'] != angle or lock['uses_holdout_fine'] is not False or not training_angles
            or not all(np.isfinite(value) for value in training_angles)
            or training_angles.intersection(HOLDOUT_ANGLES)):
        raise ValueError(f'Invalid whole-angle prediction lock: {lock_path}')
    for field in ('prediction', 'model_receipt'):
        path = folder/Path(lock[f'{field}_path'])
        if replay.sha(path) != lock[f'{field}_sha256']:
            raise ValueError(f'Frozen {field} changed: {path}')
    rollout_path = folder/'rollout_receipt.json'
    rollout = read_json(rollout_path)
    lock_hash = replay.sha(lock_path)
    if rollout['prediction_lock_sha256'] != lock_hash or rollout['identical_nominal_trace'] is not True:
        raise ValueError(f'Rollouts must match the prediction lock and each other\'s nominal drive: {rollout_path}')
    receipts = {}
    for lane in LANES:
        lane_path = folder/lane
        completed(lane_path)
        receipts[lane] = read_json(lane_path/'receipt.json')
    return lock, lock_hash, replay.sha(rollout_path), receipts


def score_holdout(case_folder, fine_folder, angle, *, threads=8, timeout_s=NATIVE_TIMEOUT_S, phase_mode='legacy'):
    """Generate F16 if needed and write final holdout scoring once native lanes are sealed."""
    started = time.perf_counter()
    folder, fine_folder = Path(case_folder).resolve(), Path(fine_folder).resolve()
    angle = float(angle)
    if angle not in HOLDOUT_ANGLES:
        raise ValueError(f'Expected a fixed whole-angle holdout in {HOLDOUT_ANGLES}')
    if phase_mode not in ('legacy', 'multi'):
        raise ValueError(f'Unknown contact phase mode: {phase_mode}')
    output = folder/'final_score.json'
    if output.exists():
        raise FileExistsError(f'Preserving the recorded holdout score: {output}')
    mesh.configure(angle, 52)
    lock, lock_hash, rollout_hash, receipts = frozen_rollouts(folder, angle)
    clock = np.arange(round(replay.END/SCORE_DT)+1)*SCORE_DT
    candidates = {lane: motion(folder/lane, clock) for lane in LANES}
    audited_lanes = {}
    for lane in LANES:
        audit_path = folder/lane/'audit.json'
        if audit_path.is_file():
            audit = read_json(audit_path)
            checks = audit.get('checks')
            if checks:
                audited_lanes[lane] = dict(checks=checks, passed=all(checks.values()),
                                          failed_checks=[name for name, ok in checks.items() if not ok])

    started_fine = time.perf_counter()
    fine_receipt = (fine_native_check(fine_folder, angle) if fine_folder.exists()
                    else run_fine(fine_folder, angle, threads, timeout_s=timeout_s))
    fine_stage_wall = time.perf_counter() - started_fine
    reference = motion(fine_folder, clock, fine=True)
    report = dict(held_angle_deg=angle, coarse_elements=52,
                  fine_elements=fine_receipt['geometry']['moving_q4'], common_free_rubber_nodes=len(replay.FREE),
                  comparison_clock_s=SCORE_DT, force_bin_s=FORCE_DT, native_coarse_dt_s=replay.DT,
                  duration_s=replay.END, phase_mode=phase_mode,
                  reference_use='Final physical-time scoring and event detection only',
                  training_angles_deg=lock['training_angles_deg'], prediction_lock_sha256=lock_hash,
                  rollout_receipt_sha256=rollout_hash, prediction_sha256=lock['prediction_sha256'],
                  model_receipt_sha256=lock['model_receipt_sha256'], fine_t01_sha256=fine_receipt['t01_sha256'],
                  fine_path=str(fine_folder), lane_paths={lane: str(folder/lane) for lane in LANES},
                  native_lane_physical_audits=audited_lanes,
                  **score_motion(reference, candidates, clock, phase_mode=phase_mode))
    report['timing_s'] = {lane: wall_times(receipt) for lane, receipt in {'F16': fine_receipt, **receipts}.items()}
    report['fine_stage_elapsed_s'] = fine_stage_wall
    report['final_scoring_workflow_elapsed_s'] = time.perf_counter() - started
    report['scored_at'] = datetime.now().astimezone().isoformat()
    pending = output.with_suffix('.json.tmp')
    replay.BASE.write_json(pending, report)
    pending.replace(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_folder', type=Path)
    parser.add_argument('--fine-folder', type=Path, required=True)
    parser.add_argument('--angle', type=float, choices=HOLDOUT_ANGLES, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--timeout-s', type=float, default=NATIVE_TIMEOUT_S)
    parser.add_argument('--phase-mode', choices=('legacy', 'multi'), default='legacy')
    args = parser.parse_args()
    report = score_holdout(args.case_folder, args.fine_folder, args.angle, threads=args.threads,
                           timeout_s=args.timeout_s, phase_mode=args.phase_mode)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
