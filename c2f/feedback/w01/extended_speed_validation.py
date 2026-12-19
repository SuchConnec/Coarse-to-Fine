"""Gate W01 outer-wing acquisition on a fixed non-test reference validation pair."""

from functools import lru_cache, partial
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from conditional_phase_gp import _Kriging, _matern
from fit_w01_grid_conditional_force_gp import PHASE_SPEED, REF_STEP, STEP, read_json, read_target, speed_case
from fit_w01_speed_surrogates import ProgressClock, read_drive_curve, sample_positions
from run_reference_feedback import sha256
from score_w01_radial_grid import OUTER_NODES, observer_slots, outer_ids


PLAN_SCHEMA = 'w01-outer-wing-dev-validation-plan-v1'
SCORE_SCHEMA = 'w01-outer-wing-dev-validation-score-v1'
DEVELOPMENT_SPEEDS = (1.790, 2.110)
WINDOW_S = (.076, .088)
SAMPLE_STEP_S = 2e-6
LIMITS = {'position_rms_um': .20, 'velocity_rms_m_s': .035}
KERNEL_LENGTH_M_S = .05
NUGGET = 1e-10
MIN_GAIN = .02
MAX_REGRESSION = .05
PATIENCE = 2
TOTAL_ACQUISITION_CAP = 24
TIME_ATOL_S = 3e-12
COMPARISON = Path(__file__).with_name('runs')/'speed_spacing_dev_20261129/result.json'


def reserved_speeds(manifest):
    return set(manifest['expansion_test_speeds_m_s']) | set(manifest['inherited_reserved_speeds_m_s'])


def make_plan(manifest):
    """Build the immutable dev split and numerical criteria before opening its F2 data."""
    pool = set(manifest['candidate_training_speeds_m_s'])
    seeded = set(manifest['inherited_training_speeds_m_s'])
    dev = set(DEVELOPMENT_SPEEDS)
    total_budget = min(TOTAL_ACQUISITION_CAP, manifest['new_training_budget'])
    if (manifest['grid'] != 'C64R1' or not dev <= pool or dev & (seeded | reserved_speeds(manifest))
            or any(manifest['cases'][speed_case(speed)]['role'] != 'train' for speed in dev)
            or total_budget <= len(dev)):
        raise ValueError('The fixed wing development pair must be available outside inherited and test speeds')
    return dict(
        schema=PLAN_SCHEMA, grid='C64R1', development_speeds_m_s=list(DEVELOPMENT_SPEEDS),
        canonical_speed_m_s=PHASE_SPEED, canonical_obstacle_window_s=list(WINDOW_S),
        canonical_sample_step_s=SAMPLE_STEP_S, physical_velocity_difference_s=STEP,
        absolute_error_limits=dict(LIMITS),
        score='Worst RMS divided by its limit across both development cases and both fields.',
        kernel=dict(name='Matern 3/2', affine_mean=True, speed_length_m_s=KERNEL_LENGTH_M_S, nugget=NUGGET),
        minimum_meaningful_best_gain_fraction=MIN_GAIN, maximum_single_metric_regression_fraction=MAX_REGRESSION,
        weak_batch_patience=PATIENCE,
        max_attempted_training_speeds=total_budget-len(dev),
        provisional_threshold_basis=dict(path=str(COMPARISON.resolve()),
                                         historical_33_speed_max_position_rms_um=.14184750923508602,
                                         historical_33_speed_max_velocity_rms_m_s=.02816836228615545,
                                         scope='Matched historical reference-only estimator; central development speeds.'),
        development_inputs='Audited C64R2 exact projected F2 position stream and staged C64R2 geometry/deck.',
        scope='Offline speed interpolation on 64 common outer wheel nodes; native closure validation is separate.',
        final_holdout_policy='Final holdout files are not used by development selection or scoring.')


def plan_digest(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


@lru_cache(maxsize=4)
def verified_dev_hash(path, file_identity):
    return sha256(path)


def open_reference(case, speed, grid):
    """Read one projected motion stream, with labels required only for training."""
    is_train = grid == 'C64R1'
    if is_train:
        from compact_w01_donor import compact_reference, is_compact_case

        if is_compact_case(case):
            # Development truth below always uses the independently audited C64R2 target.
            return compact_reference(case, speed, order='geometry')
    coarse = case/('coarse_r1' if is_train else 'coarse_r2')
    if not is_train and (case / 'projection_layout_c64r2/layout.json').is_file():
        coarse = case / 'projection_layout_c64r2'
    folder = case/('target_r1_025' if is_train else 'target_r2_025')
    target = folder/'w01_target.bin'
    audit_path = folder/'target_audit.json'
    geometry = read_json(coarse/'geometry.json')
    audit = read_json(audit_path)
    identity = target.stat()
    if (geometry['level'] != grid or geometry['drive_speed_mps'] != speed or geometry['dt_cap_s'] != REF_STEP
            or audit['passed'] is not True or not audit['checks'] or not all(audit['checks'].values())
            or audit.get('speed_m_s', speed) != speed or audit['bytes'] != identity.st_size
            or audit['active_dofs'] != (129 if is_train else 257)):
        raise ValueError(f'Invalid development or training projection for {speed:g} m/s: {target}')
    if is_train:
        force = read_json(case/'labels_r1/independent_audit.json')
        bins = read_json(case/'force_bins_r1/labels.json')['avg2us']
        if (force['passed'] is not True or force['speed_m_s'] != speed
                or force['target']['sha256'] != audit['sha256'] or bins['target_sha256'] != audit['sha256']
                or bins['source_sha256'] != force['labels']['sha256']):
            raise ValueError(f'Training projection is outside the audited native label chain: {target}')
    elif verified_dev_hash(target, (identity.st_size, identity.st_mtime_ns, identity.st_ino)) != audit['sha256']:
        raise ValueError(f'Development F2 target checksum changed: {target}')
    nodes, states = read_target(target, geometry['nodes'], len(geometry['wheel_nodes'])+1, audit['capture_cells'])
    moving = nodes[nodes['role'] != 0]
    slots = observer_slots(moving['id'], outer_ids(geometry))
    if np.any(moving['role'][slots] != 1) or len(slots) != OUTER_NODES:
        raise ValueError(f'Expected 64 common free wheel material nodes: {target}')
    reference = (states['state'], np.repeat(slots, 2), np.tile([0, 1], len(slots)), moving)
    source = dict(path=str(target), sha256=audit['sha256'], target_audit=str(audit_path),
                  target_audit_sha256=sha256(audit_path), speed_m_s=speed,
                  last_capture_s=float(audit['last_capture_tt_s']))
    return reference, moving['q0'][slots].reshape(-1), np.column_stack(read_drive_curve(coarse/'CONTACT_0000.rad')), source


def physical_clock(clock, speed, samples):
    times = clock.map(samples, PHASE_SPEED, speed)
    bounds = clock.map(np.asarray(WINDOW_S), PHASE_SPEED, speed)
    paired = np.column_stack((times-STEP, times)).ravel()
    return paired, bounds


def motion_error(forecast, truth):
    if (forecast.shape != truth.shape or forecast.ndim != 2 or forecast.shape[1] != 2*OUTER_NODES
            or not len(forecast) or len(forecast) % 2):
        raise ValueError('Expected matching paired XY positions at the 64 outer wheel nodes')
    delta = (forecast-truth).reshape(-1, 2, OUTER_NODES, 2)
    q = delta[:, 1]
    v = (q-delta[:, 0])/STEP
    if not np.isfinite(delta).all():
        raise ValueError('Nonfinite development motion error')
    return dict(position_rms_um=float(1e6*np.sqrt(np.mean(np.sum(q*q, axis=-1)))),
                velocity_rms_m_s=float(np.sqrt(np.mean(np.sum(v*v, axis=-1)))))


def decide(cases, plan, previous, attempted_count, coverage_ready):
    """Use comparable non-test results for bounded accuracy and plateau decisions."""
    worst = max((values['errors'][key]/limit for values in cases.values() for key, limit in LIMITS.items()),
                default=None)
    config_id = plan_digest(plan)
    case_refs = {name: values['target']['sha256'] for name, values in cases.items()}
    changes = None
    weak = 0
    preceding_worst = preceding_best = None
    metric_regression = None
    if previous is not None:
        if previous.get('schema') != SCORE_SCHEMA or previous.get('validation_plan_sha256') != config_id:
            raise ValueError('Previous validation must follow the same frozen plan')
        if attempted_count < previous['attempted_count']:
            raise ValueError('Acquisition attempt count went backward')
        preceding_worst = previous['worst_normalized_error']
        preceding_best = previous['best_normalized_error_so_far']
        if previous['cases'] and cases:
            if previous['development_target_sha256'] != case_refs:
                raise ValueError('Previous validation used different development truth')
            changes = {}
            for name, values in cases.items():
                old = previous['cases'][name]['errors']
                changes[name] = {key: (values['errors'][key]-old[key])/max(old[key], .1*LIMITS[key])
                                 for key in LIMITS}
            metric_regression = max(change for row in changes.values() for change in row.values())
            if attempted_count == previous['attempted_count']:
                weak = previous['consecutive_weak_batches']
            else:
                meaningful = (preceding_best > 0. and 1.-worst/preceding_best >= MIN_GAIN
                              and metric_regression <= MAX_REGRESSION)
                weak = 0 if meaningful else previous['consecutive_weak_batches']+1
    known_scores = [item for item in (worst, preceding_best) if item is not None]
    best = min(known_scores, default=None)
    absolute_accuracy_met = worst is not None and worst <= 1.
    if attempted_count >= plan['max_attempted_training_speeds']:
        decision, reason = 'stop', 'training_budget_exhausted'
    elif worst is None:
        decision, reason = 'continue', 'development_speeds_not_bracketed'
    elif not coverage_ready:
        decision, reason = 'continue', 'required_wing_coverage_pending'
    elif absolute_accuracy_met:
        decision, reason = 'stop', 'development_accuracy_met'
    elif weak >= PATIENCE:
        decision, reason = 'stop', 'development_plateau'
    elif preceding_worst is None:
        decision, reason = 'continue', 'first_development_checkpoint'
    else:
        decision, reason = 'continue', 'development_error_above_limit'
    gain = (1.-worst/preceding_best if worst is not None and preceding_best is not None and preceding_best > 0.
            else None)
    return dict(schema=SCORE_SCHEMA, validation_plan_sha256=config_id, decision=decision, reason=reason,
                cases=cases, development_target_sha256=case_refs, attempted_count=attempted_count,
                coverage_ready=coverage_ready, absolute_accuracy_met=absolute_accuracy_met,
                worst_normalized_error=worst, best_normalized_error_so_far=best,
                relative_gain_vs_previous_best=gain, consecutive_weak_batches=weak,
                per_metric_change_from_previous=changes, maximum_metric_change_from_previous=metric_regression)


def evaluate(data, manifest, train_speeds, plan, previous=None, *, attempted_count=0, coverage_ready=False):
    """Read audited train and fixed dev targets only, then return a stop/continue receipt."""
    started = perf_counter()
    if plan != make_plan(manifest):
        raise ValueError('Validation must use the original prospective wing plan')
    train = sorted(map(float, train_speeds))
    seeds = set(manifest['inherited_training_speeds_m_s'])
    pool = set(manifest['candidate_training_speeds_m_s'])
    forbidden = reserved_speeds(manifest) | set(DEVELOPMENT_SPEEDS)
    if (len(train) < 2 or len(train) != len(set(train)) or not seeds <= set(train) <= seeds | pool
            or set(train) & forbidden or not all(np.isfinite(train)) or attempted_count < 0
            or any(manifest['cases'][speed_case(speed)]['role'] != 'train' for speed in train)):
        raise ValueError('Every donor must be an accepted training speed outside the dev and final splits')
    cases, donor_sources = {}, []
    if train[0] < DEVELOPMENT_SPEEDS[0] and DEVELOPMENT_SPEEDS[-1] < train[-1]:
        data = Path(data)
        clock = None
        samples = WINDOW_S[0]+SAMPLE_STEP_S*np.arange(round((WINDOW_S[1]-WINDOW_S[0])/SAMPLE_STEP_S))
        forecasts = np.zeros((len(DEVELOPMENT_SPEEDS), 2*len(samples), 2*OUTER_NODES))
        model = _Kriging(np.asarray(train), partial(_matern, length=KERNEL_LENGTH_M_S), NUGGET)
        weights = model.weights(np.asarray(DEVELOPMENT_SPEEDS))
        for i, speed in enumerate(train):
            ref, rest, curve, receipt = open_reference(data/'cases'/speed_case(speed), speed, 'C64R1')
            if clock is None:
                drive, anchor, clock = curve, rest, ProgressClock(*curve.T)
                clocks = [physical_clock(clock, dev, samples) for dev in DEVELOPMENT_SPEEDS]
            if not np.array_equal(curve, drive):
                raise ValueError(f'Training drive normalization at {speed:g} m/s differs from the frozen clock')
            np.testing.assert_allclose(rest, anchor, rtol=0., atol=1e-12)
            # Both development queries use identical canonical current positions.
            # Only their preceding physical half-step points are query-speed-specific.
            canonical_current = clock.map(samples, PHASE_SPEED, speed)
            far_edge = clock.map(np.asarray(WINDOW_S), PHASE_SPEED, speed)[-1]
            if far_edge > receipt['last_capture_s']+TIME_ATOL_S:
                raise ValueError(f'Training reference at {speed:g} m/s lacks the entire mapped obstacle window')
            shared_positions = sample_positions(ref, canonical_current)-anchor
            for j, dev in enumerate(DEVELOPMENT_SPEEDS):
                old = clock.map(clocks[j][0][::2], dev, speed)
                forecasts[j, 1::2] += weights[i, j]*shared_positions
                forecasts[j, ::2] += weights[i, j]*(sample_positions(ref, old)-anchor)
            donor_sources.append(receipt)
        # No development target contributes to the predictor or its hyperparameters.
        for j, speed in enumerate(DEVELOPMENT_SPEEDS):
            name = speed_case(speed)
            ref, rest, curve, source = open_reference(data/'cases'/name, speed, 'C64R2')
            if not np.array_equal(curve, drive):
                raise ValueError(f'Development prescribed drive shape differs for {name}')
            np.testing.assert_allclose(rest, anchor, rtol=0., atol=1e-12)
            paired, bounds = clocks[j]
            if bounds[-1] > source['last_capture_s']+TIME_ATOL_S:
                raise ValueError(f'Development reference for {name} lacks the full mapped obstacle window')
            truth = sample_positions(ref, paired)-anchor
            cases[name] = dict(speed_m_s=speed, physical_obstacle_window_s=bounds.tolist(),
                               complete_mapped_window=True, frames=len(samples), target=source,
                               errors=motion_error(forecasts[j], truth))
    result = decide(cases, plan, previous, attempted_count, bool(coverage_ready))
    result.update(training_speeds_m_s=train, development_speeds_m_s=list(DEVELOPMENT_SPEEDS),
                  training_sources=donor_sources, final_holdout_data_opened=False,
                  evaluation_wall_s=perf_counter()-started)
    return result
