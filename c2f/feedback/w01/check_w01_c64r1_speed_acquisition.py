"""Backtest speed acquisition on the audited W01 C64R1 reference archives."""

from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path

import numpy as np

from conditional_phase_gp import _Kriging, _matern, _nonnegative
from compact_w01_donor import compact_reference, is_compact_case
from fit_w01_grid_conditional_force_gp import REF_STEP, STEP, read_target, speed_case
from fit_w01_speed_surrogates import ProgressClock, read_drive_curve, sample_positions
from score_w01_radial_grid import observer_slots, outer_ids, read_metadata


ARCHIVE = Path('F:/Coarse-to-Fine/W01-C2F')
PILOT = ARCHIVE / 'direct_intercept_speed_stage1_20261125_r01'
DEVELOPMENT = ARCHIVE / 'multicase_speed_kernel_holdouts_01'
COHORT = ARCHIVE / 'direct_intercept_speed_cohort_20261125_r02/manifest.json'
SEEDS = (1.90, 1.95, 2.00)
COHORT_SEEDS = (1.85, *SEEDS, 2.05)
OLD_SPEEDS = (1.925, 1.975)
LENGTH = .05
NUGGET = 1e-10
SCORE_STEP = 2e-6
OBSTACLE = (.076, .088)


def speed_gp(speeds):
    return _Kriging(np.asarray(speeds), partial(_matern, length=LENGTH), NUGGET)


def acquisition(speeds, queries, candidates):
    points, indices = np.unique(np.r_[queries, candidates], return_inverse=True)
    is_query, is_candidate = indices[:len(queries)], indices[len(queries):]
    covariance = speed_gp(speeds).posterior(points)
    variance = _nonnegative(covariance[is_candidate, is_candidate])
    weights = np.ones(len(queries))
    weights[[0, -1]] = .5
    cross = covariance[np.ix_(is_query, is_candidate)]
    reduction = (weights @ np.square(cross)) / (weights.sum() * (variance + NUGGET))
    gap = np.min(np.abs(candidates[:, None] - np.asarray(speeds)), axis=1)
    return variance, reduction, gap


def best_group(candidates, score):
    return candidates[np.isclose(score, score.max(), rtol=0., atol=1e-12)].tolist()


def prospective_plan(manifest_path, new_count=4):
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    training = set(manifest['training_speeds_m_s'])
    test = set(manifest['test_speeds_m_s'])
    development = set(manifest['development_speeds_m_s'])
    if (manifest['grid'] != 'C64R1' or not set(COHORT_SEEDS) <= training or training & (test | development)
            or len(training) < len(COHORT_SEEDS) + new_count):
        raise ValueError(f'Unexpected prospective speed pool: {manifest_path}')
    continuous_grid = np.linspace(COHORT_SEEDS[0], COHORT_SEEDS[-1], 401)
    policies = {
        'staged_integrated_variance': [manifest['cases'][row['case']]['speed_m_s']
                                       for row in manifest['training_acquisition_order'][:new_count]],
    }
    for name, column in [('affine_mean_integrated_variance', 1), ('max_fill_distance', 2)]:
        additions = []
        for _ in range(new_count):
            train = tuple(sorted((*COHORT_SEEDS, *additions)))
            candidates = np.array(sorted(training - set(train)))
            score = acquisition(train, continuous_grid, candidates)[column]
            additions.append(best_group(candidates, score)[0])
        policies[name] = additions
    if any(len(set(speeds)) != new_count or not set(speeds) <= training - set(COHORT_SEEDS)
           for speeds in policies.values()):
        raise ValueError('An acquisition schedule must contain distinct new training speeds')
    return dict(manifest=str(manifest_path), planned_seed_speeds_m_s=COHORT_SEEDS, new_cases_per_arm=new_count,
                additions_m_s=policies, test_speeds_m_s=sorted(test), development_speeds_m_s=sorted(development),
                tie_break='slower speed for new calculations; staged queue order reproduced from manifest',
                test_data_read_for_planning=False)


def reference(speed, *, development=False):
    if development:
        case = DEVELOPMENT / speed_case(speed)
        coarse, folder = case / 'coarse_raw', case / 'target_native_025'
    else:
        case = PILOT / 'cases' / speed_case(speed)
        if is_compact_case(case):
            view, rest, _, receipt = compact_reference(case, speed, order='geometry')
            return view, rest.reshape((-1, 2)), {
                'target': receipt['compact_position_path'], 'audit_sha256': receipt['sha256'], 'grid': 'C64R1',
            }
        coarse, folder = case / 'coarse_r1', case / 'target_r1_025'
    path = folder / 'w01_target.bin'
    audit = json.loads((folder / 'target_audit.json').read_text(encoding='utf-8'))
    geometry = read_metadata(coarse)
    expected_grid = 'C64R2' if development else 'C64R1'
    if geometry['level'] != expected_grid or not audit['passed'] or path.stat().st_size != audit['bytes']:
        raise ValueError(f'Unexpected topology or incomplete target archive: {path}')
    nodes, states = read_target(path, geometry['nodes'], len(geometry['wheel_nodes']) + 1, audit['capture_cells'])
    moving = nodes[nodes['role'] != 0]
    slots = observer_slots(moving['id'], outer_ids(geometry))
    if np.any(moving['role'][slots] != 1) or not np.isclose(float(states[-1]['tt']), REF_STEP * (len(states)-1)):
        raise ValueError(f'Expected common outer free nodes on the native clock: {path}')
    return (states['state'], np.repeat(slots, 2), np.tile([0, 1], len(slots)), moving), moving['q0'][slots], {
        'target': str(path), 'audit_sha256': audit['sha256'], 'grid': expected_grid,
    }


def motion_metrics(delta, times):
    q = delta[1::2].reshape(len(times), -1, 2)
    v = ((delta[1::2] - delta[::2]) / STEP).reshape(q.shape)
    metrics = {}
    for name, take in [('full_0_90_ms', np.ones(len(times), dtype=bool)),
                       ('obstacle_76_88_ms', (times >= OBSTACLE[0]) & (times < OBSTACLE[1]))]:
        metrics[name] = {
            'position_rms_um': float(1e6 * np.sqrt(np.mean(np.sum(q[take]**2, axis=2)))),
            'velocity_rms_m_s': float(np.sqrt(np.mean(np.sum(v[take]**2, axis=2)))),
        }
    return metrics


def backtest(cohort_path):
    deployment = np.linspace(SEEDS[0], SEEDS[-1], 201)
    available = np.asarray(OLD_SPEEDS)
    raw_candidates = deployment[~np.isclose(deployment[:, None], SEEDS).any(axis=1)]
    variance, reduction, gap = acquisition(SEEDS, deployment, raw_candidates)
    available_variance, available_reduction, _ = acquisition(SEEDS, deployment, available)

    # Freeze rankings before opening any development targets.
    selected = best_group(available, available_reduction)
    if len(selected) != len(available):
        raise ValueError('The symmetric archive candidates must tie under the frozen acquisition rule')
    result = {
        'schema': 'w01-c64r1-speed-acquisition-backtest-v1', 'grid': 'C64R1',
        'initial_training_speeds_m_s': SEEDS, 'development_archive_speeds_m_s': OLD_SPEEDS,
        'kernel': 'Universal Matérn 3/2 with affine mean', 'length_m_s': LENGTH, 'nugget': NUGGET,
        'deployment_grid_m_s': deployment.tolist(), 'deployment_weight': 'uniform trapezoidal quadrature',
        'maximum_variance_speeds_m_s': best_group(raw_candidates, variance),
        'integrated_reduction_speeds_m_s': best_group(raw_candidates, reduction),
        'maximum_fill_distance_speeds_m_s': best_group(raw_candidates, gap),
        'archived_candidate_scores': [
            dict(speed_m_s=float(speed), posterior_variance=float(var), integrated_variance_reduction=float(reduce))
            for speed, var, reduce in zip(available, available_variance, available_reduction)
        ],
        'archived_tie_break_example_speed_m_s': selected[0],
        'scoring': 'Reference-only, 64 outer free wheel nodes, inertial XY RMS at 2 us sample spacing. '
                   'Each query-clock velocity uses its paired current and preceding 0.5 us positions.',
        'prospective_plan': prospective_plan(cohort_path), 'trials': {},
    }
    seed_data = {speed: reference(speed) for speed in SEEDS}
    clock = ProgressClock(*read_drive_curve(PILOT / 'cases' / speed_case(SEEDS[0]) / 'coarse_r1/CONTACT_0000.rad'))
    old_data = {speed: reference(speed, development=True) for speed in OLD_SPEEDS}
    sources = seed_data | old_data
    anchor = seed_data[SEEDS[0]][1]
    for _, rest, _ in sources.values():
        np.testing.assert_allclose(rest, anchor, rtol=0., atol=1e-12)
    result['source_targets'] = {speed_case(speed): source[2] for speed, source in sources.items()}
    times = np.arange(round(.090 / SCORE_STEP)) * SCORE_STEP
    query_times = np.column_stack([np.maximum(0., times-STEP), times]).ravel()
    for query, addition in zip(OLD_SPEEDS, reversed(OLD_SPEEDS)):
        truth = sample_positions(old_data[query][0], query_times)
        expanded = tuple(sorted((*SEEDS, addition)))
        residuals = {speed: sample_positions(sources[speed][0], clock.map(query_times, query, speed)) - truth
                     for speed in expanded}
        baseline_weight = (query - SEEDS[0]) / (SEEDS[-1] - SEEDS[0])
        baseline = (1. - baseline_weight) * residuals[SEEDS[0]] + baseline_weight * residuals[SEEDS[-1]]
        scores = {'two_point': motion_metrics(baseline, times)}
        for name, training in [('three_speed_gp', SEEDS), ('four_speed_gp', expanded)]:
            coefficients = speed_gp(training).weights(np.asarray([query]))[:, 0]
            difference = sum(coefficient * residuals[speed] for coefficient, speed in zip(coefficients, training))
            scores[name] = motion_metrics(difference, times)
        result['trials'][speed_case(query)] = dict(scored_speed_m_s=query,
                                                  added_development_speed_m_s=addition, metrics=scores)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cohort-manifest', type=Path, default=COHORT)
    args = parser.parse_args()
    report = backtest(args.cohort_manifest)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
