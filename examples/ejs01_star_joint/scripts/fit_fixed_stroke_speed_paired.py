"""Freeze paired explicit-reference and direct-intercept speed GP predictions."""

import argparse
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

from ejs_output import f_output_path
from export_peak_speed_compact import clocks_for
from fit_c144_campaign_gp import impulse_at, interpolate, read_json, write_json
from fit_fixed_stroke_speed_gp import (BLOCK, CONDITION_NUGGET, EVENTS, LENGTH_SCALE, case_packet, contact_anchors,
                                      fingerprint, read_donors, read_roster, supplemental_indices,
                                      transport_clocks, weights_for)
from gp_reference_feedback import GAINS, interpolate_steps
from run import DT
from run_peak_speed_pilot import configure


CASES = ('speed_4p625', 'speed_5p375')


def reference_clock(query, query_anchors, donor, time):
    """Align contact phases and use unit slope at and beyond the drive stop."""
    knot_slopes = PchipInterpolator(query_anchors, donor.anchors)(query_anchors, 1)
    knot_slopes[-1] = 1.
    warp = CubicHermiteSpline(query_anchors, donor.anchors, knot_slopes, extrapolate=False)
    driving = time < query['drive_stop_s']
    aligned = time + (donor.clock['drive_stop_s'] - query['drive_stop_s'])
    aligned[driving] = warp(time[driving])
    if np.any(np.diff(aligned) <= 0.) or np.any(warp(time[driving], 1) <= 0.):
        raise ValueError('Reference clock must be strictly increasing through the drive stop')
    return aligned


def aligned_reference(donor, times):
    # Continue from the physical hold endpoint with the local displacement
    # slope. The solver-only padding must not rescale physical velocity.
    end = donor.clock['hold_score_end_s']
    row = int(np.floor(end / DT))
    slope = (donor.q[row + 1] - donor.q[row]) / DT
    result = interpolate(donor.q, DT, np.minimum(times, end))
    result += np.maximum(0., times - end)[:, None] * slope
    return result


def donor_impulse_table(donor, query, anchors, edges):
    rubber_clock, shaft_clock = transport_clocks(query, anchors, donor, edges)
    shaft = np.diff(impulse_at(donor.edges, donor.cumulative[:, -1:], shaft_clock), axis=0)
    values = np.empty((len(edges) - 1, donor.q.shape[1]))
    for start in range(0, len(values), BLOCK):
        end = min(start + BLOCK, len(values))
        block = np.diff(impulse_at(donor.edges, donor.cumulative, rubber_clock[start:end + 1]), axis=0)
        block[:, -1:] = shaft[start:end]
        values[start:end] = block
    return values


def predict_lane(donors, query, anchors, weights, clocks, masses, *, direct):
    """Time either established prediction order without calculating the other."""
    times = clocks['reference_q_time_s']
    feedback_count = len(clocks['feedback_time_s'])
    edges = np.r_[clocks['nominal_start_s'], clocks['nominal_end_s'][-1]]
    nominal_knots = np.rint(edges[:-1] / DT).astype(np.int64)
    widths = clocks['nominal_effective_dt_s'][:, None]
    kp, kd = GAINS
    table = np.zeros((feedback_count, len(masses)))
    if not direct:
        q = np.zeros((len(times), len(masses)))
        impulse = np.zeros((len(edges) - 1, len(masses)))
    for donor, weight in zip(donors, weights):
        aligned = reference_clock(query, anchors, donor, times)
        donor_impulse = donor_impulse_table(donor, query, anchors, edges)
        if not direct:
            for start in range(0, len(impulse), BLOCK):
                span = slice(start, start + BLOCK)
                impulse[span] += weight * donor_impulse[span]
            for start in range(0, len(q), BLOCK):
                span = slice(start, start + BLOCK)
                q[span] += weight * aligned_reference(donor, aligned[span])
            continue
        donor_force = donor_impulse / widths
        for start in range(0, feedback_count, BLOCK):
            end = min(start + BLOCK, feedback_count)
            steps = np.arange(start, end)
            previous = max(start - 1, 0)
            values = aligned_reference(donor, aligned[previous:end])
            current = values[start - previous:]
            velocity = np.zeros_like(current)
            velocity[int(start == 0):] = np.diff(values, axis=0) / DT
            nominal = interpolate_steps(nominal_knots, donor_force, steps)
            table[start:end] += weight * (nominal + masses * (kp * current + kd * velocity))
    if not direct:
        force = impulse / widths
        for start in range(0, feedback_count, BLOCK):
            end = min(start + BLOCK, feedback_count)
            steps = np.arange(start, end)
            velocity = (q[steps] - q[np.maximum(0, steps - 1)]) / DT
            table[start:end] = (interpolate_steps(nominal_knots, force, steps)
                                + masses * (kp * q[start:end] + kd * velocity))
    if np.any(table[0]) or not np.isfinite(table).all():
        raise ValueError('The timed prediction must be finite and initially unloaded')
    return table


def predict(donors, query, anchors, weights, clocks, masses, nominal=None):
    times = clocks['reference_q_time_s']
    feedback_count = len(clocks['feedback_time_s'])
    edges = np.r_[clocks['nominal_start_s'], clocks['nominal_end_s'][-1]]
    nominal_knots = np.rint(edges[:-1] / DT).astype(np.int64)
    widths = clocks['nominal_effective_dt_s']
    kp, kd = GAINS
    q = np.zeros((len(times), len(masses)))
    direct = np.zeros((feedback_count, len(masses)))
    impulse = np.zeros((len(widths), len(masses)))
    for donor, weight in zip(donors, weights):
        aligned = reference_clock(query, anchors, donor, times)
        donor_impulse = donor_impulse_table(donor, query, anchors, edges)
        for start in range(0, len(widths), BLOCK):
            end = min(start + BLOCK, len(widths))
            span = slice(start, end)
            impulse[span] += weight * donor_impulse[span]
        donor_force = donor_impulse / widths[:, None]
        for start in range(0, len(times), BLOCK):
            end = min(start + BLOCK, len(times))
            previous = max(start - 1, 0)
            values = aligned_reference(donor, aligned[previous:end])
            current = values[start - previous:]
            q[start:end] += weight * current
            count = min(end, feedback_count) - start
            if count <= 0:
                continue
            velocity = np.zeros((count, len(masses)))
            first = int(start == 0)
            velocity[first:] = np.diff(values, axis=0)[:count - first] / DT
            nominal_steps = interpolate_steps(nominal_knots, donor_force, np.arange(start, start + count))
            direct[start:start + count] += weight * (nominal_steps + masses * (kp * current[:count] + kd * velocity))
    if nominal is not None and not np.array_equal(impulse, nominal):
        raise ValueError('Independent donor transport did not reproduce the frozen nominal impulse')
    velocity = np.zeros_like(direct)
    np.subtract(q[1:feedback_count], q[:feedback_count - 1], out=velocity[1:])
    velocity[1:] /= DT
    maxima = np.zeros(2)
    bounds = np.zeros(2)
    nominal_force = impulse / widths[:, None]
    for start in range(0, feedback_count, BLOCK):
        end = min(start + BLOCK, feedback_count)
        steps = np.arange(start, end)
        explicit = interpolate_steps(nominal_knots, nominal_force, steps) + masses * (kp * q[start:end] + kd * velocity[start:end])
        diff = np.abs(explicit - direct[start:end])
        maxima = np.maximum(maxima, [diff[:, :-1].max(), diff[:, -1].max()])
        bounds = np.maximum(bounds, [np.abs(explicit[:, :-1]).max(), np.abs(explicit[:, -1]).max()])
    # Backward differencing can amplify rounding, including cancellation
    # near initial/terminal values. Verify per-group absolute magnitudes.
    tolerance = np.maximum(256 * np.finfo(float).eps * bounds, [1.e-9, 2.e-7])
    if np.any(maxima > tolerance) or any(not np.isfinite(x).all() or np.any(x[0]) for x in (direct, q, velocity)):
        raise ValueError(f'The paired forecasts disagree: {maxima} exceeds {tolerance}')
    parity = dict(max_absolute_xy_n=float(maxima[0]), max_absolute_zz_nm=float(maxima[1]),
                  tolerance_xy_n=float(tolerance[0]), tolerance_zz_nm=float(tolerance[1]))
    return q, velocity, direct, impulse, parity


def fit(dataset, original, output):
    started = perf_counter()
    roster = read_roster(dataset)
    frozen = read_json(original / 'frozen.json')
    if frozen['status'] != 'frozen' or frozen['model'] != fingerprint(original / 'model.json'):
        raise ValueError('Expected the original frozen GP model')
    original_model = read_json(original / 'model.json')
    donors = read_donors(dataset, roster['train'])
    if [donor.receipt for donor in donors] != original_model['donor_receipts']:
        raise ValueError('Expected the same frozen training donors')
    speeds = np.array([donor.clock['peak_speed_rad_s'] for donor in donors])
    coarse = read_json(dataset / 'cases' / roster['train'][0]['case_id'] / 'compact_v1' / 'metadata.json')
    masses = np.asarray(coarse['effective_masses'])
    output.mkdir(parents=True, exist_ok=False)
    model = original_model | dict(schema='ejs01-fixed-stroke-speed-paired-gp-v1',
                                  original_model=frozen['model'], implementation=fingerprint(Path(__file__)),
                                  reference_clock='C1 contact warp into unit slope at stop; locally linear numerical tail',
                                  direct='form aligned donor intercepts then apply common GP weights',
                                  explicit='combine aligned q and impulse then form old-half-step feedback bias')
    write_json(output / 'model.json', model)
    source = {row['case_id']: row for row in frozen['predictions'] if row['method'] == 'gp'}
    predictions = []
    for case in CASES:
        row = source[case]
        folder = original / row['folder']
        original_receipt = folder / 'prediction.json'
        if row['receipt'] != fingerprint(original_receipt):
            raise ValueError(f'Original query receipt changed: {folder}')
        receipt = read_json(original_receipt)
        for name in ('clocks.npz', 'nominal_impulse.npy'):
            if receipt['artifacts'][name] != fingerprint(folder / name):
                raise ValueError(f'Original GP load or clocks changed: {folder / name}')
        weights = weights_for(speeds, receipt['peak_speed_rad_s'])[0]
        if not np.array_equal(weights, receipt['weights']):
            raise ValueError('Expected fixed original GP weights')
        query = configure(receipt['peak_speed_rad_s'])
        events = [receipt['event_times_s'][event] for event in model['event_names']]
        with np.load(folder / 'clocks.npz', allow_pickle=False) as array:
            clocks = dict(array)
        nominal = np.load(folder / 'nominal_impulse.npy', mmap_mode='r', allow_pickle=False)
        q, v, direct, _, parity = predict(donors, query, contact_anchors(query, events), weights, clocks, masses, nominal)
        target = output / row['folder']
        target.mkdir(parents=True, exist_ok=False)
        for name in ('clocks.npz', 'nominal_impulse.npy'):
            shutil.copyfile(folder / name, target / name)
            if receipt['artifacts'][name] != fingerprint(target / name):
                raise ValueError(f'Copied GP load or clocks changed: {target / name}')
        for name, array in (('reference_q.npy', q), ('reference_v_minus.npy', v), ('direct_intercept.npy', direct)):
            np.save(target / name, array, allow_pickle=False)
            receipt['artifacts'][name] = fingerprint(target / name)
        receipt.update(pairing=parity, original_prediction=row['receipt'])
        write_json(target / 'prediction.json', receipt)
        predictions.append(row | dict(receipt=fingerprint(target / 'prediction.json')))
        print(f'{case}: paired applied force at identical state, {parity}', flush=True)
        del q, v, direct
    write_json(output / 'frozen.json', dict(status='frozen', model=fingerprint(output / 'model.json'),
                                           predictions=predictions, fit_seconds=perf_counter() - started))


def fit_from_compact(dataset, output, *, supplements=(), target_cases=None):
    """Fit both routes from train only and freeze every development and holdout query."""
    started = perf_counter()
    roster = read_roster(dataset, supplements)
    queries = [*roster['dev'], *roster['holdout']]
    if target_cases is not None:
        requested = set(target_cases)
        queries = [row for row in queries if row['case_id'] in requested]
        if requested != {row['case_id'] for row in queries} or not queries:
            raise ValueError('Every prediction target must be a frozen development or holdout case')
    output.mkdir(exist_ok=False)
    donors = read_donors(dataset, roster['train'])
    speeds = np.array([donor.clock['peak_speed_rad_s'] for donor in donors])
    design = np.column_stack((np.ones(len(speeds)), 1. / speeds))
    targets = np.array([donor.anchors[[1, 4, 5]] for donor in donors])
    coefficients = np.linalg.lstsq(design, targets, rcond=None)[0]
    seed = case_packet(dataset, roster['train'][0]) / 'metadata.json'
    masses = np.asarray(read_json(seed)['effective_masses'])
    model = dict(schema='ejs01-fixed-stroke-speed-paired-gp-v1', kernel='Matern-3/2', trend='affine',
                 parameter='peak_command_speed_rad_s', length_scale_rad_s=LENGTH_SCALE,
                 nugget=CONDITION_NUGGET, event_names=EVENTS,
                 event_inverse_speed_coefficients=coefficients.tolist(),
                 donor_receipts=[donor.receipt for donor in donors], gain=GAINS.tolist(),
                 source_index=fingerprint(dataset / 'dataset.json'), implementation=fingerprint(Path(__file__)),
                 reference_clock='C1 contact warp into unit slope at stop; locally linear numerical tail',
                 direct='form aligned donor intercepts then apply common GP weights',
                 explicit='combine aligned q and impulse then form old-half-step feedback bias',
                 fit_and_load_seconds=perf_counter() - started)
    if supplements:
        model['supplemental_indices'] = supplemental_indices(supplements)
    write_json(output / 'model.json', model)
    predictions = []
    for row in queries:
        speed = row['peak_command_rad_s']
        query = configure(speed)
        events = np.array([1., 1. / speed]) @ coefficients
        weights = weights_for(speeds, speed)[0]
        clocks = clocks_for({'coarse_native_dt_s': DT, 'native_end_s': query['run_end_s']})
        q, v, direct, impulse, parity = predict(donors, query, contact_anchors(query, events), weights, clocks, masses)
        relative = Path('predictions') / row['case_id'] / 'gp'
        target = output / relative
        target.mkdir(parents=True)
        for name, values in (('reference_q', q), ('reference_v_minus', v), ('direct_intercept', direct),
                             ('nominal_impulse', impulse)):
            np.save(target / f'{name}.npy', values, allow_pickle=False)
        np.savez(target / 'clocks.npz', **clocks)
        files = ('reference_q.npy', 'reference_v_minus.npy', 'direct_intercept.npy', 'nominal_impulse.npy', 'clocks.npz')
        binding = dict(case_id=row['case_id'], split=row['split'], method='gp')
        receipt = target / 'prediction.json'
        write_json(receipt, binding | dict(peak_speed_rad_s=speed, weights=weights.tolist(), pairing=parity,
                                           event_times_s=dict(zip(EVENTS, events.tolist())),
                                           artifacts={name: fingerprint(target / name) for name in files}))
        predictions.append(binding | dict(folder=relative.as_posix(), receipt=fingerprint(receipt)))
        print(f'{speed:g} rad/s: {parity}', flush=True)
        del q, v, direct, impulse
    write_json(output / 'frozen.json', dict(status='frozen', model=fingerprint(output / 'model.json'),
                                           predictions=predictions, fit_seconds=perf_counter() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--supplement', type=Path, default=[], action='append',
                        help='Completed supplemental compact publication. Repeat to combine more than one.')
    parser.add_argument('--original', type=Path, help='Reproduce the legacy paired subset using a prior frozen fit')
    parser.add_argument('--output', type=f_output_path, required=True)
    args = parser.parse_args()
    dataset = args.dataset.resolve(strict=True)
    if args.original is None:
        fit_from_compact(dataset, args.output,
                         supplements=tuple(path.resolve(strict=True) for path in args.supplement))
    else:
        if args.supplement:
            parser.error('--original reproduces a frozen fit and cannot accept supplemental donor data')
        fit(dataset, args.original.resolve(strict=True), args.output)


if __name__ == '__main__':
    main()
