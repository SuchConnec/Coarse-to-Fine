"""Fit an EJS01 speed-conditional GP and freeze predictions from compact v1 donors."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import PchipInterpolator

from drive_scale_gp import CONDITION_NUGGET, EVENTS, condition_weights
from export_peak_speed_compact import clocks_for, load_compact
from fit_c144_campaign_gp import impulse_at, interpolate, read_json, write_json
from run import DT, digest
from run_peak_speed_pilot import configure


LENGTH_SCALE = .35  # rad/s, near the 0.25 rad/s training spacing
BLOCK = 2048
METHODS = ('gp', 'linear')


@dataclass
class Donor:
    clock: dict
    anchors: np.ndarray
    q: np.ndarray
    edges: np.ndarray
    cumulative: np.ndarray
    receipt: dict


def fingerprint(path):
    return {'bytes': path.stat().st_size, 'sha256': digest(path)}


def case_packet(root, row):
    root = row.get('publication_root', root)
    receipt = (root / row['receipt']).resolve(strict=True)
    if receipt != root / 'cases' / row['case_id'] / 'compact_v1' / 'receipt.json':
        raise ValueError(f'Unexpected compact receipt path: {receipt}')
    return receipt.parent


def contact_anchors(clock, events):
    engage, swap, reverse = events
    phase = clock['phase_time_s']
    result = np.array([0., engage, *phase[1:3], swap, reverse, *phase[3:-1]])
    if not np.isfinite(result).all() or np.any(np.diff(result) <= 0.):
        raise ValueError(f'Contact events do not follow the EJS01 reversal phases: {result}')
    return result


def read_donors(root, roster):
    donors = []
    layout = None
    for row in roster:
        path = case_packet(root, row)
        metadata, clocks, arrays = load_compact(path)
        speed = row['peak_command_rad_s']
        if (metadata['split'], metadata['case_id'], metadata['peak_speed_rad_s']) != ('train', row['case_id'], speed):
            raise ValueError(f'Expected frozen training donor: {path}')
        data_layout = (metadata['channels'], metadata['effective_masses'], metadata['pd_gains'],
                       metadata['model']['coarse_model_sha256'], metadata['model']['fine_model_sha256'],
                       metadata['parameters']['material_sha256'])
        if layout is not None and layout != data_layout:
            raise ValueError(f'Training material, channel layout, or mesh changed: {path}')
        layout = data_layout
        clock = configure(speed)
        nominal_clock = clocks_for({'coarse_native_dt_s': DT, 'native_end_s': clock['run_end_s']})
        if clocks.keys() != nominal_clock.keys() or any(not np.array_equal(clocks[key], nominal_clock[key]) for key in clocks):
            raise ValueError(f'Compact donor disagrees with the fixed-stroke clock: {path}')
        events = [metadata['event_times_s']['fine'][key] for key in EVENTS]
        impulses = arrays['nominal_impulse']
        edges = np.r_[clocks['nominal_start_s'], clocks['nominal_end_s'][-1]]
        cumulative = np.zeros((len(edges), impulses.shape[1]))
        np.cumsum(impulses, axis=0, out=cumulative[1:])
        receipt = dict(case_id=row['case_id'], peak_speed_rad_s=speed,
                       path=str(path / 'receipt.json'), **fingerprint(path / 'receipt.json'))
        donors.append(Donor(clock, contact_anchors(clock, events), arrays['reference_q'], edges, cumulative, receipt))
        print(f'Verified training donor {speed:.3f} rad/s', flush=True)
    return donors


def post_stop_clock(query, donor, time):
    # Hold elapsed physical time fixed. Map only the rounded native tail
    # between the exact scoring endpoint and the solver endpoint.
    start = query['drive_stop_s']
    exact = query['hold_score_end_s']
    native = query['run_end_s']
    stop = donor['drive_stop_s']
    donor_exact = donor['hold_score_end_s']
    donor_native = donor['run_end_s']
    mapped = np.interp(time, [start, exact, native], [stop, donor_exact, donor_native])
    return mapped + np.maximum(0., time - native)


def transport_clocks(query, query_anchors, donor, time):
    during = time <= query['drive_stop_s']
    tail = post_stop_clock(query, donor.clock, time)
    rubber = tail.copy()
    rubber[during] = PchipInterpolator(query_anchors, donor.anchors, extrapolate=False)(time[during])
    shaft = tail
    shaft[during] = time[during] * (query['peak_speed_rad_s'] / donor.clock['peak_speed_rad_s'])
    if not np.isfinite(rubber).all() or np.any(np.diff(rubber) <= 0.) or np.any(np.diff(shaft) <= 0.):
        raise ValueError(f'Nonmonotone transport at {donor.clock["peak_speed_rad_s"]} rad/s')
    return rubber, shaft


def weights_for(speeds, speed):
    # The reusable amplitude routine takes its argument in units of its legacy
    # length scale. Transform coordinates so it has 0.35 rad/s bandwidth here.
    from drive_scale_gp import LENGTH_SCALE as legacy_length

    factor = legacy_length / LENGTH_SCALE
    gp = condition_weights(1. + (speeds - speeds[0]) * factor, 1. + (speed - speeds[0]) * factor)
    right = np.searchsorted(speeds, speed, side='right')
    if not 0 < right < len(speeds):
        raise ValueError(f'Expected interpolation inside the training domain: {speed}')
    fraction = (speed - speeds[right - 1]) / (speeds[right] - speeds[right - 1])
    linear = np.zeros(len(speeds))
    linear[right - 1:right + 1] = (1. - fraction, fraction)
    return np.stack((gp, linear))


def forecast(donors, clock, anchors, clocks, weights):
    times = clocks['reference_q_time_s']
    edges = np.r_[clocks['nominal_start_s'], clocks['nominal_end_s'][-1]]
    width = donors[0].q.shape[1]
    q = np.zeros((len(METHODS), len(times), width))
    impulse = np.zeros((len(METHODS), len(edges) - 1, width))
    for i, donor in enumerate(donors):
        aligned_q, _ = transport_clocks(clock, anchors, donor, times)
        aligned_rubber, aligned_shaft = transport_clocks(clock, anchors, donor, edges)
        shaft_impulse = np.diff(impulse_at(donor.edges, donor.cumulative[:, -1:], aligned_shaft), axis=0)
        for lo in range(0, len(times), BLOCK):
            hi = min(lo + BLOCK, len(times))
            values = interpolate(donor.q, DT, aligned_q[lo:hi])
            q[:, lo:hi] += weights[:, i, None, None] * values
        for lo in range(0, len(edges) - 1, BLOCK):
            hi = min(lo + BLOCK, len(edges) - 1)
            values = np.diff(impulse_at(donor.edges, donor.cumulative, aligned_rubber[lo:hi + 1]), axis=0)
            values[:, -1:] = shaft_impulse[lo:hi]
            impulse[:, lo:hi] += weights[:, i, None, None] * values
    if np.any(q[:, 0]) or np.any(impulse[:, 0]) or not np.isfinite(q).all() or not np.isfinite(impulse).all():
        raise ValueError('Forecast violates its unloaded start or contains nonfinite values')
    return q, impulse


def export_prediction(folder, row, method, weights, events, q, impulse, clocks):
    folder.mkdir(parents=True, exist_ok=False)
    feedback_rows = len(clocks['feedback_time_s'])
    velocity = np.zeros((feedback_rows, q.shape[1]))
    np.subtract(q[1:feedback_rows], q[:feedback_rows - 1], out=velocity[1:])
    velocity[1:] /= DT
    np.save(folder / 'nominal_impulse.npy', impulse, allow_pickle=False)
    np.save(folder / 'reference_q.npy', q, allow_pickle=False)
    np.save(folder / 'reference_v_minus.npy', velocity, allow_pickle=False)
    np.savez(folder / 'clocks.npz', **clocks)
    names = ('nominal_impulse.npy', 'reference_q.npy', 'reference_v_minus.npy', 'clocks.npz')
    receipt = folder / 'prediction.json'
    write_json(receipt, dict(case_id=row['case_id'], split=row['split'], method=method,
                            peak_speed_rad_s=row['peak_command_rad_s'], weights=weights.tolist(),
                            event_times_s=dict(zip(EVENTS, map(float, events))),
                            artifacts={name: fingerprint(folder / name) for name in names}))
    return fingerprint(receipt)


def read_roster(root, supplements=()):
    index = read_json(root / 'dataset.json')
    manifest = read_json(root / 'manifest.json')
    if (index['schema'] != 'ejs01-fixed-stroke-speed-compact-campaign-v1' or index['phase'] != 'finished'
            or index['counts']['accepted'] != 10):
        raise ValueError('Expected the completed ten-case fixed-stroke training publication')
    roster = {row['case_id']: row for row in manifest['cases']}
    cases = {}
    for split, count in (('train', 7), ('dev', 1), ('holdout', 2)):
        cases[split] = sorted(index['cases'][split], key=lambda row: row['peak_command_rad_s'])
        if len(cases[split]) != count:
            raise ValueError(f'Expected {count} cases in {split}')
        for row in cases[split]:
            declared = roster.pop(row['case_id'])
            if (declared['split'], declared['peak_command_rad_s']) != (split, row['peak_command_rad_s']):
                raise ValueError('Published case disagrees with the frozen split')
            row['split'] = split
    if supplements:
        add_supplements(cases, manifest, supplements)
    return cases


def add_supplements(cases, base_manifest, supplements):
    known_ids = {row['case_id'] for rows in cases.values() for row in rows}
    known_speeds = {row['peak_command_rad_s'] for rows in cases.values() for row in rows}
    for root in supplements:
        index = read_json(root / 'dataset.json')
        manifest = read_json(root / 'manifest.json')
        plan = {row['case_id']: row for row in manifest['cases']}
        if (index['phase'] != 'finished' or index['manifest'] != 'manifest.json'
                or index['schema'] != base_manifest['schema'] or manifest['schema'] != index['schema']
                or index['training_data_spec'] != base_manifest['training_data_spec']
                or manifest['training_data_spec'] != index['training_data_spec']
                or manifest['fixed'] != base_manifest['fixed']
                or (manifest['parameter']['name'], manifest['parameter']['unit'])
                != (base_manifest['parameter']['name'], base_manifest['parameter']['unit'])
                or len(plan) != len(manifest['cases']) or not plan
                or index['counts'] != dict(accepted=len(plan), pending=0, running=0, failed=0, skipped=0)
                or index['cases'].keys() != cases.keys()):
            raise ValueError(f'Expected a completed compatible supplemental publication: {root}')
        lower, upper = manifest['parameter']['domain']
        for split, rows in index['cases'].items():
            for row in rows:
                name, speed = row['case_id'], row['peak_command_rad_s']
                declared = plan.pop(name, None)
                if (declared is None or (declared['split'], declared['peak_command_rad_s']) != (split, speed)
                        or not lower <= speed <= upper or name in known_ids or speed in known_speeds):
                    raise ValueError(f'Unplanned or duplicate supplemental case: {name} in {root}')
                known_ids.add(name)
                known_speeds.add(speed)
                entry = row | dict(split=split, publication_root=root)
                case_packet(root, entry)
                cases[split].append(entry)
        if plan:
            raise ValueError(f'Supplement is missing declared cases: {root}')
    for rows in cases.values():
        rows.sort(key=lambda row: row['peak_command_rad_s'])
    lower, upper = [cases['train'][i]['peak_command_rad_s'] for i in (0, -1)]
    if any(not lower < row['peak_command_rad_s'] < upper for row in (*cases['dev'], *cases['holdout'])):
        raise ValueError('Every evaluation speed must be bracketed by training speeds')


def supplemental_indices(supplements):
    return [dict(root=str(root), dataset=fingerprint(root / 'dataset.json'),
                 manifest=fingerprint(root / 'manifest.json')) for root in supplements]


def fit(root, output, *, supplements=()):
    started = perf_counter()
    roster = read_roster(root, supplements)
    output.mkdir(parents=True, exist_ok=False)
    donors = read_donors(root, roster['train'])
    speeds = np.array([donor.clock['peak_speed_rad_s'] for donor in donors])
    event_design = np.column_stack((np.ones(len(speeds)), 1. / speeds))
    targets = np.array([donor.anchors[[1, 4, 5]] for donor in donors])
    event_fit = np.linalg.lstsq(event_design, targets, rcond=None)[0]
    model = dict(schema='ejs01-fixed-stroke-conditional-gp-v1',
                 parameter='peak_command_speed_rad_s', kernel='Matern-3/2', trend='affine',
                 length_scale_rad_s=LENGTH_SCALE, nugget=CONDITION_NUGGET,
                 event_names=EVENTS, event_inverse_speed_coefficients=event_fit.tolist(),
                 donor_receipts=[donor.receipt for donor in donors],
                 shaft_impulse_clock='drive time then equal elapsed post-stop time',
                 rubber_impulse_clock='PCHIP contact phase then equal elapsed post-stop time',
                 baseline='adjacent linear weights with identical time alignment',
                 source_index=fingerprint(root / 'dataset.json'), implementation=fingerprint(Path(__file__)),
                 fit_and_load_seconds=perf_counter() - started)
    if supplements:
        model['supplemental_indices'] = supplemental_indices(supplements)
    write_json(output / 'model.json', model)
    predictions = []
    for row in (*roster['dev'], *roster['holdout']):
        query_started = perf_counter()
        speed = row['peak_command_rad_s']
        clock = configure(speed)
        clocks = clocks_for({'coarse_native_dt_s': DT, 'native_end_s': clock['run_end_s']})
        events = np.array([1., 1. / speed]) @ event_fit
        weights = weights_for(speeds, speed)
        q, impulse = forecast(donors, clock, contact_anchors(clock, events), clocks, weights)
        for method, weight, motion, force in zip(METHODS, weights, q, impulse):
            relative = Path('predictions') / row['case_id'] / method
            receipt = export_prediction(output / relative, row, method, weight, events, motion, force, clocks)
            predictions.append(dict(case_id=row['case_id'], split=row['split'], method=method,
                                    folder=relative.as_posix(), receipt=receipt))
        print(f'Predicted {speed:.3f} rad/s ({row["split"]}) in {perf_counter() - query_started:.1f} s', flush=True)
        del q, impulse
    write_json(output / 'frozen.json', dict(status='frozen', model=fingerprint(output / 'model.json'),
                                           predictions=predictions, fit_seconds=perf_counter() - started))


def score(root, output, *, supplements=()):
    from score_fixed_stroke_speed_gp import score_case

    roster = read_roster(root, supplements)
    model_lock = read_json(output / 'frozen.json')
    predictions = {(row['case_id'], row['method']): row for row in model_lock['predictions']}
    if model_lock['status'] != 'frozen' or model_lock['model'] != fingerprint(output / 'model.json'):
        raise ValueError('Missing intact prediction freeze receipt')
    model = read_json(output / 'model.json')
    if (model.get('supplemental_indices', []) != supplemental_indices(supplements)
            or (supplements and model['source_index'] != fingerprint(root / 'dataset.json'))):
        raise ValueError('Scoring publications differ from the frozen fit')
    results = {}
    for split in ('dev', 'holdout'):
        for target in roster[split]:
            key = target['case_id']
            results[key] = {}
            for method in METHODS:
                row = predictions[key, method]
                folder = output / row['folder']
                if row['split'] != split or row['receipt'] != fingerprint(folder / 'prediction.json'):
                    raise ValueError(f'Frozen prediction disagrees with the split or fingerprint: {folder}')
                result = score_case(case_packet(root, target), folder)
                write_json(folder / 'score.json', result)
                results[key][method] = result
            print(f'Scored {key} ({split})', flush=True)
    write_json(output / 'scores.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'score'))
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--supplement', type=Path, default=[], action='append',
                        help='Completed supplemental compact publication. Repeat to combine more than one.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    command = fit if args.stage == 'fit' else score
    command(args.dataset.resolve(strict=True), args.output.resolve(),
            supplements=tuple(path.resolve(strict=True) for path in args.supplement))


if __name__ == '__main__':
    main()
