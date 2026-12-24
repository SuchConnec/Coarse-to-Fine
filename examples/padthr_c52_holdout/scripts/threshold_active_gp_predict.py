"""Freeze training-only C52 GP forcing and plate-frame reference predictions.

Use ``--phase-mode multi_regime`` for donor sets with different contact sequences.
Each predicted angle is bracketed by training cases with matching contact knots.
The default preserves the phase convention used by the 18–20 degree study.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Union

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

from threshold_active_phase_alignment import (ContactKnots, PhaseCoverageError, alignment_indices,
                                              compatible_donors, contact_knots, interpolate_knots)


END_S = .074
NATIVE_STEP_S = .4e-6
NOMINAL_STEP_S = 2e-6
PHYSICAL_STEP_S = 20e-6
VALIDATION_FORCE_STEP_S = 100e-6
NOMINAL_EDGES = np.arange(round(END_S / NOMINAL_STEP_S) + 1) * NOMINAL_STEP_S
PHYSICAL_CLOCK = np.arange(round(END_S / PHYSICAL_STEP_S) + 1) * PHYSICAL_STEP_S
VALIDATION_EDGES = NOMINAL_EDGES[::round(VALIDATION_FORCE_STEP_S / NOMINAL_STEP_S)]
EVENT_NAMES = ('simulation_start', 'heel_contact', 'first_heel_release', 'forefoot_contact',
               'shared_support_start', 'shared_support_end', 'simulation_end')
WARPS = {
    'physical': [0, 6],
    'onsets': [0, 1, 2, 3, 4, 6],
    'with_release': [0, 1, 2, 3, 4, 5, 6],
}
LENGTHS_DEG = (.15, .30, .60, 1.20, 2.40)
GP_NUGGET = 1e-6
WINDOW_WEIGHTS = {'whole': .2, 'front_touch': .4, 'shared_support': .4}
PHASE_MODES = ('legacy_later_only', 'multi_regime')


def time_axes(end_s):
    if end_s == END_S:
        return NOMINAL_EDGES, PHYSICAL_CLOCK, VALIDATION_EDGES
    if end_s != .100:
        raise ValueError(f'Unsupported PADTHR training horizon {end_s:g} s')
    nominal = np.arange(round(end_s / NOMINAL_STEP_S) + 1) * NOMINAL_STEP_S
    physical = np.arange(round(end_s / PHYSICAL_STEP_S) + 1) * PHYSICAL_STEP_S
    validation = nominal[::round(VALIDATION_FORCE_STEP_S / NOMINAL_STEP_S)]
    return nominal, physical, validation


@dataclass
class TrainingCase:
    angle: float
    events: Union[np.ndarray, ContactKnots]
    windows: dict
    cumulative_impulse: np.ndarray
    reference_path: CubicHermiteSpline
    reference_rate: CubicHermiteSpline
    raw_q: np.ndarray
    raw_v: np.ndarray
    provenance: dict


def _sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    with path.open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')


def _event_times(report):
    native = report['fine_events']
    heel = native['sustained_heel_intervals_s'][0]
    front = native['sustained_forefoot_intervals_s'][0][0]
    shared = report['window_s']['shared_support']
    values = np.array([0., heel[0], heel[1], front, *shared, END_S])
    if not np.all(np.diff(values) > 0.):
        raise ValueError('Training contact landmarks must be strictly ordered inside the horizon')
    return values


def _load_training(manifest, phase_mode=PHASE_MODES[0]):
    if manifest['coarse_elements'] != 52:
        raise ValueError('Require one audited C52 campaign dataset')
    rows = sorted(manifest['train'], key=lambda row: row['angle_deg'])
    training_angles = [float(row['angle_deg']) for row in rows]
    held = set(manifest['holdout_angles_deg'])
    development = set(manifest['development_angles_deg'])
    if (len(rows) < 4 or not np.isfinite(training_angles).all() or len(set(training_angles)) != len(rows)
            or held & development or set(training_angles) & (held | development)
            or len({row['fine_sha256'] for row in rows}) != len(rows)):
        raise ValueError('Invalid or overlapping full-angle dataset roles')

    training = []
    layout = None
    for row in rows:
        angle = float(row['angle_deg'])
        coarse = Path(row['coarse_path']).resolve(strict=True)
        report_path = Path(row['report']).resolve(strict=True)
        if report_path != coarse / 'case_score.json' or row['role'] not in ('seed', 'active'):
            raise ValueError(f'Mismatched training-case report for {angle:g}°')
        report = json.loads(report_path.read_bytes())
        identity = tuple(report[key] for key in ('acceptance', 'tilt_deg', 'coarse_elements',
                                                 'source_fine_t01_sha256'))
        if identity != ('accepted', angle, 52, row['fine_sha256']):
            raise ValueError(f'Training case {angle:g}° is not an accepted C52/F16 pair')
        if not (np.isclose(report['native_dt_s'], NATIVE_STEP_S, atol=1e-14, rtol=0.)
                and np.isclose(report['nominal_update_s'], NOMINAL_STEP_S, atol=1e-14, rtol=0.)):
            raise ValueError(f'Unexpected native or force step at {angle:g}°')

        nominal = coarse / 'data' / 'nominal_2us.npz'
        physical = coarse / 'data' / 'physical_20us.npz'
        with np.load(nominal, allow_pickle=False) as data:
            starts, durations = data['interval_start_s'], data['durations_s']
            dof, force_ids = data['dof'], data['node_ids']
            force, impulse = data['force_N_or_Nm'], data['impulse_Ns_or_Nms']
        with np.load(physical, allow_pickle=False) as data:
            clock, nodes = data['time_s'], data['node_ids']
            q, v = data['reference_local_q'], data['reference_local_v']
            raw_q, raw_v = data['raw_local_q'], data['raw_local_v']

        expected_durations = np.full(len(NOMINAL_EDGES)-1, NOMINAL_STEP_S)
        expected_durations[0] -= .5 * NATIVE_STEP_S
        np.testing.assert_allclose(starts, NOMINAL_EDGES[:-1], atol=1e-14, rtol=0.)
        np.testing.assert_allclose(durations, expected_durations, atol=1e-14, rtol=0.)
        np.testing.assert_allclose(clock, PHYSICAL_CLOCK, atol=1e-14, rtol=0.)
        shape = (len(clock), 56, 2)
        if (any(block.shape != shape for block in (q, v, raw_q, raw_v))
                or len(nodes) != 56 or force.shape != (len(starts), 115) or impulse.shape != force.shape
                or any(not np.isfinite(block).all() for block in (q, v, raw_q, raw_v, force, impulse))):
            raise ValueError(f'Unexpected C52 field dimensions or values at {angle:g}°')
        np.testing.assert_array_equal(force_ids[:-3], np.repeat(nodes, 2))
        np.testing.assert_array_equal(dof, np.tile(['X', 'Y'], 57).tolist() + ['ZZ'])
        np.testing.assert_array_equal(force_ids[-3:], np.repeat(force_ids[-1], 3))
        np.testing.assert_allclose(force * durations[:, None], impulse, atol=1e-18, rtol=1e-12)

        current_layout = dict(node_ids=nodes, force_node_ids=force_ids, dof=dof, durations_s=durations)
        if layout is None:
            layout = current_layout
        for field, values in current_layout.items():
            np.testing.assert_array_equal(layout[field], values, err_msg=field)

        cumulative = np.empty((len(NOMINAL_EDGES), len(dof)))
        cumulative[0] = 0.
        np.cumsum(impulse, axis=0, out=cumulative[1:])
        path = CubicHermiteSpline(PHYSICAL_CLOCK, q, v, extrapolate=False)
        provenance = dict(angle_deg=angle, role=row['role'], fine_t01_sha256=row['fine_sha256'],
                          report=str(report_path), report_sha256=_sha(report_path),
                          physical=str(physical), physical_sha256=_sha(physical),
                          nominal=str(nominal), nominal_sha256=_sha(nominal))
        if phase_mode == 'multi_regime':
            events = contact_knots(report['fine_events'], end_s=END_S)
            windows = events.windows_s
        else:
            events, windows = _event_times(report), report['window_s']
        training.append(TrainingCase(angle, events, windows, cumulative,
                                     path, path.derivative(), raw_q, raw_v, provenance))
        print(f'Loaded accepted C52/F16 training angle {angle:g}°', flush=True)
    return training, layout


def _weights(training, target, length):
    angles = np.array([row.angle for row in training])
    center = angles.mean()
    trend = np.column_stack((np.ones(len(angles)), angles-center))
    query_trend = [1., target-center]
    if length is None:
        return trend @ np.linalg.solve(trend.T @ trend, query_trend)

    def matern(distance):
        r = np.sqrt(3.) * np.abs(distance) / length
        return (1. + r) * np.exp(-r)

    covariance = matern(angles[:, None]-angles[None, :]) + GP_NUGGET*np.eye(len(angles))
    solved = np.linalg.solve(covariance, np.column_stack((matern(angles-target), trend)))
    gp, design = solved[:, 0], solved[:, 1:]
    return gp + design @ np.linalg.solve(trend.T @ design, query_trend-trend.T @ gp)


def _events(training, angle, length):
    weights = _weights(training, angle, length)
    if isinstance(training[0].events, ContactKnots):
        return interpolate_knots([row.events for row in training], weights)
    event = weights @ np.stack([row.events for row in training])
    event[[0, -1]] = (0., END_S)
    if not np.all(np.diff(event) > 0.):
        raise ValueError(f'Predicted contact landmarks are not ordered at {angle:g}°')
    return event


def _warp(event, reference, name, x):
    if name == 'physical':
        return x, np.ones_like(x)
    if isinstance(event, ContactKnots):
        if reference.topology != event.topology:
            raise ValueError('Phase warping needs homologous contact knots')
        knots = alignment_indices(event, name)
        event, reference = event.times_s, reference.times_s
    else:
        knots = WARPS[name]
    spline = PchipInterpolator(event[knots], reference[knots], extrapolate=False)
    domain = np.clip(x, event[0], event[-1])
    mapped = np.clip(spline(domain), reference[0], reference[-1])
    if not np.all(np.diff(mapped) > 0.):
        raise ValueError(f'Nonmonotone {name} time map')
    return mapped, spline(domain, nu=1)


def _cumulative_at(cumulative, query):
    index = query / NOMINAL_STEP_S
    left = np.minimum(np.floor(index).astype(int), len(cumulative)-2)
    fraction = (index-left)[:, None]
    return cumulative[left] + fraction * (cumulative[left+1]-cumulative[left])


def _force_donors(training, event, warp, edges):
    return np.stack([_cumulative_at(row.cumulative_impulse, _warp(event, row.events, warp, edges)[0])
                     for row in training])


def _reference_donors(training, event, warp, clock=PHYSICAL_CLOCK):
    arrays = []
    for row in training:
        times, rate = _warp(event, row.events, warp, clock)
        arrays.append(np.stack((row.reference_path(times), row.reference_rate(times)*rate[:, None, None])))
    return np.stack(arrays)


def _rms(values):
    return float(np.sqrt(np.mean(values*values)))


def _node_rms(values):
    return float(np.sqrt(np.mean(np.sum(values*values, axis=-1))))


def _loss(values):
    weighted = sum(WINDOW_WEIGHTS[name] * value for name, value in values.items())
    return float(weighted / sum(WINDOW_WEIGHTS[name] for name in values))


def _force_errors(prediction, held, durations, angular_dof, edges=VALIDATION_EDGES):
    stride = round(VALIDATION_FORCE_STEP_S / NOMINAL_STEP_S)
    truth = np.diff(held.cumulative_impulse[::stride], axis=0) / durations[:, None]
    estimate = np.diff(prediction, axis=0) / durations[:, None]
    time = .5 * (edges[1:]+edges[:-1])
    result = {}
    relative = {}
    for name, (start, stop) in held.windows.items():
        use = (time >= start) & (time <= stop)
        if not np.any(use):
            continue
        true_linear, true_moment = truth[use][:, ~angular_dof], truth[use][:, angular_dof]
        diff = estimate[use]-truth[use]
        force, moment = _rms(diff[:, ~angular_dof]), _rms(diff[:, angular_dof])
        relative[name] = .5 * (force/max(_rms(true_linear), 1e-12) + moment/max(_rms(true_moment), 1e-12))
        result[name] = dict(linear_force_rms_N=force, moment_rms_Nm=moment, relative=relative[name])
    return _loss(relative), result


def _reference_errors(prediction, held, clock=PHYSICAL_CLOCK):
    true_q = held.reference_path(clock)
    true_v = held.reference_rate(clock)
    result = {}
    relative = {}
    for name, (start, stop) in held.windows.items():
        use = (clock >= start-1e-12) & (clock <= stop+1e-12)
        if not np.any(use):
            continue
        q, v = _node_rms(prediction[0, use]-true_q[use]), _node_rms(prediction[1, use]-true_v[use])
        relative[name] = .5 * (q/max(_node_rms(true_q[use]), 1e-12) + v/max(_node_rms(true_v[use]), 1e-12))
        result[name] = dict(local_q_rms_m=q, local_v_rms_m_s=v, relative=relative[name],
                            raw_local_q_rms_m=_node_rms(held.raw_q[use]-true_q[use]),
                            raw_local_v_rms_m_s=_node_rms(held.raw_v[use]-true_v[use]))
    return _loss(relative), result


def _validate(training, layout, phase_mode=PHASE_MODES[0], *, end_s=END_S):
    # Interior whole-angle folds replicate how the two protected interior angles
    # will be predicted. Only the donor rows calibrate each fold's phase map.
    folds = [(held, training[:index]+training[index+1:]) for index, held in enumerate(training)
             if 0 < index < len(training)-1]
    phase_folds = []
    if phase_mode == 'multi_regime':
        compatible_folds = []
        for held, candidates in folds:
            info = dict(angle_deg=held.angle, measured_overlap_class=held.events.overlap_class)
            try:
                donors = compatible_donors(candidates, held.angle)
            except PhaseCoverageError as error:
                phase_folds.append(dict(**info, state='unresolved_transition', detail=str(error)))
                continue
            compatible_folds.append((held, donors))
            phase_folds.append(dict(**info, state='predicted', donor_angles_deg=[row.angle for row in donors],
                                    inferred_overlap_class=donors[0].events.overlap_class,
                                    topology_match=held.events.topology == donors[0].events.topology))
        if not compatible_folds:
            raise PhaseCoverageError('No interior training fold has a same-topology donor bracket')
        folds = compatible_folds

    event_trials = []
    for length in (None, *LENGTHS_DEG):
        per_angle = []
        inadmissible_phases = []
        for held, donors in folds:
            try:
                event = _events(donors, held.angle, length)
            except PhaseCoverageError as error:
                inadmissible_phases.append(dict(angle_deg=held.angle, detail=str(error)))
                continue
            if isinstance(event, ContactKnots):
                if event.topology != held.events.topology or len(event.times_s) <= 2:
                    continue
                delta = event.times_s[1:-1]-held.events.times_s[1:-1]
            else:
                delta = event[1:-1]-held.events[1:-1]
            per_angle.append(dict(angle_deg=held.angle, rms_s=_rms(delta), event_error_s=delta.tolist()))
        trial = dict(length_deg=length, loss_s=None, folds=per_angle)
        if per_angle and not inadmissible_phases:
            trial['loss_s'] = float(np.mean([row['rms_s'] for row in per_angle]))
        if phase_mode == 'multi_regime':
            trial['inadmissible_phases'] = inadmissible_phases
        event_trials.append(trial)
    admissible = [trial for trial in event_trials if not trial.get('inadmissible_phases')]
    if not admissible:
        raise PhaseCoverageError('No timing model preserves sustained-contact topology on all eligible folds')
    event_model = min(admissible, key=lambda trial: float('inf') if trial['loss_s'] is None else trial['loss_s'])

    configurations = [(warp, length) for warp in WARPS for length in LENGTHS_DEG]
    force_trials = {pair: [] for pair in configurations}
    reference_trials = {pair: [] for pair in configurations}
    nominal_edges, clock, validation_edges = time_axes(end_s)
    duration_bins = np.add.reduceat(layout['durations_s'], np.arange(0, len(nominal_edges)-1,
                                                                    round(VALIDATION_FORCE_STEP_S/NOMINAL_STEP_S)))
    angular_dof = layout['dof'] == 'ZZ'
    for held, donors in folds:
        event = _events(donors, held.angle, event_model['length_deg'])
        weights = np.stack([_weights(donors, held.angle, length) for length in LENGTHS_DEG])
        for warp in WARPS:
            force = _force_donors(donors, event, warp, validation_edges)
            reference = _reference_donors(donors, event, warp, clock)
            for length, weight in zip(LENGTHS_DEG, weights):
                loss, windows = _force_errors(np.tensordot(weight, force, axes=1), held, duration_bins,
                                              angular_dof, validation_edges)
                force_trials[(warp, length)].append(dict(angle_deg=held.angle, loss=loss, windows=windows))
                loss, windows = _reference_errors(np.tensordot(weight, reference, axes=1), held, clock)
                reference_trials[(warp, length)].append(dict(angle_deg=held.angle, loss=loss, windows=windows))
        print(f'Validated interior training holdout {held.angle:g}°', flush=True)

    def rank(trials):
        rows = [dict(warp=warp, length_deg=length, loss=float(np.mean([row['loss'] for row in scores])), folds=scores)
                for (warp, length), scores in trials.items()]
        return sorted(rows, key=lambda row: row['loss'])

    force_rank, reference_rank = rank(force_trials), rank(reference_trials)
    report = dict(window_weights=WINDOW_WEIGHTS, force_validation_bin_s=VALIDATION_FORCE_STEP_S,
                  training_endpoints_excluded_deg=[training[0].angle, training[-1].angle],
                  event_trials=event_trials, force_trials=force_rank, reference_trials=reference_rank)
    if phase_mode == 'multi_regime':
        report['phase_classification_folds'] = phase_folds
    return event_model['length_deg'], force_rank[0], reference_rank[0], report


def _predict(training, angle, layout, event_length, force_model, reference_model, *, end_s=END_S):
    nominal_edges, clock, _ = time_axes(end_s)
    events = _events(training, angle, event_length)
    force_weights = _weights(training, angle, force_model['length_deg'])
    cumulative = np.zeros_like(training[0].cumulative_impulse)
    for row, weight in zip(training, force_weights):
        warped, _ = _warp(events, row.events, force_model['warp'], nominal_edges)
        cumulative += weight * _cumulative_at(row.cumulative_impulse, warped)
    impulse = np.diff(cumulative, axis=0)
    expected_total = force_weights @ np.stack([row.cumulative_impulse[-1] for row in training])
    np.testing.assert_allclose(impulse.sum(axis=0), expected_total, rtol=1e-9, atol=1e-12)

    ref_weights = _weights(training, angle, reference_model['length_deg'])
    donors = _reference_donors(training, events, reference_model['warp'], clock)
    q, v = np.tensordot(ref_weights, donors, axes=1)
    for field in (q, v, impulse):
        if not np.isfinite(field).all():
            raise ValueError(f'Nonfinite prediction at {angle:g}°')
    if isinstance(events, ContactKnots):
        metadata = dict(event_times_s=events.times_s, event_names=np.array(['+'.join(group) for group in events.labels]),
                        overlap_class=events.overlap_class)
    else:
        metadata = dict(event_times_s=events, event_names=np.asarray(EVENT_NAMES))
    return dict(angle_deg=angle, **layout, interval_start_s=nominal_edges[:-1],
                force_N_or_Nm=impulse/layout['durations_s'][:, None], impulse_Ns_or_Nms=impulse,
                time_s=clock, local_q=q, local_v=v, **metadata,
                training_angles_deg=np.array([row.angle for row in training]),
                force_kriging_weights=force_weights, reference_kriging_weights=ref_weights)


def train_predict(dataset_path, out_dir, angles, *, phase_mode=PHASE_MODES[0]):
    dataset_path = Path(dataset_path).resolve(strict=True)
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(out)
    payload = dataset_path.read_bytes()
    manifest = json.loads(payload)
    queries = [float(angle) for angle in angles]
    allowed = set(manifest['holdout_angles_deg']) | set(manifest['development_angles_deg'])
    if not queries or len(set(queries)) != len(queries) or not set(queries) <= allowed:
        raise ValueError('Predictions are only for distinct manifest-reserved angles')
    if phase_mode not in PHASE_MODES:
        raise ValueError(f'Unknown phase mode {phase_mode}')
    end_s = END_S
    if manifest.get('schema') == 'padthr-c52-compact-labels-v1':
        from threshold_c52_compact_labels import load_training

        training, layout = load_training(manifest, phase_mode, root=dataset_path.parent)
        end_s = manifest['clocks']['end_s']
    else:
        training, layout = _load_training(manifest, phase_mode)
    if not all(training[0].angle < angle < training[-1].angle for angle in queries):
        raise ValueError('This model validates and predicts interior angles only')
    multi_regime = phase_mode == 'multi_regime'
    donor_groups = {angle: compatible_donors(training, angle) if multi_regime else training for angle in queries}
    event_length, force_model, reference_model, validation = _validate(training, layout, phase_mode, end_s=end_s)
    out.mkdir(parents=True, exist_ok=False)
    (out/'dataset_frozen.json').write_bytes(payload)
    _write_json(out/'whole_angle_loo.json', validation)
    predictions = []
    for angle in queries:
        folder = out/('a'+format(angle, '.2f').replace('.', 'p'))
        folder.mkdir(exist_ok=False)
        file = folder/'prediction.npz'
        prediction = _predict(donor_groups[angle], angle, layout, event_length, force_model, reference_model,
                              end_s=end_s)
        np.savez_compressed(file, **prediction)
        record = dict(angle_deg=angle, file=file.relative_to(out).as_posix(), sha256=_sha(file))
        if multi_regime:
            record.update(overlap_class=prediction['overlap_class'], donor_angles_deg=prediction['training_angles_deg'].tolist(),
                          knot_labels=prediction['event_names'].tolist(), knot_times_s=prediction['event_times_s'].tolist())
        predictions.append(record)

    def selection(model):
        return {key: model[key] for key in ('warp', 'length_deg', 'loss')}

    receipt = dict(schema='padthr-c52-gp-prediction-v1', coarse_elements=52, fine_elements=26624,
                   uses_heldout_fine_reference=False, coordinate_frame='plate',
                   reference_fields='F16 shared material point deformation relative to initial plate coordinates',
                   reference_velocity='Derivative of the phase-transported Hermite displacement with chain rule',
                   nominal_method='Conservative mapping of cumulative impulse, differenced into physical 2 us bins',
                   kernel='Matern 3/2 universal kriging with affine angle trend', kernel_nugget=GP_NUGGET,
                   native_step_s=NATIVE_STEP_S, nominal_update_s=NOMINAL_STEP_S,
                   reference_anchor_step_s=PHYSICAL_STEP_S, event_length_deg=event_length,
                   nominal_model=selection(force_model), reference_model=selection(reference_model),
                   train=[row.provenance for row in training], predictions=predictions,
                   development_angles_deg=manifest['development_angles_deg'], holdout_angles_deg=manifest['holdout_angles_deg'],
                   dataset=str(dataset_path), dataset_sha256=hashlib.sha256(payload).hexdigest(),
                   loo_sha256=_sha(out/'whole_angle_loo.json'), source_sha256=_sha(Path(__file__)))
    if multi_regime:
        source = Path(__file__)
        receipt.update(schema='padthr-c52-gp-prediction-v2', phase_mode=phase_mode, end_s=end_s,
                       phase_method='Log-duration kriging within a bracket of homologous contact knots',
                       phase_sources_sha256={name: _sha(source.with_name(name)) for name in (
                           'threshold_active_phase_alignment.py', 'threshold_contact_phases.py')})
    _write_json(out/'model_receipt.json', receipt)
    print(f'Frozen predictions in {out}', flush=True)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--angles', nargs='+', type=float, required=True)
    parser.add_argument('--phase-mode', choices=PHASE_MODES, default=PHASE_MODES[0])
    args = parser.parse_args()
    train_predict(args.dataset, args.out, args.angles, phase_mode=args.phase_mode)
