"""Predict the PADTHR C52 local PD intercept on the native callback clock."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicHermiteSpline

import threshold_active_gp_predict as explicit
from threshold_active_phase_alignment import ContactKnots, compatible_donors


FIRST_CYCLE = 2
PD_GAINS = (1.e8, 2.e4)
LABEL_ATOL_M_S2 = 5.e-8
LABEL_RTOL = 1.e-11


def _load_explicit(model_dir, angle, training):
    receipt_path = model_dir/'model_receipt.json'
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    if (receipt['schema'] not in ('padthr-c52-gp-prediction-v1', 'padthr-c52-gp-prediction-v2')
            or receipt['coarse_elements'] != 52 or receipt['uses_heldout_fine_reference'] is not False
            or receipt['coordinate_frame'] != 'plate'
            or receipt['native_step_s'] != explicit.NATIVE_STEP_S
            or receipt['reference_anchor_step_s'] != explicit.PHYSICAL_STEP_S):
        raise ValueError('Expected the frozen, training-only C52 explicit reference model')

    declared = [(row['angle_deg'], row['fine_t01_sha256']) for row in receipt['train']]
    actual = [(row.angle, row.provenance['fine_t01_sha256']) for row in training]
    if declared != actual or angle in {row.angle for row in training}:
        raise ValueError('Compact training donors differ from the frozen explicit training roster')
    mode = receipt.get('phase_mode', explicit.PHASE_MODES[0])
    if mode not in explicit.PHASE_MODES or any(isinstance(row.events, ContactKnots) != (mode == 'multi_regime')
                                              for row in training):
        raise ValueError('Compact donor phase convention differs from the frozen explicit model')
    donors = compatible_donors(training, angle) if mode == 'multi_regime' else training

    records = [row for row in receipt['predictions'] if row['angle_deg'] == angle]
    if len(records) != 1:
        raise ValueError(f'No unique frozen explicit prediction for {angle:g}°')
    entry = records[0]
    prediction_path = (model_dir/entry['file']).resolve(strict=True)
    expected_path = model_dir/('a'+format(angle, '.2f').replace('.', 'p'))/'prediction.npz'
    if prediction_path != expected_path or explicit._sha(prediction_path) != entry['sha256']:
        raise ValueError('Frozen explicit prediction path or hash mismatch')

    reference_model = receipt['reference_model']
    _, physical_clock, _ = explicit.time_axes(receipt.get('end_s', explicit.END_S))
    events = explicit._events(donors, angle, receipt['event_length_deg'])
    weights = explicit._weights(donors, angle, reference_model['length_deg'])
    with np.load(prediction_path, allow_pickle=False) as prediction:
        if float(prediction['angle_deg']) != angle:
            raise ValueError('Frozen explicit prediction angle differs from requested angle')
        clock = prediction['time_s']
        q, v = prediction['local_q'], prediction['local_v']
        np.testing.assert_array_equal(prediction['training_angles_deg'], [row.angle for row in donors])
        np.testing.assert_array_equal(clock, physical_clock)
        np.testing.assert_allclose(prediction['reference_kriging_weights'], weights, rtol=2e-12, atol=2e-14)
        event_times = events.times_s if isinstance(events, ContactKnots) else events
        event_names = ['+'.join(group) for group in events.labels] if isinstance(events, ContactKnots) else explicit.EVENT_NAMES
        np.testing.assert_allclose(prediction['event_times_s'], event_times, rtol=0., atol=1e-14)
        np.testing.assert_array_equal(prediction['event_names'], event_names)

    provenance = dict(model_receipt_sha256=hashlib.sha256(receipt_bytes).hexdigest(),
                      explicit_prediction_sha256=entry['sha256'], donor_angles_deg=[row.angle for row in donors],
                      reference_kriging_weights=weights.tolist(), phase_mode=mode,
                      reference_warp=reference_model['warp'], reference_kernel_length_deg=reference_model['length_deg'])
    return donors, events, weights, clock, q, v, provenance


def _target_paths(donors, events, clock, warp):
    paths = []
    for donor in donors:
        query, rate = explicit._warp(events, donor.events, warp, clock)
        q = donor.reference_path(query)
        v = donor.reference_rate(query)*rate[:, None, None]
        paths.append(CubicHermiteSpline(clock, q, v, extrapolate=False))
    return paths


def _stream_tape(file, paths, weights, reference, initial_local_m, gains, block_rows):
    dt = explicit.NATIVE_STEP_S
    end = round(float(reference.x[-1])/dt)
    kp, kd = gains
    nodes = len(initial_local_m)
    samples = 0
    max_delta = 0.
    max_reference = 0.
    square_delta = 0.
    digest = hashlib.sha256()

    for first in range(FIRST_CYCLE, end+1, block_rows):
        times = np.arange(first, min(first+block_rows, end+1))*dt
        old_half_step = times-.5*dt
        anchor = np.zeros((len(times), nodes, 6), dtype='<f8')
        anchor[..., :2] = initial_local_m
        bias = anchor[..., 4:6]
        for path, weight in zip(paths, weights):
            # The label is folded per donor in target time before taking its GP mean.
            donor_label = kp*path(times) + kd*path(old_half_step, nu=1)
            bias += weight*donor_label

        # Independent route using the pre-existing archived explicit GP q/v mean.
        reference_label = kp*reference(times) + kd*reference(old_half_step, nu=1)
        if not np.isfinite(bias).all() or not np.isfinite(reference_label).all():
            raise ValueError(f'Nonfinite local PD acceleration from cycle {first}')
        np.testing.assert_allclose(bias, reference_label, atol=LABEL_ATOL_M_S2, rtol=LABEL_RTOL,
                                   equal_nan=False, err_msg=f'C52 intercept parity at first cycle {first}')
        difference = bias-reference_label
        max_delta = max(max_delta, float(np.max(np.abs(difference))))
        max_reference = max(max_reference, float(np.max(np.abs(reference_label))))
        square_delta += float(np.sum(difference*difference))
        samples += difference.size
        digest.update(memoryview(anchor).cast('B'))
        anchor.tofile(file)

    return dict(phase_sha256=digest.hexdigest(), native_step_s=dt, first_cycle=FIRST_CYCLE, last_cycle=end,
                native_tape_shape=[end-FIRST_CYCLE+1, nodes, 6],
                compared_acceleration_components=samples,
                maximum_label_difference_m_s2=max_delta,
                rms_label_difference_m_s2=float(np.sqrt(square_delta/samples)),
                maximum_explicit_label_m_s2=max_reference,
                comparison_atol_m_s2=LABEL_ATOL_M_S2, comparison_rtol=LABEL_RTOL)


def export_intercept(training, model_dir, angle, output_path, initial_local_m, *,
                     block_rows=4096, gains=PD_GAINS):
    """Write a mode-2 callback tape after checking parity with frozen explicit q/v.

    ``training`` is the compact-loaded donor roster in ascending angle order.
    ``initial_local_m`` gives each free node's undeformed XY relative to the plate
    master, in callback order. The six columns are q_rest, zero velocity, and
    predicted local acceleration intercept. The caller supplies the same global
    nominal carrier to both lanes and keeps mode-2 live rotation and force hold.
    """
    started = perf_counter()
    model_dir = Path(model_dir).resolve(strict=True)
    path = Path(output_path)
    if path.exists():
        raise FileExistsError(path)
    if not isinstance(block_rows, int) or block_rows < 1:
        raise ValueError('Use a positive integer native block size')
    initial_local_m = np.asarray(initial_local_m, dtype=float)
    gains = tuple(float(value) for value in gains)
    if (initial_local_m.shape != (56, 2) or not np.isfinite(initial_local_m).all()
            or len(gains) != 2 or not np.isfinite(gains).all() or min(gains) <= 0.):
        raise ValueError('Expected 56 finite XY rest coordinates and positive PD gains')

    donors, events, weights, clock, q, v, provenance = _load_explicit(model_dir, float(angle), training)
    shape = (len(clock), *initial_local_m.shape)
    if q.shape != shape or v.shape != shape or not np.isfinite(q).all() or not np.isfinite(v).all():
        raise ValueError('Expected finite frozen C52 anchor displacements and velocities')
    paths = _target_paths(donors, events, clock, provenance['reference_warp'])
    reference = CubicHermiteSpline(clock, q, v, extrapolate=False)

    temporary = None
    try:
        with NamedTemporaryFile(mode='wb', suffix='.partial', prefix=f'{path.name}.',
                                dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            parity = _stream_tape(file, paths, weights, reference, initial_local_m, gains, block_rows)
        if path.exists():
            raise FileExistsError(path)
        temporary.rename(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()

    return dict(angle_deg=float(angle), **provenance, **parity, gains=list(gains),
                phase_path=str(path.resolve()), source_sha256=explicit._sha(Path(__file__)),
                global_nominal_modified=False, uses_holdout_fine=False,
                method='GP of local PD acceleration folded per donor on target native and old half-step clocks',
                export_wall_s=perf_counter()-started)
