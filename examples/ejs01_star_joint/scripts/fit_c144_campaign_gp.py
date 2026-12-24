"""Fit and freeze an EJS01 C144 conditional GP using verified training labels."""

import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import PchipInterpolator

import drive_scale_gp as legacy
import gp_nominal_feedback as temporal_gp
import gp_reference_feedback as feedback
import oracle_probe as probe
import run_star as run


MODEL_SCHEMA = 'ejs01-c144-campaign-conditional-gp-v1'
PREDICTION_SCHEMA = 'ejs01-c144-gp-prediction-v1'
GRID = 'C144'
NATIVE_DT = run.DT
PERIOD = feedback.PERIOD * NATIVE_DT
COUNT = round(run.RUN_END / PERIOD) + 1
TARGET_COUNT = round(run.RUN_END / NATIVE_DT) + 2
BLOCK = 2048
MESH_FIELDS = (('coords_m', '<f8'), ('elements', '<i8'), ('rubber_nodes', '<i8'), ('master_nodes', '<i8'))
PAIRED_CLOCK_CONTRACT = 'shared_target_native_old_halfstep_v1'
NOMINAL_DEFINITION = 'Interval mean of native calibrated CLOAD knots. The final row represents one native knot.'


@dataclass(frozen=True)
class Donor:
    scale: float
    anchors: np.ndarray
    nominal: np.ndarray
    target: np.ndarray
    provenance: dict


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, data):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def case_id(scale):
    return f'scale_{round(scale * 10000):05}'


def mesh_signature(model):
    digest = hashlib.sha256()
    for field, dtype in MESH_FIELDS:
        array = np.ascontiguousarray(model[field], dtype=dtype)
        digest.update(field.encode('ascii') + b'\0')
        digest.update(np.asarray(array.shape, dtype='<i8').tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def effective_masses(model, inertia):
    cells = model['elements']
    polygon = model['coords_m'][cells]
    x, y = polygon[..., 0], polygon[..., 1]
    area = .5 * np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1)
    if not np.isfinite(area).all() or np.any(area <= 0.):
        raise ValueError('Expected positive C144 elastomer element areas')
    mass = np.zeros(len(model['coords_m']))
    # Same area-lumped NBR80 mass convention as the verified EJS01 fixed PD.
    np.add.at(mass, cells, (area * 1310. * run.RUBBER_WIDTH / 4.)[:, None])
    result = np.r_[np.repeat(mass[model['rubber_nodes']], 2), inertia]
    if not np.isfinite(result).all() or np.any(result <= 0.):
        raise ValueError('Expected positive mass or shaft inertia for every controlled component')
    return result


def bound_array(path, fingerprint, shape, verify_hash, *, preload=False):
    size = fingerprint['bytes']
    if path.resolve() != Path(fingerprint['path']).resolve() or path.stat().st_size != size:
        raise ValueError(f'Training array path or byte count differs from its verified receipt: {path}')
    if preload:
        # Source archives use float32/64 and the default NumPy header limit.
        if not 0 < size <= int(np.prod(shape)) * 8 + 10_012:
            raise ValueError(f'Training array exceeds the preload byte bound: {path}')
        with path.open('rb') as stream:
            blob = stream.read(size + 1)
        if len(blob) != size or hashlib.sha256(blob).hexdigest() != fingerprint['sha256']:
            raise ValueError(f'Training array fingerprint changed during preload: {path}')
        values = np.load(BytesIO(blob), allow_pickle=False)
    else:
        if verify_hash and run.digest(path) != fingerprint['sha256']:
            raise ValueError(f'Training array fingerprint changed: {path}')
        values = np.load(path, mmap_mode='r', allow_pickle=False)
    if values.shape != shape or values.dtype.kind != 'f':
        raise ValueError(f'Unexpected verified training shape or representation: {path}')
    return values


def read_donor(root, scale, *, verify_hash=True, require_impulse_intervals=False, preload=False):
    case_path = root / 'cases' / case_id(scale) / 'case.json'
    case = read_json(case_path)
    if case['status'] != 'verified' or case['drive_scale'] != scale or case['grid'] != GRID:
        raise ValueError(f'Invalid C144 training case receipt: {case_path}')
    coarse = Path(case['assets']['coarse']).resolve()
    labels = Path(case['assets']['labels']).resolve()
    if root not in coarse.parents or root not in labels.parents:
        raise ValueError(f'Expected C144 coarse and label assets inside the dataset: {case_path}')
    receipt_path = labels / 'receipt.json'
    receipt = read_json(receipt_path)
    if (receipt['status'] != 'verified_training_labels' or receipt['split'] != 'train'
            or receipt['drive_scale'] != scale or receipt['coarse_dt_s'] != NATIVE_DT
            or receipt['nominal_period_s'] != PERIOD or receipt['nominal_start_s'] != 0.
            or receipt['physical_horizon_s'] != run.SCORE_END or receipt['calibrated_offset_cycles'] != -1
            or receipt['independent_native_replay']['force_period_s'] != NATIVE_DT):
        raise ValueError(f'Unexpected native clock, split or verification in {receipt_path}')
    if require_impulse_intervals:
        audit = receipt['inverse_audit']
        missing = COUNT * feedback.PERIOD - 1 - audit['steps_checked']
        if (receipt['nominal_definition'] != NOMINAL_DEFINITION or audit['coarse_dt_s'] != NATIVE_DT
                or missing not in (0, 1) or audit['repeated_terminal_tail_knots'] != missing):
            raise ValueError(f'Expected audited two-knot intervals and one terminal native knot: {receipt_path}')

    source_path = labels / 'source.json'
    source = read_json(source_path)
    if (source['split'] != 'train' or source['drive_scale'] != scale
            or run.digest(source_path) != receipt['source']['sha256']):
        raise ValueError(f'Invalid training source binding: {source_path}')
    # The verified projection and event receipt already bind the F3 donor.
    # The fitter reads no F3 native trajectory files.
    fine_provenance = source['fine']['trajectory.npz']
    if Path(fine_provenance['path']).parent.resolve() != Path(case['assets']['fine']).resolve():
        raise ValueError(f'F3 donor identity differs from the label source: {case_path}')
    mesh_path = coarse / 'mesh.npz'
    native_path = coarse / 'receipt.json'
    if (run.digest(mesh_path) != source['coarse']['mesh.npz']['sha256']
            or run.digest(native_path) != source['coarse']['receipt.json']['sha256']):
        raise ValueError(f'Coarse mesh or solve receipt changed: {coarse}')
    native = read_json(native_path)
    if (native['status'] != 'solved' or len(native['physical_checks']) != 15
            or not all(native['physical_checks'].values())):
        raise ValueError(f'C144 donor has not passed the native audits: {coarse}')
    with np.load(mesh_path, allow_pickle=False) as bundle:
        model = {name: bundle[name] for name, _ in MESH_FIELDS}
        if len(model['elements']) != 144 or len(model['rubber_nodes']) != 216 or float(bundle['drive_scale']) != scale:
            raise ValueError(f'C144 topology or amplitude disagrees with its training case: {coarse}')
    columns = [dict(node_id=node + 1, axis=axis, unit='N m' if axis == 'ZZ' else 'N')
               for node, axis in probe.dofs(model)[2]]
    if receipt['nominal_columns'] != columns or receipt['nominal_shape'] != [COUNT, len(columns)]:
        raise ValueError(f'The native force component map changed: {receipt_path}')
    nominal = bound_array(labels / 'nominal_2us.npy', receipt['nominal'], (COUNT, len(columns)), verify_hash,
                          preload=preload)
    target = bound_array(labels / 'projected_target.npy', receipt['projected_target'],
                         (TARGET_COUNT, len(columns)), verify_hash, preload=preload)
    anchors = legacy.phase_anchors([receipt['phase_summary']['fine_events'][event] for event in legacy.EVENTS])
    if not np.array_equal(receipt['phase_summary']['command_phase_time_s'], run.PHASES):
        raise ValueError(f'Donor drive phase schedule differs: {receipt_path}')
    provenance = dict(drive_scale=scale, case_receipt=str(case_path), case_sha256=run.digest(case_path),
                      label_receipt=str(receipt_path), label_receipt_sha256=run.digest(receipt_path),
                      nominal_sha256=receipt['nominal']['sha256'], target_sha256=receipt['projected_target']['sha256'],
                      fine_trajectory_sha256=fine_provenance['sha256'], phase_anchors_s=anchors.tolist())
    if require_impulse_intervals:
        provenance.update(source_nominal_definition=receipt['nominal_definition'], repeated_terminal_knots=missing)
    return Donor(scale, anchors, nominal, target, provenance), model, columns, native['output_actual_inertia_z_kg_m2']


def training_roster(root, expected, requested_queries):
    manifest_path = root / 'manifest.json'
    manifest = read_json(manifest_path)
    status = read_json(root / 'status.json')
    available = set(manifest['candidate_scales']) | {float(scale) for scale in manifest['seed_archives']}
    reserved = tuple(manifest['reserved_unseen_scales'])
    forbidden = set(reserved) | set(manifest['historical_diagnostic_scales'])
    train = sorted(status['verified_train_scales'])
    query = reserved if requested_queries is None else tuple(requested_queries)
    if (manifest.get('schema') != 'ejs01-drive-scale-campaign-v1' or status.get('grid') != GRID
            or len(train) != expected or len(set(train)) != expected
            or not set(train) <= available or set(train) & forbidden):
        raise ValueError(f'Expected {expected} distinct verified C144 TRAIN amplitudes, got {train}')
    if (not query or len(set(query)) != len(query) or not set(query) <= set(reserved)
            or any(not train[0] < scale < train[-1] for scale in query)):
        raise ValueError(f'Expected distinct reserved query amplitudes within the TRAIN range: {query}')
    return manifest_path, train, query


def interpolate(values, step, clock):
    row = clock / step
    lower = np.clip(np.floor(row).astype(np.int64), 0, len(values) - 2)
    fraction = row - lower
    if np.min(fraction) < -1.e-7 or np.max(fraction) > 1. + 1.e-7:
        raise ValueError('Phase alignment exceeds the verified donor native clock')
    first = values[lower].astype(np.float64, copy=False)
    last = values[lower + 1].astype(np.float64, copy=False)
    return first + fraction[:, None] * (last - first)


def condition_phase(donors, scale):
    scales = np.asarray([donor.scale for donor in donors])
    weights = legacy.condition_weights(scales, scale)
    design = np.column_stack((np.ones(len(scales)), scales - scales.mean()))
    events = np.stack([donor.anchors[[1, 4, 5]] for donor in donors])
    predicted_events = np.array([1., scale - scales.mean()]) @ np.linalg.lstsq(design, events, rcond=None)[0]
    return weights, legacy.phase_anchors(predicted_events)


def forecast(donors, scale, clock, mass):
    weights, query_anchors = condition_phase(donors, scale)
    native_previous = np.maximum(0., clock - NATIVE_DT)
    force, intercept, reference_q, reference_previous = np.zeros((4, len(clock), len(mass)))
    kp, kd = feedback.GAINS

    for donor, weight in zip(donors, weights):
        warp = PchipInterpolator(query_anchors, donor.anchors, extrapolate=False)
        times = warp(clock)
        old_on_donor = np.maximum(0., times - NATIVE_DT)
        old_on_query = warp(native_previous)
        jacobian = warp(clock, 1)
        if not np.isfinite(times).all() or not np.isfinite(jacobian).all() or np.any(jacobian <= 0.):
            raise ValueError(f'Expected an ordered invertible phase clock for donor {donor.scale:g}')
        for start in range(0, len(clock), BLOCK):
            take = slice(start, min(start + BLOCK, len(clock)))
            # Warp rubber force with its impulse Jacobian. The EJS01 shaft
            # load remains on the command clock, independent of contact warp.
            nominal = interpolate(donor.nominal, PERIOD, times[take])
            nominal[:, :-1] *= jacobian[take, None]
            nominal[:, -1] = interpolate(donor.nominal[:, -1:], PERIOD, clock[take])[:, 0]
            q = interpolate(donor.target, NATIVE_DT, times[take])
            old_q = interpolate(donor.target, NATIVE_DT, old_on_donor[take])
            v = (q - old_q) / NATIVE_DT
            force[take] += weight * nominal
            intercept[take] += weight * (nominal + mass * (kp * q + kd * v))
            reference_q[take] += weight * q
            reference_previous[take] += weight * interpolate(donor.target, NATIVE_DT, old_on_query[take])

    reference_v = (reference_q - reference_previous) / NATIVE_DT
    return force, intercept, reference_q, reference_v, weights, query_anchors


def nominal_widths(clock):
    # Recovered row k averages CLOAD knots 2k and 2k+1. Row 78050
    # contains one native knot on the solver tail after the score horizon.
    return np.where(clock == run.RUN_END, NATIVE_DT, PERIOD)


def source_impulse(nominal):
    clock = np.arange(len(nominal)) * PERIOD
    clock[-1] = run.RUN_END
    widths = nominal_widths(clock)
    edges = np.r_[clock, run.RUN_END + NATIVE_DT]
    if not np.allclose(np.diff(edges), widths, rtol=0., atol=1.e-15):
        raise ValueError('Verified nominal means do not cover the native bin edges and terminal singleton')
    cumulative = np.empty((len(edges), nominal.shape[1]))
    cumulative[0] = 0.
    for start in range(0, len(nominal), BLOCK):
        stop = min(start + BLOCK, len(nominal))
        cumulative[start + 1:stop + 1] = nominal[start:stop] * widths[start:stop, None]
    np.cumsum(cumulative, axis=0, out=cumulative)
    return edges, cumulative


def impulse_at(edges, cumulative, clock):
    index = np.clip(np.searchsorted(edges, clock, side='right') - 1, 0, len(edges) - 2)
    fraction = (clock - edges[index]) / (edges[index + 1] - edges[index])
    if not np.isfinite(fraction).all() or np.min(fraction) < -1.e-7 or np.max(fraction) > 1. + 1.e-7:
        raise ValueError('Phase alignment exceeds the audited native nominal impulse intervals')
    return cumulative[index] + fraction[:, None] * (cumulative[index + 1] - cumulative[index])


def forecast_paired(donors, scale, clock, mass, *, explicit_only=False):
    """Align common donor labels, then perform the two contraction orders independently."""
    weights, query_anchors = condition_phase(donors, scale)
    widths = nominal_widths(clock)
    ends = clock + widths
    native_previous = np.maximum(0., clock - NATIVE_DT)
    impulse, reference_q, reference_v = np.zeros((3, len(clock), len(mass)))
    intercept = None if explicit_only else np.zeros_like(impulse)
    kp, kd = feedback.GAINS

    for donor, weight in zip(donors, weights):
        warp = PchipInterpolator(query_anchors, donor.anchors, extrapolate=False)
        times, old_times = warp(clock), warp(native_previous)
        # A unit-slope continuation carries the last, one-step solver knot.
        end_times = warp(np.minimum(ends, run.RUN_END)) + np.maximum(0., ends - run.RUN_END)
        edges, cumulative = source_impulse(donor.nominal)
        if not np.isfinite(times).all() or not np.isfinite(old_times).all() or np.any(end_times <= times):
            raise ValueError(f'Expected an ordered invertible phase clock for donor {donor.scale:g}')
        for start in range(0, len(clock), BLOCK):
            take = slice(start, min(start + BLOCK, len(clock)))
            donor_impulse = impulse_at(edges, cumulative, end_times[take]) - impulse_at(edges, cumulative, times[take])
            shaft = cumulative[:, -1:]
            donor_impulse[:, -1] = (impulse_at(edges, shaft, ends[take]) - impulse_at(edges, shaft, clock[take]))[:, 0]
            q = interpolate(donor.target, NATIVE_DT, times[take])
            old = interpolate(donor.target, NATIVE_DT, old_times[take])
            v = (q - old) / NATIVE_DT
            # Direct: contract B before the condition GP applies its weights.
            if intercept is not None:
                donor_force = donor_impulse / widths[take, None]
                intercept[take] += weight * (donor_force + mass * (kp * q + kd * v))
            # Explicit: weight the separate physical labels before contraction.
            impulse[take] += weight * donor_impulse
            reference_q[take] += weight * q
            reference_v[take] += weight * v

    return impulse / widths[:, None], intercept, reference_q, reference_v, weights, query_anchors


def time_support(count):
    rows = np.arange(count)
    mask = rows % temporal_gp.SUPPORT_STRIDE == 0
    # Original F3 archive output cadence is fixed by the verified 50 us card.
    archive_rows = np.arange(round(run.RUN_END / run.HISTORY_DT) + 1) * round(run.HISTORY_DT / PERIOD)
    mask[np.clip((archive_rows[:, None] + [-1, 0, 1]).ravel(), 0, count - 1)] = True
    mask[-1] = True
    return np.flatnonzero(mask)


def export_query(output, scale, donors, masses, columns, signature, centers, *, paired_clock=False):
    started = perf_counter()
    clock = np.arange(COUNT) * PERIOD
    # The last integer native knot and the archived RUN_END can differ by one ulp.
    clock[-1] = run.RUN_END
    predictor = forecast_paired if paired_clock else forecast
    nominal, combined, q, v, weights, anchors = predictor(donors, scale, clock, masses)
    forecast_seconds = perf_counter() - started
    carrier = temporal_gp.predict(centers, temporal_gp.fit(nominal, centers), len(clock))
    carrier_seconds = perf_counter() - started - forecast_seconds
    carrier_fit = temporal_gp.force_error(nominal, carrier)
    # Both feedback variants see the same temporal-GP nominal representation.
    # Changing that representation must not perturb the learned feedback term.
    combined += carrier - nominal
    kp, kd = feedback.GAINS
    bias = (kp * q + kd * v) * masses
    for array in (carrier, combined, q, v, bias):
        if not np.isfinite(array).all():
            raise ValueError(f'Nonfinite conditional prediction at amplitude {scale:g}')
        array[0] = 0.
    explicit = carrier + bias
    lane_difference = temporal_gp.force_error(explicit, combined)
    contract = {}
    if paired_clock:
        epsilon_factor = 64 * np.finfo(np.float64).eps
        bound = {name: epsilon_factor * max(1., np.max(np.abs(explicit[:, cols])), np.max(np.abs(combined[:, cols])))
                 for name, cols in (('node_force_n', slice(None, -1)), ('output_torque_nm', slice(-1, None)))}
        equivalent = all(lane_difference[name]['peak_absolute'] <= tolerance for name, tolerance in bound.items())
        if not equivalent:
            raise ValueError(f'Common-clock intercept contraction differs beyond float64 tolerance at {scale:g}')
        contract = dict(
            clock_contract=PAIRED_CLOCK_CONTRACT, same_state_equivalent=True,
            same_state_peak_tolerance=bound,
            nominal_impulse_transport=dict(
                source='Calibrated 1 us CLOAD knot interval means, reconstructed as cumulative impulse.',
                source_start_s=0., interior_effective_duration_s=PERIOD, terminal_effective_duration_s=NATIVE_DT,
                rubber='PCHIP maps target bin edges into donor cumulative impulse; take the interval difference.',
                output_shaft='Cumulative impulse evaluated on the same unwarped command-clock bin edges.',
                export='Divide conditioned impulse by target effective bin duration, then use shared Wendland GP carrier.',
                legacy_change='Cumulative impulse differences replace sampled force times the warp Jacobian, so the two new lanes share a carrier that can differ from the archived legacy carrier.',
            ),
            common_forecast_s=forecast_seconds, shared_nominal_carrier_gp_s=carrier_seconds,
        )
    folder = output / case_id(scale)
    folder.mkdir(exist_ok=False)
    np.save(folder / 'nominal_2us.npy', carrier, allow_pickle=False)
    np.save(folder / 'combined_intercept_2us.npy', combined, allow_pickle=False)
    np.savez(folder / 'reference_feedback.npz', bias=bias, beta=-feedback.GAINS, masses=masses,
             teacher_gains=feedback.GAINS, pulse=np.zeros_like(masses))
    np.save(folder / 'target_2us.npy', np.stack((q, v), axis=-1), allow_pickle=False)
    artifacts = {path.name: run.digest(path) for path in sorted(folder.iterdir())}
    path = folder / 'receipt.json'
    write_json(path, dict(
        schema=PREDICTION_SCHEMA, grid=GRID, drive_scale=scale,
        training_scales=[donor.scale for donor in donors], heldout_data_opened=False, holdout_coarse_opened=False,
        native_dt_s=NATIVE_DT, nominal_period_s=PERIOD, feedback_period_s=NATIVE_DT, nominal_start_s=0.,
        physical_horizon_s=run.SCORE_END, native_horizon_s=run.RUN_END, nominal_shape=[COUNT, len(masses)],
        nominal_columns=columns, mesh_signature_sha256=signature, beta=(-feedback.GAINS).tolist(),
        teacher_gains=feedback.GAINS.tolist(), artifact_sha256=artifacts,
        condition_weights=weights.tolist(), query_phase_anchors_s=anchors.tolist(), carrier_fit=carrier_fit,
        direct_intercept=('Construct each donor Fnom+M(Kp*q+Kd*v) from target-clock labels before applying shared GP weights.'
                          if paired_clock else 'Shared condition GP applied to donor Fnom+M(Kp*q+Kd*v); v is the previous native half-step.'),
        explicit_reference=('Apply shared GP weights separately to aligned impulse, displacement and target-clock old half-step velocity.'
                            if paired_clock else 'Reference displacements use the same condition weights. Velocity uses the previous query-clock native step.'),
        nominal_scope='Rubber force uses contact-phase impulse transport; shaft force keeps the command clock.',
        same_state_direct_vs_explicit=lane_difference, fit_export_s=perf_counter() - started,
        **contract,
    ))
    return dict(path=str(path), sha256=run.digest(path))


def fit(root, output, expected_donors, query_scales=None, *, paired_clock=False, preload_donors=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    if expected_donors < 3 or output.exists():
        raise ValueError('Supply at least three donors and a new model output directory')
    if preload_donors and not paired_clock:
        raise ValueError('Donor preload requires the paired-clock fit')
    manifest, training, queries = training_roster(root, expected_donors, query_scales)
    start = perf_counter()
    donors = []
    for scale in training:
        donor, model, columns, inertia = read_donor(root, scale, require_impulse_intervals=paired_clock,
                                                   preload=preload_donors)
        signature = mesh_signature(model)
        mass = effective_masses(model, inertia)
        if not donors:
            common_signature, common_mass, common_columns = signature, mass, columns
        elif (signature != common_signature or not np.array_equal(mass, common_mass) or columns != common_columns):
            raise ValueError(f'Donor {scale:g} differs in coarse geometry, masses or force order')
        donors.append(donor)
        print(f'Bound C144 TRAIN {scale:.4f}', flush=True)

    output.mkdir(parents=True, exist_ok=False)
    centers = time_support(COUNT)
    cases = {}
    for scale in queries:
        print(f'Forecasting reserved C144 amplitude {scale:.4f}', flush=True)
        cases[case_id(scale)] = export_query(output, scale, donors, common_mass, common_columns, common_signature, centers,
                                             paired_clock=paired_clock)
    code = (Path(__file__), Path(legacy.__file__), Path(temporal_gp.__file__), Path(feedback.__file__))
    write_json(output / 'receipt.json', dict(
        schema=MODEL_SCHEMA, status='frozen', grid=GRID, training_scales=training, query_scales=list(queries),
        heldout_data_opened=False, holdout_coarse_opened=False, case_receipts=cases,
        native_dt_s=NATIVE_DT, nominal_period_s=PERIOD, feedback_period_s=NATIVE_DT, nominal_columns=common_columns,
        training_manifest=dict(path=str(manifest), sha256=run.digest(manifest)),
        condition_kernel=dict(name='Matern 3/2', affine_mean=True, length_scale=legacy.LENGTH_SCALE,
                              nugget=legacy.CONDITION_NUGGET),
        nominal_time_kernel=dict(name='Wendland C2', radius_s=temporal_gp.RADIUS * PERIOD,
                                 support_count=len(centers), stride=temporal_gp.SUPPORT_STRIDE,
                                 nugget=temporal_gp.NUGGET),
        mesh_signature_sha256=common_signature, sources=[donor.provenance for donor in donors],
        code_sha256={path.name: run.digest(path) for path in code}, fit_export_s=perf_counter() - start,
        **(dict(clock_contract=PAIRED_CLOCK_CONTRACT, same_state_equivalent=True) if paired_clock else {}),
        **(dict(donor_storage='verified_ram_preload') if preload_donors else {}),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-donors', type=int, default=21)
    parser.add_argument('--query-scale', action='append', type=float)
    parser.add_argument('--paired-clock', action='store_true', help='Fit both contraction orders on one target half-step clock')
    parser.add_argument('--preload-donors', action='store_true', help='Load paired-clock donor arrays into RAM in one verified read')
    args = parser.parse_args()
    if args.preload_donors and not args.paired_clock:
        parser.error('--preload-donors requires --paired-clock')
    fit(args.dataset_root, args.output, args.expected_donors, args.query_scale, paired_clock=args.paired_clock,
        preload_donors=args.preload_donors)


if __name__ == '__main__':
    main()
