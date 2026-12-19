"""Export frozen fixed-PD W01 references from a speed-only dataset manifest."""

from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

import fit_w01_speed_surrogates as fit


SCHEMA = 'w01_speed_surrogates_v1'
LENGTH_FRACTION = .5
LENGTH_CANDIDATES = (.125, .25, .5, 1.)
NUGGET = 1e-10
FROZEN_ENDPOINTS = fit.W01_OUTPUT/'multicase_speed_01_retry01/speed_1p95_models/fit_receipt.json'


def source_path(row, field, *, required=False):
    value = row.get(field)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f'{row["id"]}: expected an absolute {field} path')
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def accepted(row):
    return row.get('acceptance') == 'accepted_for_training'


def selected_cases(manifest, train_ids, prediction_speed):
    if not math.isfinite(prediction_speed):
        raise ValueError('The prediction speed must be finite')
    rows = manifest['cases']
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate W01 case identifiers in dataset')
    train = {row['id']: row for row in rows if row['role'] == 'train'}
    if any(math.isclose(float(row['speed_m_s']), prediction_speed, rel_tol=0., abs_tol=1e-12)
           for row in train.values()):
        raise ValueError('A target speed marked train cannot be used for held-out prediction')
    if train_ids is None:
        chosen = [row for row in train.values() if row.get('target') is not None and accepted(row)]
    else:
        if len(set(train_ids)) != len(train_ids) or any(key not in train for key in train_ids):
            raise ValueError('Requested training identifiers must be distinct members of the train split')
        chosen = [train[key] for key in train_ids]
        if any(not accepted(row) for row in chosen):
            raise ValueError('Requested training case has not passed dataset acceptance')
    chosen.sort(key=lambda row: float(row['speed_m_s']))
    speeds = np.array([float(row['speed_m_s']) for row in chosen])
    if (len(chosen) < 3 or not np.isfinite(speeds).all() or not np.all(np.diff(speeds) > 0.)
            or tuple(speeds[[0, -1]]) != fit.TRAINING_SPEEDS or not speeds[0] < prediction_speed < speeds[-1]):
        raise ValueError('Need at least three unique training speeds including 1.90 and 2.00, bracketing the prediction')
    cases = [fit.Case(float(row['speed_m_s']), source_path(row, 'target', required=True),
                      source_path(row, 'native_force'), source_path(row, 'bins')) for row in chosen]
    return chosen, cases, speeds


def local_linear_weights(speeds, query):
    right = int(np.searchsorted(speeds, query))
    fraction = (query-speeds[right-1])/(speeds[right]-speeds[right-1])
    weights = np.zeros(len(speeds))
    weights[right-1:right+1] = [1.-fraction, fraction]
    return weights


def gp_weights(speeds, query, length=LENGTH_FRACTION):
    """Matérn-3/2 GP prediction weights with a fitted affine speed mean."""
    span = speeds[-1]-speeds[0]
    center = .5*(speeds[0]+speeds[-1])
    speed = (speeds-center)/span
    test = (query-center)/span

    def kernel(distance):
        scaled = np.sqrt(3.)*np.abs(distance)/length
        return (1.+scaled)*np.exp(-scaled)

    covariance = kernel(speed[:, None]-speed[None, :])+NUGGET*np.eye(len(speed))
    mean = np.column_stack((np.ones(len(speed)), speed))
    system = np.block([[covariance, mean], [mean.T, np.zeros((2, 2))]])
    weights = np.linalg.solve(system, np.r_[kernel(speed-test), 1., test])[:-2]
    np.testing.assert_allclose(weights@mean, [1., test], rtol=0., atol=1e-12)
    return weights


def speed_kernel_selection(speeds, references, clock):
    if len(speeds) < 5:
        return LENGTH_FRACTION, dict(method='fixed on the smaller reference-only check')
    t = np.arange(round(.076/fit.BIN_S), round(.088/fit.BIN_S))*fit.BIN_S
    query = np.column_stack((t-fit.NATIVE_S, t)).ravel()
    folds = []
    losses = np.zeros(len(LENGTH_CANDIDATES))
    for index in range(1, len(speeds)-1):
        speed = speeds[index]
        use = np.arange(len(speeds)) != index
        rows = [fit.sample_positions(reference, clock.map(query, speed, donor))
                for reference, donor in zip(references, speeds)]
        residuals = np.stack([row-rows[index] for i, row in enumerate(rows) if use[i]])

        def errors(weights):
            difference = np.tensordot(weights, residuals, axes=1)
            return np.array([np.sqrt(np.mean(difference[1::2]**2)),
                             np.sqrt(np.mean(((difference[1::2]-difference[::2])/fit.NATIVE_S)**2))])

        baseline = errors(local_linear_weights(speeds[use], speed))
        scale = np.maximum(baseline, [1e-12, 1e-9])
        trial = [errors(gp_weights(speeds[use], speed, length)) for length in LENGTH_CANDIDATES]
        losses += np.mean(np.array(trial)/scale, axis=1)
        folds.append(dict(speed_m_s=float(speed), adjacent_linear_q_m_v_m_s=baseline.tolist(),
                          candidate_q_m_v_m_s=[value.tolist() for value in trial]))
    selected = int(np.argmin(losses))
    return LENGTH_CANDIDATES[selected], dict(
        method='Leave one interior training speed out, retaining both endpoints. '
               'Mean position and reconstructed-velocity RMS relative to adjacent linear on 76–88 ms.',
        length_fractions=list(LENGTH_CANDIDATES), scores=(losses/len(folds)).tolist(), folds=folds)


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def training_sources(rows, cases, baseline, mapping, mappers):
    free = np.frombuffer(mapping, dtype=fit.DOF)
    free = free[free['role'] == 1]
    if len(free) != 256:
        raise ValueError('Expected 256 free coordinates for W01 reference feedback')
    endpoint_targets = {record['speed_m_s']: record for record in baseline['training']}
    references, training = [], []
    for row, case, mapper in zip(rows, cases, mappers):
        end = float(mapper(np.array([fit.END_S]))[0])
        required_rows = round(end/fit.QUARTER_STEP_S)
        if case.native_force is None:
            _, frames = fit.reference_file(case.target)
            native_rows = len(frames)-1
        else:
            other, native_rows = fit.nominal.load_dofs(case.native_force, required_rows)
            if other != mapping:
                raise ValueError(f'{row["id"]}: native force DOFs differ from fixed endpoints')
        reference = fit.selected_reference(case.target, free, native_rows, end)
        if references and not np.array_equal(reference[-1], references[0][-1]):
            raise ValueError(f'{row["id"]}: projected reference uses a different node mapping')
        references.append(reference)
        if case.speed in endpoint_targets:
            source = endpoint_targets[case.speed]
            target, bins = source['target'], source['nominal_bins']
        else:
            target = fit.model_receipt(case.target)
            bins = fit.model_receipt(case.bins) if case.bins is not None else None
        for field, metadata in [('target', target), ('bins', bins)]:
            expected = row.get(f'{field}_sha256')
            if expected is not None and (metadata is None or metadata['sha256'] != expected):
                raise ValueError(f'{row["id"]}: {field} hash disagrees with dataset receipt')
        training.append(dict(id=row['id'], speed_m_s=case.speed, target=target, nominal_bins=bins,
                             force_metadata_source=str(case.native_force) if case.native_force else None,
                             source_native_cells=native_rows, max_query_time_s=end))
    return references, training


def verify_endpoints(baseline, archived):
    common_keys = ('schema', 'native_cells', 'end_s', 'nominal_bin_s', 'native_step_s', 'feedback_update_s',
                   'beta_position_s_inv2', 'beta_velocity_s_inv')
    if any(baseline[key] != archived[key] for key in common_keys):
        raise ValueError('Endpoint suite changed the archived clocks or fixed gains')
    if any(baseline[key]['sha256'] != archived[key]['sha256']
           for key in ('drive_deck', 'feedback_beta_training')):
        raise ValueError('Archived prescribed drive or fixed feedback slope source changed')
    for new, old in zip(baseline['training'], archived['training'], strict=True):
        if (new['speed_m_s'] != old['speed_m_s'] or any(new[key]['sha256'] != old[key]['sha256']
                for key in ('target', 'nominal_bins'))):
            raise ValueError('Archived two-point baseline training data changed')


def run(manifest_path, prediction_speed, output, train_ids):
    manifest_path, output = manifest_path.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    rows, cases, speeds = selected_cases(manifest, train_ids, prediction_speed)
    endpoint_cases = [cases[0], cases[-1]]
    if any(case.native_force is None or case.bins is None for case in endpoint_cases):
        raise ValueError('Both baseline endpoints require original native force metadata and 2-us bins')
    curve = fit.read_drive_curve(fit.SOURCE_DECK)
    clock = fit.ProgressClock(*curve)
    mappers = [lambda times, speed=case.speed: clock.map(times, prediction_speed, speed) for case in cases]
    slopes = json.loads(fit.BETA_RECEIPT.read_text(encoding='utf-8'))
    beta = (slopes['linear_gp_beta_q_s2'], slopes['linear_gp_beta_v_s1'])
    archived = json.loads(FROZEN_ENDPOINTS.read_text(encoding='utf-8'))
    source_manifest = fit.model_receipt(manifest_path)
    linear_weights = local_linear_weights(speeds, prediction_speed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='w01_speed_dataset_', dir=output.parent) as temporary:
        root = Path(temporary)/'suite'
        # Use the original fit path so the endpoint baseline follows the legacy arithmetic.
        baseline = fit.fit_speed_surrogates(endpoint_cases, prediction_speed, root/'two_point', curve, beta,
                                            end_s=fit.END_S)
        baseline.update(drive_deck=fit.model_receipt(fit.SOURCE_DECK),
                        feedback_beta_training=fit.model_receipt(fit.BETA_RECEIPT),
                        frozen_split_receipt=fit.model_receipt(FROZEN_ENDPOINTS))
        verify_endpoints(baseline, archived)
        mapping, _ = fit.nominal.load_dofs(endpoint_cases[0].native_force, 1)
        references, training = training_sources(rows, cases, baseline, mapping, mappers)
        length, selection = speed_kernel_selection(speeds, references, clock)
        predictive_weights = gp_weights(speeds, prediction_speed, length)
        packages = []
        endpoint_training = [dict(record, id=row['id']) for record, row in zip(baseline['training'], [rows[0], rows[-1]])]
        frames = baseline['native_cells']//round(fit.OBSERVED_STEP_S/fit.NATIVE_S)
        for arm, weights, method in [
            ('linear', linear_weights, 'Adjacent piecewise-linear speed interpolation at common prescribed progress'),
            ('gp', predictive_weights, 'Matérn-3/2 GP across aligned speeds, with an affine speed mean'),
        ]:
            folder = root/arm
            folder.mkdir()
            support = np.flatnonzero(weights)
            link_or_copy(root/'two_point/w01_nominal_gp.bin', folder/'w01_nominal_gp.bin')
            fit.export_feedback(folder/'w01_gp_model.bin', frames, beta,
                                [references[i] for i in support], [mappers[i] for i in support], weights[support])
            packages.append((arm, weights, method, list(fit.TRAINING_SPEEDS)))

        skip = None
        if all(case.bins is not None and case.native_force is not None for case in cases):
            folder = root/'gp_both'
            folder.mkdir()
            edges = fit.BIN_S*np.arange(round(fit.END_S/fit.BIN_S)+1)
            prediction = np.zeros((len(edges)-1, fit.nominal.FORCE_DOF))
            for case, mapper, weight in zip(cases, mappers, predictive_weights):
                force_edges, values = fit.read_force_bins(case.bins)
                prediction += weight*fit.remap_force_means(force_edges, values, mapper(edges))
            known = np.ones(len(prediction), dtype=bool)
            segments, approximation = fit.nominal.fit(prediction, known, fit.MAX_RMS_N, fit.MAX_PEAK_N)
            accuracy = fit.nominal.metrics(prediction, approximation, known)
            if accuracy['rmse_n'] > fit.MAX_RMS_N or accuracy['peak_component_error_n'] > fit.MAX_PEAK_N:
                raise ValueError('Multi-speed nominal export misses the frozen force tolerance')
            fit.nominal.export_model(folder/'w01_nominal_gp.bin', mapping, segments, len(prediction))
            link_or_copy(root/'gp/w01_gp_model.bin', folder/'w01_gp_model.bin')
            packages.append(('gp_both', predictive_weights, 'Same reference GP and multi-speed nominal force GP', speeds.tolist()))
        else:
            skip = [row['id'] for row, case in zip(rows, cases) if case.bins is None or case.native_force is None]

        receipts = {}
        for arm, weights, method, nominal_speeds in [
            ('two_point', None, baseline['cross_speed_method'], list(fit.TRAINING_SPEEDS)), *packages
        ]:
            included = (endpoint_training if weights is None else
                        [dict(record, weight=float(weight)) for record, weight in zip(training, weights)])
            references_used = [record['speed_m_s'] for record in included if record['weight'] != 0.]
            folder = root/arm
            models = {key: fit.model_receipt(folder/name) for key, name in
                      [('nominal', 'w01_nominal_gp.bin'), ('feedback', 'w01_gp_model.bin')]}
            for model in models.values():
                model['path'] = str(output/arm/Path(model['path']).name)
            receipt = dict(baseline, schema=SCHEMA, package_arm=arm, training=included, models=models,
                           manifest=source_manifest, training_speeds_m_s=[row['speed_m_s'] for row in included],
                           reference_training_speeds_m_s=references_used,
                           nominal_training_speeds_m_s=nominal_speeds, cross_speed_method=method,
                           nominal_source='multi-speed GP' if arm == 'gp_both' else 'shared baseline endpoint model',
                           data_scope='Only selected train rows accessed. Held-out F2 is scoring only.')
            if arm.startswith('gp'):
                receipt['gp'] = dict(covariance='Matérn-3/2', mean='affine', length_fraction=length,
                                     length_m_s=float(length*(speeds[-1]-speeds[0])), nugget=NUGGET,
                                     selection=selection)
            if arm == 'gp_both':
                receipt['nominal_export_fit_against_predicted_bins'] = accuracy
            fit.write_status(folder/'fit_receipt.json', receipt)
            receipts[arm] = receipt
        nominal_hashes = {receipts[arm]['models']['nominal']['sha256'] for arm in ['two_point', 'linear', 'gp']}
        if len(nominal_hashes) != 1:
            raise ValueError('Reference-only lanes must use identical nominal force files')
        suite = dict(schema='w01_speed_dataset_gp_v1', prediction_speed_m_s=prediction_speed,
                     selected_train_ids=[row['id'] for row in rows], training_speeds_m_s=speeds.tolist(),
                     manifest=source_manifest, packages={arm: str(output/arm/'fit_receipt.json') for arm in receipts},
                     fit_source=fit.model_receipt(Path(__file__).resolve()),
                     gp_both_skipped_missing_force_labels=skip)
        fit.write_status(root/'fit_suite_receipt.json', suite)
        root.rename(output)
    return suite


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--speed', '--speed-m-s', type=float, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--train-ids', nargs='+')
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.speed, args.out, args.train_ids), indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
