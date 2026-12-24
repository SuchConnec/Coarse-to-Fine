"""Recover and independently replay EJS01 training labels on a nested coarse mesh."""

import argparse
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

import compare_star as compare
import drive_scale_labels as labels
import oracle_probe as probe
import oracle_replay as oracle
import run_star as run


STARTER = f'{run.CASE}_0000.rad'
ENGINE = f'{run.CASE}_0001.rad'
HISTORY = f'{run.CASE}T01'
FINE_STEP_S = .25e-6
FINE_ELEMENTS = 11520


def checked_source(folder, scale, step, elements, material):
    binding_path = folder / 'binding.json'
    if binding_path.is_file():
        binding = labels.load_json(binding_path)
        if binding.get('declared_role') in ('holdout', 'heldout', 'test', 'development', 'dev'):
            raise ValueError(f'Source binding reserves this run for evaluation: {folder}')
        if 'drive_scale' in binding and binding['drive_scale'] != scale:
            raise ValueError(f'Source binding disagrees with the requested drive scale: {folder}')
    receipt = labels.load_json(folder / 'receipt.json')
    model = labels.source_model(folder, scale, step, elements, material)
    files = {name: labels.fingerprint(folder / name)
             for name in (STARTER, ENGINE, HISTORY, 'mesh.npz', 'trajectory.npz')}
    if any(receipt['source_hashes'][name] != item['sha256'] for name, item in files.items()):
        raise ValueError(f'Native source fingerprints disagree with the receipt in {folder}')
    files['receipt.json'] = labels.fingerprint(folder / 'receipt.json')
    if binding_path.is_file():
        files['binding.json'] = labels.fingerprint(binding_path)
    return model, receipt, files


def validate_pair(coarse, fine, coarse_receipt, fine_receipt):
    if len(coarse['elements']) >= len(fine['elements']):
        raise ValueError('The candidate must have fewer elastomer elements than F3')
    for model in (coarse, fine):
        if not np.array_equal(run.verify_insert(model), model['rubber_nodes']):
            raise ValueError('The ordered load nodes must match the connected elastomer mesh')
        if (float(model['score_end_s']) != run.SCORE_END
                or not np.array_equal(model['phase_time_s'], run.PHASES)
                or not np.isclose(float(model['contact_gap_m']), run.GAP, rtol=0., atol=1.e-12)):
            raise ValueError('Expected the frozen drive phases, horizon and contact gap')
    for key in ('contact_hub', 'contact_side', 'root_hub'):
        if not np.array_equal(coarse[key], fine[key]):
            raise ValueError(f'Native contact channel order differs for {key}')
    for key in ('contact_segments', 'root_segments', 'master_nodes', 'input_secondary', 'output_secondary'):
        if not np.array_equal(coarse['coords_xyz_m'][coarse[key]], fine['coords_xyz_m'][fine[key]]):
            raise ValueError(f'Rigid geometry or ordering differs for {key}')
    reference_inertia = fine_receipt['output_actual_inertia_z_kg_m2']
    if not np.isclose(coarse_receipt['output_actual_inertia_z_kg_m2'], reference_inertia, rtol=1.e-10, atol=0.):
        raise ValueError('Candidate output inertia differs from the fine reference')
    nodes = coarse['rubber_nodes']
    fine_nodes = fine['rubber_nodes']
    distance, index = cKDTree(fine['coords_m'][fine_nodes]).query(coarse['coords_m'][nodes])
    if len(np.unique(index)) != len(nodes) or np.max(distance) > compare.NODE_TOL_M:
        raise ValueError('All candidate elastomer nodes must be unique coincident F3 material nodes')
    interior = np.isin(nodes, coarse['interior_nodes'])
    if not np.any(interior) or not np.isin(fine_nodes[index[interior]], fine['interior_nodes']).all():
        raise ValueError('Candidate interior nodes must correspond to F3 interior nodes')
    return {'common_rubber_nodes': len(nodes), 'common_interior_nodes': int(interior.sum()),
            'maximum_coordinate_difference_m': float(np.max(distance))}


def generate(coarse, fine, output, scale, *, split='train'):
    coarse, fine, output = (Path(path).resolve() for path in (coarse, fine, output))
    if not math.isfinite(scale) or not 0. < scale <= 1.:
        raise ValueError('Drive scale must lie in (0, 1]')
    if output.exists():
        raise FileExistsError(output)
    if coarse == fine or coarse in output.parents or fine in output.parents:
        raise ValueError('Use distinct source folders and a separate new output directory')
    labels.ensure_space(output)
    material = (run.ROOT / 'material_nbr80.rad').read_text(encoding='ascii').strip()
    coarse_elements = labels.load_json(coarse / 'receipt.json')['rubber_elements']
    model, coarse_receipt, coarse_files = checked_source(coarse, scale, run.DT, coarse_elements, material)
    reference, fine_receipt, fine_files = checked_source(fine, scale, FINE_STEP_S, FINE_ELEMENTS, material)
    material_mapping = validate_pair(model, reference, coarse_receipt, fine_receipt)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source.json'
    oracle.write_json(source, dict(
        case=run.CASE, split=split, drive_scale=scale, coarse=coarse_files, fine=fine_files,
        material_mapping=material_mapping,
        implementation={path.name: labels.fingerprint(path) for path in (
            Path(__file__), Path(labels.__file__), Path(probe.__file__), Path(oracle.__file__))},
    ))

    clock = np.arange(labels.COUNT + 1) * run.DT
    with labels.bind(coarse, fine):
        print(f'{scale}: calibrating candidate XY/ZZ impulse and time level', flush=True)
        calibration = probe.calibrate(output, model)
        impulse_errors = (calibration['predicted_pulse_impulse_relative_errors']
                          + calibration['inverse_impulse_relative_errors'])
        if (calibration['load_clock_offset_steps'] != -1 or calibration['actual_dt_s'] != run.DT
                or not np.isfinite(impulse_errors).all() or max(impulse_errors) > 2.e-3):
            raise RuntimeError('Candidate impulse calibration does not support the archived inverse convention')

        print(f'{scale}: projecting the condition-matched F3 reference', flush=True)
        read_history = run.native.history
        with patch.object(run.native, 'history', lambda path: read_history(path, preload=True)):
            target, projection = oracle.source_target(model, clock)
        np.save(output / 'projected_target.npy', target, allow_pickle=False)
        oracle.write_json(output / 'contact_projection.json', projection)

        print(f'{scale}: running native inverse', flush=True)
        inverse = output / 'inverse'
        timing = probe.solve(inverse, model, control='IMPDISP', clock=clock, values=target,
                             end=clock[-1], timeout=3600)
        rubber, moment, audit = labels.load_inverse(inverse, model, target, probe.inertia())
        oracle.write_json(output / 'native_inverse.json', dict(timing=timing, audit=audit))
        nominal = labels.recover(rubber, moment, labels.PERIOD)
        loads = labels.recover(rubber, moment, 1)
        del rubber, moment

        print(f'{scale}: independently replaying the recovered native knots', flush=True)
        oracle.replay(model, 'full', output, run.RUN_END, loads, target)

    proof = output / 'corrected_stock'
    comparison = labels.load_json(proof / 'comparison.json')
    reference_events = comparison['events']['F3']
    if any(reference_events[key] is None for key in ('forward_flank_engagement_s', 'reverse_flank_dominance_s')):
        raise RuntimeError('Fine reference does not cover both contact events')
    np.save(output / 'nominal_2us.npy', nominal, allow_pickle=False)
    columns = [dict(node_id=node + 1, axis=axis, unit='N m' if axis == 'ZZ' else 'N')
               for node, axis in probe.dofs(model)[2]]
    receipt = dict(
        schema='ejs01-campaign-verified-labels-v1', status='verified_training_labels',
        case=run.CASE, split=split, drive_scale=scale, source=labels.fingerprint(source),
        coarse_dt_s=run.DT, fine_dt_s=FINE_STEP_S, physical_horizon_s=run.SCORE_END,
        calibration=labels.fingerprint(output / 'calibration.json'), calibrated_offset_cycles=-1,
        projected_target=labels.fingerprint(output / 'projected_target.npy'),
        inverse_audit=audit, inverse_history=labels.fingerprint(inverse / HISTORY),
        independent_native_replay={
            'force_period_s': run.DT,
            **{name: labels.fingerprint(proof / name) for name in (
                'receipt.json', 'applied_receipt.json', 'target_replay_check.json', 'comparison.json')},
        },
        nominal=labels.fingerprint(output / 'nominal_2us.npy'), nominal_shape=list(nominal.shape),
        nominal_start_s=0., nominal_period_s=labels.PERIOD * run.DT, nominal_columns=columns,
        nominal_definition='Interval mean of native calibrated CLOAD knots. The final row represents one native knot.',
        phase_summary={'command_phase_time_s': run.PHASES.tolist(), 'fine_events': reference_events},
    )
    pending = output / '.receipt.json.tmp'
    oracle.write_json(pending, receipt)
    pending.replace(output / 'receipt.json')
    print(f'{scale}: verified {nominal.shape} training labels in {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coarse', type=Path, required=True)
    parser.add_argument('--fine', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale', type=float, required=True)
    args = parser.parse_args()
    generate(args.coarse, args.fine, args.output, args.scale)


if __name__ == '__main__':
    main()
