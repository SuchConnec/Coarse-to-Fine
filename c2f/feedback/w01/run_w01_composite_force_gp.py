"""Replay one frozen W01 composite-force GP with the archived native engine."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

from run_gp_reference_baseline import verify_model
import run_reference_feedback as replay
import run_w01_autonomous_gp as native
import run_w01_speed_holdouts as holdouts
import run_w01_speed_transfer as transfer


LANE = 'composite_gp'


def observer_extent(output):
    """Audit the native observer extent without opening the held-out fine solution."""
    folder = output / LANE
    path = folder / 'selected_states.bin'
    observed = None
    if path.is_file():
        nodes = native.read_json(folder / 'geometry.json')['selected_nodes']
        frames, remainder = divmod(path.stat().st_size, 8 * (1 + 4 * len(nodes)))
        if remainder or frames > native.CELLS // native.FEEDBACK_STEPS:
            raise ValueError('Composite native observer file has the wrong layout or clock length')
        observed = {'frames': frames}
    return {'runs': {LANE: {'observed': observed}}, 'matched_frames': 0}


def solve(args):
    case = args.case
    speed = holdouts.CASES[case]
    root = args.output / case
    output = root / 'rollout'
    model = root / 'native_models'
    receipt_path = model / 'fit_receipt.json'
    receipt = native.read_json(receipt_path)
    baseline = native.read_json(args.holdout_root / f'{case}_rollout' / 'status.json')
    if (baseline['phase'] != 'processes_exited' or baseline['heldout_speed_m_s'] != speed
            or receipt['prediction_speed_m_s'] != speed
            or tuple(row['speed_m_s'] for row in receipt['training']) != transfer.TRAIN_SPEEDS):
        raise ValueError(f'{case} does not match the frozen training and holdout split')

    nominal = native.nominal_model_info(model / 'w01_nominal_gp.bin')
    affine = verify_model(model / 'w01_gp_model.bin', native.CELLS)
    previous = baseline['feedback_model']
    if (nominal['sha256'] != baseline['nominal_model']['sha256']
            or nominal['sha256'] != receipt['models']['nominal']['sha256']
            or affine['sha256'] != receipt['models']['feedback']['sha256']
            or any(affine[key] != previous[key] for key in
                   ('frames', 'update_s', 'beta_position_s_inv2', 'beta_velocity_s_inv'))):
        raise ValueError(f'{case} changed the frozen carrier, gains or 1 µs feedback clock')

    engine = args.engine.resolve()
    if (replay.sha256(engine) != baseline['engine']['sha256']
            or replay.sha256(engine) != native.read_json(engine.with_name('build_receipt.json'))['engine_sha256']):
        raise ValueError('The requested engine differs from the archived two-point comparison')
    source = args.holdout_root / case / 'coarse_raw'
    if source.resolve() != Path(baseline['coarse_source']).resolve():
        raise ValueError(f'{case} does not use the archived coarse restart')
    hashes = {name: replay.sha256(source / name) for name in replay.CORE}
    native_source, _ = native.replay_sources(args.repo)
    source_hash = replay.sha256(Path(__file__))
    state = {'candidate_name': LANE, 'training_speeds_m_s': list(transfer.TRAIN_SPEEDS),
             'heldout_speed_m_s': speed, 'coarse_source': str(source), 'coarse_input_sha256': hashes,
             'native_step_s': native.STEP, 'planned_cycles': native.CELLS,
             'nominal_model': nominal, 'feedback_model': affine,
             'fit_receipt_sha256': replay.sha256(receipt_path), 'launcher_sha256': source_hash,
             'pulse': {'cycle': 0, 'time_ms': None, 'dv_m_s': 0.0}}
    pair = Namespace(repo=args.repo, cpu=args.cpu, output=output, pulse_dv=0.0,
                     nominal_model=Path(nominal['path']))
    print(f'{case}: starting one 90 ms composite-force native replay on CPU {args.cpu}', flush=True)
    native.solve_pair(pair, state, native_source, source, lambda: observer_extent(output),
                      engine=engine, reference_lanes={LANE: affine})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=replay.SOURCE_REPO)
    parser.add_argument('--holdout-root', type=Path, default=holdouts.KERNEL_OUTPUT)
    parser.add_argument('--engine', type=Path, default=transfer.ENGINE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', required=True, choices=holdouts.CASES)
    parser.add_argument('--cpu', type=int, required=True)
    args = parser.parse_args()
    solve(args)


if __name__ == '__main__':
    main()
