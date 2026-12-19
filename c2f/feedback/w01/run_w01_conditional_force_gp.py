"""Run a paired W01 conditional-force comparison with the frozen native engine."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
from tempfile import TemporaryDirectory

from run_force_cadence import stage_cadence
from run_gp_reference_baseline import verify_model
import run_reference_feedback as replay
import run_w01_autonomous_gp as native
import run_w01_speed_holdouts as holdouts
import run_w01_speed_transfer as transfer


LANES = ('direct_intercept', 'explicit_reference')
TRAINING = (1.90, 1.95, 2.00)


def run_lane(repo, output, name, engine, cpu, source, nominal, feedback, archived):
    cells = native.CELLS
    settings = replay.ReplaySettings(end_s=native.END_S, start_cycle=0, stop_cycle=cells,
                                     step=native.STEP, pulse_cycle=0, pulse_dv=0.)
    with TemporaryDirectory(prefix=f'w01_{name}_models_') as directory:
        local_affine = Path(directory) / 'w01_gp_model.bin'
        shutil.copyfile(feedback['path'], local_affine)
        info = verify_model(local_affine, cells)
        same = ('frames', 'update_s', 'beta_position_s_inv2', 'beta_velocity_s_inv')
        if info['sha256'] != feedback['sha256'] or any(info[key] != archived[key] for key in same):
            raise ValueError(f'Archived gain, update clock or frozen model mismatch in {name}')
        info['path'] = feedback['path']

        def stage(scratch):
            (scratch/'w01_autonomous_gp.on').touch()
            (scratch/'w01_nominal_gp.bin').symlink_to(nominal['path'])
            (scratch/'w01_gp_model.bin').symlink_to(local_affine)
            return stage_cadence(scratch, 'hold', native.FEEDBACK_STEPS, cells)

        state = replay.run_case(repo, output, name, engine, cpu, source, None, None, native.ZERO_PD,
                                settings=settings, nominal_force_sha256=None, target_sha256=None,
                                stage_extra=stage)
    folder = output / name
    audit_path = folder / 'w01_native_force_audit.json'
    audit = native.read_json(audit_path) if audit_path.is_file() else {}
    applied = audit.get('applied_cells', 0)
    correct_mode = audit.get('nominal_source') == 'gp_prediction' and audit.get('state_feedback_model') is True
    audited = correct_mode and audit.get('mapping_and_mass_checked') and audit.get('all_native_components_checked')
    state.update(applied_force_cells=applied,
                 completed_planned_force_cells=bool(state['normal_termination'] and applied == cells and audited),
                 nominal_model_sha256=nominal['sha256'], feedback_model_sha256=info['sha256'],
                 native_model_mode_audited=correct_mode, true_force_or_f2_target_staged=False)
    replay.write_status(folder/'status.json', state)
    return info, state


def solve(args):
    speed = holdouts.CASES[args.case]
    scope = native.read_json(args.output/'shared_fit.json')
    if tuple(scope['training_speeds_m_s']) != TRAINING:
        raise ValueError('Expected the frozen three-speed common GP')
    case = args.output / args.case
    baseline = native.read_json(args.holdout_root/f'{args.case}_rollout/status.json')
    receipt_path = case/'models/fit_receipt.json'
    receipt = native.read_json(receipt_path)
    if receipt['heldout_speed_m_s'] != speed or baseline['heldout_speed_m_s'] != speed:
        raise ValueError('Held-out speed does not match the frozen model and reference')
    cpus = (args.cpu_direct, args.cpu_explicit)
    if len(set(cpus)) != len(cpus) or any(cpu not in os.sched_getaffinity(0) for cpu in cpus):
        raise ValueError('Both W01 lanes need different usable CPUs')
    nominal = native.nominal_model_info(case/'models/w01_nominal_gp.bin')
    if nominal['sha256'] != baseline['nominal_model']['sha256'] or nominal['sha256'] != receipt['nominal_model']['sha256']:
        raise ValueError('Frozen carrier differs across the two W01 protocols')
    engine = args.engine.resolve()
    engine_sha = replay.sha256(engine)
    if engine_sha != baseline['engine']['sha256']:
        raise ValueError('Frozen W01 engine changed')
    source = args.holdout_root / args.case / 'coarse_raw'
    if source.resolve() != Path(baseline['coarse_source']).resolve():
        raise ValueError('Frozen W01 coarse restart path changed')
    output = case / 'rollout'
    output.mkdir(exist_ok=False)
    state = dict(phase='running_pair', heldout_speed_m_s=speed, training_speeds_m_s=list(TRAINING),
                 native_step_s=native.STEP, planned_cycles=native.CELLS, coarse_source=str(source),
                 nominal_model=nominal, engine={'path': str(engine), 'sha256': engine_sha},
                 fit_receipt_sha256=replay.sha256(receipt_path), pulse=dict(cycle=0, time_ms=None, dv_m_s=0.))
    status = output / 'status.json'
    replay.write_status(status, state)
    print(f'{args.case}: staging both affine input files and starting native lanes', flush=True)
    try:
        with ThreadPoolExecutor(max_workers=len(LANES)) as pool:
            futures = {}
            for name, cpu in zip(LANES, cpus):
                learned = dict(receipt['members'][name], path=str(case/'models'/f'{name}.bin'))
                futures[name] = pool.submit(run_lane, args.repo, output, name, engine, cpu, source,
                                            nominal, learned, baseline['feedback_model'])
            result = {name: future.result() for name, future in futures.items()}
        state.update(phase='processes_exited', reference_lanes={name: pair[0] for name, pair in result.items()},
                     runs={name: pair[1] for name, pair in result.items()})
    except Exception as error:
        state.update(phase='launcher_failed', error=repr(error))
        raise
    finally:
        replay.write_status(status, state)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=replay.SOURCE_REPO)
    parser.add_argument('--holdout-root', type=Path, default=holdouts.KERNEL_OUTPUT)
    parser.add_argument('--engine', type=Path, default=transfer.ENGINE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=holdouts.CASES, required=True)
    parser.add_argument('--cpu-direct', type=int, required=True)
    parser.add_argument('--cpu-explicit', type=int, required=True)
    solve(parser.parse_args())


if __name__ == '__main__':
    main()
