"""Actual OpenRadioss rollouts; targets enter losses only, never solver states."""
from experiment import *
import learning


def run(evaluation, name, tag, end, teacher=False, training=False):
    learning.verify_model(tag)
    variant = tag+'_teacher' if teacher else tag
    folder = ROOT / 'fem' / variant / name / f'neural_{round(end*1e6)}us'
    receipt = folder / 'summary.json'
    if training and not receipt.exists():
        ledger = ROOT / 'training/native_calls.json'
        calls = read(ledger) if ledger.exists() else []
        if len(calls) >= MAX_TRAIN_RUNS:
            raise RuntimeError('Finite training solver-call budget exhausted')
        calls.append(dict(case=name, tag=tag, end_s=end, started=time.time()))
        write(ledger, calls)
    config = folder / 'nn_config.json'
    if not config.exists():
        write(config, dict(case=name, mode='neural', end_s=end, output=str(folder),
            port=evaluation.port(), interval_count=399,
            variant='teacher_history' if teacher else tag, candidate=tag,
            model_root=str(learning.model_root(tag))))
    status('training_FEM' if training else 'validation_FEM', case=name, candidate=tag,
        end_us=round(end*1e6), teacher_history=teacher)
    result = evaluation.fem(name, end, variant=variant, required=False)
    if teacher:
        result.update(autonomous_gp=False, deployable=False, diagnostic_only=True,
            reference_used_to_build_force_table=True)
        write(receipt, result)
    if not all(result['checks'][k] for k in ('finite', 'penetration', 'reduced_residual', 'face_scope', 'mass')):
        raise RuntimeError('Numerical safety failure: '+str(folder))
    return result


def window_plan():
    plan = {}
    for name in DYNAMIC_TRAIN:
        if name not in old.TRAIN or name in old.DEV+old.TEST:
            raise ValueError('Dynamic optimization split leak')
        meta = read(physical_dir(name, 120) / 'metrics.json')
        start, sep = meta['contact_start_s'], meta['separation_s']
        centers = [start+fraction*(sep-start) for fraction in (.25, .5, .75)]
        centers += [sep, sep+192e-6]
        begins = np.round(np.asarray(centers)/TAU)*TAU
        queries = (begins[:, None]+np.array([6., 24., 48.])[None, :]*1e-6).ravel()
        end = float(np.ceil((queries.max()+2e-6)/TAU)*TAU)
        if end > .002394:
            raise ValueError('Training horizon exceeds existing reference coverage')
        plan[name] = dict(begins_s=begins.tolist(), horizons_us=[6,24,48],
            queries_s=queries.tolist(), solver_end_s=end,
            initial_state='physical initial state at t=0', resets=0)
    write(ROOT / 'training/windows.json', plan)
    return plan


def dynamic_residual(evaluation, tag, plan):
    residuals, evidence = [], []
    for name, window in plan.items():
        run(evaluation, name, tag, window['solver_end_s'], training=True)
        folder = ROOT / 'fem' / tag / name / f"neural_{round(window['solver_end_s']*1e6)}us"
        actual = load(folder / 'trajectory.npz')
        target = load(physical_dir(name, 120) / 'trajectory.npz')
        times = np.asarray(window['queries_s'])
        if times.max() > min(actual['times'][-1], target['times'][-1])+1e-12:
            raise ValueError('Short-window target/state coverage is incomplete')
        values = {}
        for key, scale in (('d', Q_SCALE), ('v', V_SCALE)):
            diff = old.base.r74.interp(actual['times'], actual[key], times)-old.base.r74.interp(target['times'], target[key], times)
            # Mean squared nodal vector error, equally weighted by case and horizon.
            residuals.append((diff/scale/np.sqrt(len(plan)*len(times)*98)).ravel())
            values[key] = float(np.sqrt(np.mean(np.sum(diff*diff, axis=-1))))
        evidence.append(dict(case=name, q_rms_mm=values['d']*1e3, v_rms_m_s=values['v']))
    vector = np.concatenate(residuals)
    write(ROOT / 'training' / (tag+'_rollout_loss.json'), dict(cases=evidence,
        dynamic_loss=float(vector @ vector), targets_in_solver=False,
        history_source='candidate autonomous FEM at every step', restarted_midtrajectory=False))
    return vector


def parity(evaluation):
    name = 'T010'
    result = run(evaluation, name, 'zero', .000240)
    actual = load(ROOT / 'fem/zero' / name / 'neural_240us/trajectory.npz')
    prior = load(SOURCE / 'fem/candidate' / name / 'neural_2394us/trajectory.npz')
    error = old.base.errors(actual, prior, actual['times'])
    passed = error['q_rms_mm'] <= 1e-7 and error['v_rms_m_s'] <= 1e-6
    write(ROOT / 'tests/FEM_zero_parity.json', dict(passed=passed, errors=error,
        candidate=result['variant'], input_force_and_contact_unchanged=True))
    if not passed:
        raise ValueError('Zero-parameter adapter does not reproduce frozen v93 FEM')
