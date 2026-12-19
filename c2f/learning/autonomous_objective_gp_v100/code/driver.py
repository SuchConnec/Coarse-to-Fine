"""Two finite-difference Gauss-Newton updates using actual autonomous FEM."""
from experiment import *
import traceback
import subprocess
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits
import learning
import rollout


def objective(evaluation, tag, theta, plan):
    learning.save(tag, theta)
    if not learning.force_score(theta)['passed']:
        return None
    state = rollout.dynamic_residual(evaluation, tag, plan)
    residual = np.r_[learning.force_residual(theta), state]
    value = dict(tag=tag, theta=np.asarray(theta).tolist(), loss=float(residual @ residual),
        force_loss=float(np.linalg.norm(learning.force_residual(theta))**2),
        dynamic_loss=float(state @ state))
    write(ROOT / 'training' / (tag+'_objective.json'), value)
    return residual


def train(evaluation):
    began = time.perf_counter()
    theta = learning.initialize()
    module('v100_checks', ROOT / 'code/checks.py').algebra_checks()
    rollout.parity(evaluation)
    plan = rollout.window_plan()
    current_tag = 'force_only'
    current = objective(evaluation, current_tag, theta, plan)
    if current is None:
        raise ValueError('Force-only control fails original training-force tolerance')
    initial_loss, initial_dynamic = float(current @ current), float(current[5:] @ current[5:])
    factor = load(ROOT / 'training/algebra.npz')['factor']
    steps = []
    for iteration in range(MAX_ITERATIONS):
        status('finite_difference_training', iteration=iteration+1, maximum=MAX_ITERATIONS,
            current_loss=float(current @ current), source='actual autonomous OpenRadioss')
        jacobian = []
        for j in range(DIM):
            direction = np.eye(DIM)[j]*FD_STEP
            plus = objective(evaluation, f'it{iteration}_p{j}', theta+direction, plan)
            minus = objective(evaluation, f'it{iteration}_m{j}', theta-direction, plan)
            if plus is None or minus is None:
                raise ValueError('Finite-difference probe exceeds unchanged force-fit gate')
            jacobian.append((plus-minus)/(2*FD_STEP))
        jacobian = np.column_stack(jacobian)
        np.testing.assert_allclose(jacobian[:5], factor[:, 1:], atol=1e-10, rtol=1e-8)
        lower = np.maximum(-TRUST, -BOUND-theta)
        upper = np.minimum(TRUST, BOUND-theta)
        # A small trust-region damping is fixed before seeing any DEV result.
        fit = lsq_linear(np.vstack((jacobian, np.eye(DIM))),
            np.r_[-current, np.zeros(DIM)], bounds=(lower, upper), tol=1e-10)
        delta = fit.x
        write(ROOT / 'training' / f'iteration{iteration}_sensitivity.json', dict(
            jacobian_column_norms=np.linalg.norm(jacobian, axis=0).tolist(),
            step=delta.tolist(), central_difference_step=FD_STEP,
            approximate_gradient=(2*jacobian.T @ current).tolist(),
            differentiation='finite differences of real FEM, not reverse-mode autodiff',
            predicted_loss=float(np.linalg.norm(current+jacobian @ delta)**2)))
        accepted = False
        for fraction in (1., .5):
            tag = f'it{iteration}_step{int(fraction*100)}'
            candidate_theta = theta+fraction*delta
            candidate = objective(evaluation, tag, candidate_theta, plan)
            loss = float(candidate @ candidate) if candidate is not None else None
            row = dict(iteration=iteration+1, candidate=tag, fraction=fraction, loss=loss,
                previous_loss=float(current @ current), accepted=False)
            if candidate is not None and loss < .99*float(current @ current):
                row['accepted'] = True
                theta, current, current_tag = candidate_theta, candidate, tag
                accepted = True
            steps.append(row)
            write(ROOT / 'training/updates.json', steps)
            if accepted:
                break
        if not accepted:
            break
    learning.save('force_qv', theta)
    result = dict(final_theta=theta.tolist(), checkpoint=current_tag,
        initial_loss=initial_loss, final_loss=float(current @ current),
        initial_dynamic_loss=initial_dynamic, final_dynamic_loss=float(current[5:] @ current[5:]),
        accepted_updates=sum(r['accepted'] for r in steps),
        fitting_wall_s=time.perf_counter()-began,
        force_fit=learning.force_score(theta),
        training_solver_calls=len(read(ROOT / 'training/native_calls.json')),
        eligible=bool(current_tag != 'force_only' and float(current[5:] @ current[5:]) < .99*initial_dynamic))
    write(ROOT / 'training/result.json', result)
    return result


def report():
    lines = ['# v100: True FEM Short-Window Objective', '',
        'Baseline remains v93. No contact, geometry, normalization, label or input changes.',
        'Original circle GP is fine-tuned in four shared output coefficient directions.',
        'Every rollout starts at t=0 with physical initial conditions; no mid-trajectory state reset.',
        '6/24/48 us are observation horizons, not native FEM step sizes.',
        'This is finite-difference optimization of actual FEM, not a differentiable OpenRadioss engine.',
        'Historical held-out cases are reused regression/generalization evidence, not fresh blind tests.', '',
        '| Model | Case | Mode | q RMS mm | v RMS m/s | Final q mm | Original gate |',
        '|---|---|---|---:|---:|---:|---|']
    for p in sorted((ROOT / 'fem').glob('*/*/neural_2394us/summary.json')):
        r = read(p); e = r['error']
        lines.append(f"| {p.parents[2].name} | {r['case']} | {'reference-history table' if r.get('diagnostic_only') else 'autonomous'} | {e['q_rms_mm']:.6g} | {e['v_rms_m_s']:.6g} | {e['last_q_rms_mm']:.6g} | {r['passed']} |")
    for path in ('training/result.json', 'selection.json', 'generalization.json', 'outcome.json', 'failure.json'):
        if (ROOT / path).exists():
            lines += ['', path+':', '```json', json.dumps(read(ROOT / path), ensure_ascii=False, indent=2), '```']
    (ROOT / 'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    history = ROOT / 'training/updates.json'
    if history.exists():
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        values = read(history)
        fig, ax = plt.subplots(figsize=(6,3.3))
        valid = [r for r in values if r['loss'] is not None]
        ax.plot(range(1,len(valid)+1), [r['loss'] for r in valid], 'o-')
        ax.set(xlabel='Bounded trial', ylabel='TRAIN force + FEM state loss')
        ax.grid(alpha=.2); fig.tight_layout()
        fig.savefig(ROOT / 'training/loss.png', dpi=150); plt.close(fig)


def finish(reason, began, **kw):
    verify_sources()
    write(ROOT / 'outcome.json', dict(completed=True, reason=reason, baseline_replaced=False,
        elapsed_s=time.perf_counter()-began, **kw))
    report(); status('complete', reason=reason, baseline_replaced=False)


def run():
    began = time.perf_counter()
    try:
        status('preflight'); verify_sources(); old.verify()
        check = subprocess.run(['wsl.exe', '-d', 'Ubuntu', '--', '/bin/true'], capture_output=True, timeout=45)
        if check.returncode:
            raise RuntimeError('WSL unavailable: '+repr(check.stdout+check.stderr))
        evaluation = evaluator()
        fit = train(evaluation); report()
        if not fit['eligible']:
            finish('Finite coefficient updates did not reduce autonomous TRAIN loss enough; do not spend on DEV/TEST', began,
                improved_candidate=False, limitation='Only this four-direction update space was tested')
            return
        comparison = module('v100_original_v95_gates', PHASE / 'code/driver.py')
        trials = {}
        for tag in TAGS:
            rows = {}
            for name in old.DEV:
                learning.table(tag, name)
                result = {}
                for teacher in (True, False):
                    for end in (.000240, .002394):
                        value = rollout.run(evaluation, name, tag, end, teacher=teacher)
                    result['teacher' if teacher else 'autonomous'] = value
                rows[name] = comparison.compare(tag, name, result['autonomous'], result['teacher'])
                report()
            trials[tag] = dict(cases=rows, original_improvement_gate=comparison.improvement(rows))
            write(ROOT / 'development.json', trials)
        joint, control = trials['force_qv'], trials['force_only']
        j12, c12 = [r['cases']['E015']['autonomous']['error'] for r in (joint, control)]
        beats_control = j12['v_rms_m_s'] <= .9*c12['v_rms_m_s'] and j12['q_rms_mm'] <= c12['q_rms_mm']
        selected = bool(joint['original_improvement_gate']['eligible'] and beats_control)
        write(ROOT / 'selection.json', dict(selected='force_qv' if selected else None,
            original_paired_gate=joint['original_improvement_gate'], beats_force_only=beats_control,
            selection='DEV only; no TEST-driven iteration'))
        if not selected:
            finish('Joint objective failed unchanged DEV or matched force-only comparison; stop', began, improved_candidate=False)
            return
        regressions = []
        for name in old.ANCHORS+old.ECC_TRAIN+old.TEST:
            for end in (.000240, .002394):
                value = rollout.run(evaluation, name, 'force_qv', end)
            prior = read(SOURCE / 'fem/candidate' / name / 'neural_2394us/summary.json')
            row = dict(case=name, role='reused_heldout' if name in old.TEST else 'training_regression',
                passed=value['passed'], error=value['error'], baseline=prior['error'], server=value['server'])
            regressions.append(row)
            write(ROOT / 'regression.json', regressions); report()
            if not value['passed']:
                finish('Original regression gate failed: '+name, began, improved_candidate=False)
                return
        tests = [r for r in regressions if r['role']=='reused_heldout']
        ratios = {key:float(np.mean([r['error'][key] for r in tests])/np.mean([r['baseline'][key] for r in tests]))
            for key in ('q_rms_mm', 'v_rms_m_s')}
        no_regression = all(r['error'][k] <= 1.1*r['baseline'][k] for r in tests
            for k in ('q_rms_mm','v_rms_m_s','last_q_rms_mm'))
        improved = no_regression and all(v <= .95 for v in ratios.values())
        write(ROOT / 'generalization.json', dict(aggregate_ratios_to_v93=ratios,
            every_case_within_ten_percent=no_regression, aggregate_both_improve_five_percent=improved,
            fresh_independent_tests=0, scope='offset interpolation; no new shapes or repeated collisions'))
        finish('Finite experiment completed; retain evidence without replacing v93', began,
            improved_candidate=bool(improved), DEV_passed=True)
    except Exception:
        write(ROOT / 'failure.json', dict(error=traceback.format_exc(), auto_retries=0,
            elapsed_s=time.perf_counter()-began, baseline_replaced=False))
        report()
        write(ROOT / 'state/status.json', dict(stage='failed', updated=time.time(), pid=os.getpid()))
        raise


if __name__ == '__main__':
    with threadpool_limits(4):
        run()
