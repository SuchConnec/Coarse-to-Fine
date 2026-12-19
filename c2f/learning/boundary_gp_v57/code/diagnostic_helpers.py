"""Same-grid dynamics, impulse accounting and matched autonomous runtime audit."""
from __future__ import annotations

import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import audit_helpers as a
import run as experiment
from online import interval_average

ROOT, BASE, p = experiment.ROOT, experiment.BASE, experiment.p
OUT = ROOT / 'diagnostics'


def velocity_parts(dv, x, masks):
    translation, rotation = np.zeros_like(dv), np.zeros_like(dv)
    for body in (0, 1):
        sl = slice(body * 49, (body + 1) * 49)
        r = x[:, sl] - x[:, sl].mean(axis=1, keepdims=True)
        tangent = np.stack([-r[..., 1], r[..., 0]], axis=-1)
        translation[:, sl] = dv[:, sl].mean(axis=1, keepdims=True)
        omega = np.sum(tangent * (dv[:, sl] - translation[:, sl]), axis=(1, 2)) / np.sum(r * r, axis=(1, 2))
        rotation[:, sl] = omega[:, None, None] * tangent
    components = {'translation': translation, 'rotation': rotation,
        'internal_residual': dv - translation - rotation}
    result = {}
    for phase, mask in masks.items():
        if not mask.any():
            raise ValueError('Empty phase: ' + phase)
        sse = {key: float(np.sum(value[mask] ** 2)) for key, value in components.items()}
        total = float(np.sum(dv[mask] ** 2))
        np.testing.assert_allclose(sum(sse.values()), total, atol=1e-15, rtol=1e-12)
        result[phase] = dict(v_rms_m_s=a.rms(dv[mask]),
            component_rms_m_s={key: a.rms(value[mask]) for key, value in components.items()},
            geometric_SSE_fraction={key: value / total if total else 0. for key, value in sse.items()})
    return result


def numerical_tests():
    xx, yy = np.meshgrid(np.arange(7), np.arange(7))
    nodes = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    geometry = np.tile(np.vstack([nodes, nodes + [10., 0.]]), (3, 1, 1))
    mask = {'all': np.ones(3, bool)}
    shift = np.ones_like(geometry) * [2., -3.]
    parts = velocity_parts(shift, geometry, mask)['all']['component_rms_m_s']
    np.testing.assert_allclose(parts['translation'], np.sqrt(13.))
    np.testing.assert_allclose([parts['rotation'], parts['internal_residual']], 0., atol=1e-14)
    rotation = np.empty_like(geometry)
    for body in (0, 1):
        sl = slice(body * 49, (body + 1) * 49)
        r = geometry[:, sl] - geometry[:, sl].mean(axis=1, keepdims=True)
        rotation[:, sl] = .2 * np.stack([-r[..., 1], r[..., 0]], axis=-1)
    parts = velocity_parts(rotation, geometry, mask)['all']['component_rms_m_s']
    np.testing.assert_allclose([parts['translation'], parts['internal_residual']], 0., atol=1e-14)
    zero = velocity_parts(np.zeros_like(geometry), geometry, mask)
    assert all(np.isfinite(list(zero['all']['geometric_SSE_fraction'].values())))
    times = np.array([0., .2, .7, 1.])
    force = np.tile([2., -3.], (4, 1))
    impulse, displacement = a.integrals(times, force, times, linear=False)
    np.testing.assert_allclose(impulse, times[:, None] * force)
    np.testing.assert_allclose(displacement, .5 * times[:, None] ** 2 * force)
    vals = np.array([np.full((98, 2), 2.), np.full((98, 2), 4.)])
    np.testing.assert_allclose(interval_average(vals, 6e-6, 2e-7, 2e-7)[0], 3.)
    np.testing.assert_allclose(interval_average(vals[:1], 6e-6, 2e-7, 2e-7)[0], 2.)
    return dict(passed=True, translation_rotation_zero_fixtures=True,
        constant_force_impulse_fixture=True, boundary_prefix_force_fixture=True)


def transport_audit(folder):
    server = a.read(folder / 'server_status.json')
    assert server['status'] == 'complete' and server['no_target_state_input'] and server['no_state_reset']
    assert server['no_force_clipping']
    data = a.load(folder / 'online_history.npz', ['steps', 'query_times', 'predicted_force', 'applied_force'])
    max_error = 0.
    for step, force in zip(data['steps'], data['applied_force']):
        _, t, dt1, dt2 = step
        count = int(np.searchsorted(data['query_times'], t, side='right'))
        assert count > 0
        expected, _ = interval_average(data['predicted_force'][:count], t, dt1, dt2)
        np.testing.assert_allclose(force, expected, atol=1e-9, rtol=0)
        max_error = max(max_error, float(np.max(np.abs(force - expected))))
    assert len(data['predicted_force']) == 316
    durations = .5 * (data['steps'][:, 2] + data['steps'][:, 3])
    update_impulse = np.einsum('t,tnc->nc', durations, data['applied_force'])
    return dict(passed=True, max_applied_force_error_N=max_error,
        steps=len(data['steps']), force_updates=316, available_prefix_only=True,
        summed_velocity_update_cell_correction_impulse_N_s=[update_impulse[:49].sum(axis=0), update_impulse[49:].sum(axis=0)]), data


def case_metrics(cid):
    case = p.base.dataset_for(cid) / 'cases' / cid
    fine = a.load(case / 'reference_n120_projected/projected_trajectory.npz', ['times', 'x', 'v'])
    quality = a.read(case / 'quality.json')
    folders = {'raw': case / 'replay/baseline', 'true_label': case / 'replay/corrected',
        'exact24_saved': BASE / 'fem/local24' / cid / '1896us/neural',
        'exact24': ROOT / 'fem/exact24' / cid / '1896us/neural',
        's4096': ROOT / 'fem/s4096' / cid / '1896us/neural'}
    trajectories = {key: a.load(folder / 'trajectory.npz', ['times', 'external', 'x', 'v']) for key, folder in folders.items()}
    end = min(fine['times'][-1], *(tr['times'][-1] for tr in trajectories.values()))
    times = np.arange(0, end + 1e-14, 2e-6)
    if len(times) != 948:
        raise AssertionError('Full common 948-frame horizon not covered')
    tx, tv = a.interp(fine['times'], fine['x'], times), a.interp(fine['times'], fine['v'], times)
    contacts = {key: a.contact_csv(folder) for key, folder in folders.items()}
    onset, release = [quality['contact'][key] for key in ('contact_start_s', 'contact_end_s')]
    anchor = float(np.ceil(max(release, *(c[2]['last_s'] or 0. for c in contacts.values())) / 6e-6) * 6e-6)
    masks = {'all': np.ones(len(times), bool), 'approach': times < onset,
        'contact': (times >= onset) & (times <= release), 'free': times > release, 'common_free': times >= anchor}
    rows, series, coordinates = {}, {}, {}
    for key, tr in trajectories.items():
        np.testing.assert_array_equal(tr['external'], np.arange(1, 99))
        np.testing.assert_allclose(tr['x'][0], fine['x'][0], atol=1e-9, rtol=0)
        x, v = a.interp(tr['times'], tr['x'], times), a.interp(tr['times'], tr['v'], times)
        dx, dv = x - tx, v - tv
        rows[key] = dict(phases={phase: dict(frames=int(mask.sum()), q_rms_mm=a.rms(dx[mask]) * 1000,
            v_rms_m_s=a.rms(dv[mask]), body_q_rms_mm=[a.rms(dx[mask, b * 49:(b + 1) * 49]) * 1000 for b in (0, 1)],
            body_v_rms_m_s=[a.rms(dv[mask, b * 49:(b + 1) * 49]) for b in (0, 1)]) for phase, mask in masks.items()},
            velocity_components=velocity_parts(dv, tx, masks), final_q_mm=a.rms(dx[-1]) * 1000,
            final_v_m_s=a.rms(dv[-1]), contact=contacts[key][2])
        series[key] = dict(q=np.sqrt(np.mean(np.sum(dx * dx, axis=-1), axis=1)) * 1000,
            v=np.sqrt(np.mean(np.sum(dv * dv, axis=-1), axis=1)))
        coordinates[key] = (x, v)
        if key in ('exact24_saved', 'exact24', 's4096'):
            expected = a.read(folders[key].parent / 'summary.json')['result']['error']
            np.testing.assert_allclose(rows[key]['phases']['all']['q_rms_mm'], expected['position_rms_mm'], atol=1e-10, rtol=0)
            np.testing.assert_allclose(rows[key]['phases']['all']['v_rms_m_s'], expected['velocity_rms_m_s'], atol=1e-10, rtol=0)

    labels = a.load(p.base.dataset_for(cid) / 'processed' / (cid + '.npz'), ['correction_force', 'label_starts', 'nodal_mass'])
    force_times = np.r_[labels['label_starts'], 316 * 6e-6]
    body_mass = np.array([labels['nodal_mass'][b * 49:(b + 1) * 49].sum() for b in (0, 1)])
    cc, cf, _ = contacts['true_label']
    truth_contact_j = a.integrals(cc['time_s'], cf, times)[0]
    impulse_rows, transport, impulse_series = {}, {}, {}
    for key in ('exact24', 's4096'):
        transport[key], online = transport_audit(folders[key])
        np.testing.assert_allclose(online['query_times'], labels['label_starts'], atol=3e-13, rtol=0)
        diff = online['predicted_force'] - labels['correction_force']
        net = a.body_sum(diff)
        correction_j = a.integrals(force_times, np.concatenate([net, net[-1:]]), times, linear=False)[0]
        cc, cf, _ = contacts[key]
        contact_j = a.integrals(cc['time_s'], cf, times)[0] - truth_contact_j
        com_v_difference = a.center(coordinates[key][1] - coordinates['true_label'][1], labels['nodal_mass'])
        continuous_budget_v = (correction_j + contact_j) / body_mass[None, :, None]
        impulse_rows[key] = dict(final_body_correction_impulse_deviation_N_s=correction_j[-1],
            final_body_contact_impulse_deviation_N_s=contact_j[-1],
            maximum_body_correction_impulse_deviation_norm_N_s=np.linalg.norm(correction_j, axis=-1).max(axis=0),
            autonomous_force_vs_nominal_table_relative_l2=float(np.linalg.norm(diff) / np.linalg.norm(labels['correction_force'])),
            continuous_COM_velocity_budget_residual_rms_m_s=a.rms(com_v_difference - continuous_budget_v),
            note='Nominal table departure, not off-trajectory oracle error. Stored contact quadrature/leapfrog staggering residual retained.')
        impulse_series[key] = correction_j
    result = dict(case=cid, reference_release_s=release, common_anchor_s=anchor,
        comparison_frames=len(times), end_s=float(times[-1]), trajectories=rows,
        transport=transport, impulses=impulse_rows, body_mass_kg=body_mass,
        unweighted_velocity_components_are_not_energy=True)
    a.write(OUT / (cid + '.json'), result)
    np.savez_compressed(OUT / (cid + '_series.npz'), times=times,
        **{key + '_' + field: value for key, row in series.items() for field, value in row.items()},
        **{key + '_correction_impulse': value for key, value in impulse_series.items()})
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout='constrained')
    for key, color in (('raw', '#bb5566'), ('true_label', '#228833'), ('exact24', '#555555'), ('s4096', '#4477aa')):
        for ax, field in zip(axes, ('q', 'v')):
            ax.plot(times * 1e3, series[key][field], label=key, color=color)
    for ax in axes:
        ax.axvline(release * 1e3, color='.5', ls=':', lw=1.)
        ax.grid(alpha=.2); ax.legend()
    axes[0].set(ylabel='Position RMS [mm]')
    axes[1].set(ylabel='Velocity RMS [m/s]', xlabel='Time [ms]')
    fig.suptitle(cid + ': frozen s4096 versus exact24, autonomous FEM')
    fig.savefig(OUT / (cid + '_comparison.png'), dpi=150); plt.close(fig)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    results = {cid: case_metrics(cid) for cid in ('S017', 'V001')}
    cfg = a.read(ROOT / 'config.json'); checks, timings = {}, {}
    for cid, case in results.items():
        saved = case['trajectories']['exact24_saved']; new = case['trajectories']['s4096']
        repeated = case['trajectories']['exact24']
        for arm in ('exact24', 's4096'):
            row = a.read(ROOT / 'fem' / arm / cid / '1896us/summary.json')
            checks[cid + '_' + arm + '_original_gates'] = row['gate']['passed']
            timings[cid + '_' + arm] = dict(query=row['latency'], engine_wall_s=experiment.parent.engine_time(row),
                wrapper_wall_s=row['result']['timing']['wrapper_s'], server_setup_s=row['result']['server']['setup_s'],
                solver_steps=row['result']['solver']['cycles'])
        for phase in ('all', 'free', 'common_free'):
            for field in ('q_rms_mm', 'v_rms_m_s'):
                tolerance = cfg['repeat_q_tolerance_mm'] if field == 'q_rms_mm' else cfg['repeat_v_tolerance_m_s']
                checks[cid + '_exact_repeat_' + phase + '_' + field] = abs(repeated['phases'][phase][field] - saved['phases'][phase][field]) <= tolerance
                if phase == 'all' or field == 'v_rms_m_s':
                    checks[cid + '_s4096_' + phase + '_' + field] = new['phases'][phase][field] <= cfg['FEM_q_v_free_ratio_max'] * saved['phases'][phase][field]
        checks[cid + '_query_20_percent_faster'] = timings[cid + '_s4096']['query']['mean_ms'] <= cfg['query_cost_ratio_max'] * timings[cid + '_exact24']['query']['mean_ms']
        timings[cid + '_paired_ratios'] = dict(
            query_ratio=timings[cid + '_s4096']['query']['mean_ms'] / timings[cid + '_exact24']['query']['mean_ms'],
            engine_ratio=timings[cid + '_s4096']['engine_wall_s'] / timings[cid + '_exact24']['engine_wall_s'],
            wrapper_ratio=timings[cid + '_s4096']['wrapper_wall_s'] / timings[cid + '_exact24']['wrapper_wall_s'])
    decision = dict(diagnostic_candidate_passed=all(checks.values()), checks=checks,
        automatically_replaced_baseline=False, failed_v52_force_screen_preserved=True,
        independent_test=False, timing_single_run_per_arm_case=True)
    a.write(OUT / 'decision.json', decision)
    a.write(OUT / 'timing.json', timings)
    lines = ['# v53 frozen-model autonomous FEM audit', '',
        'Same projected n120 reference and physical 2 us grid. No state reset or teacher-history inference.', '',
        '| Case | Arm | Phase | q RMS mm | v RMS m/s |', '|---|---|---|---:|---:|']
    for cid, case in results.items():
        for arm, row in case['trajectories'].items():
            for phase in ('all', 'free', 'common_free'):
                met = row['phases'][phase]
                lines += [f"| {cid} | {arm} | {phase} | {met['q_rms_mm']:.6f} | {met['v_rms_m_s']:.6f} |"]
    lines += ['', '| Case | Arm | Query mean ms | Query p95 ms | Engine wall s | Wrapper wall s |',
        '|---|---|---:|---:|---:|---:|']
    for cid in results:
        for arm in ('exact24', 's4096'):
            row = timings[cid + '_' + arm]
            lines += [f"| {cid} | {arm} | {row['query']['mean_ms']:.3f} | {row['query']['p95_ms']:.3f} | {row['engine_wall_s']:.3f} | {row['wrapper_wall_s']:.3f} |"]
    lines += ['', 'Instrumented Engine includes IPC, inference and outputs; not pure FEM compute.',
        'Query is two-body force evaluation every 6 us, not every solver step.',
        'Geometric velocity error components are not physical energy; nominal-force distance is not an off-trajectory oracle.',
        'All four actually applied forces passed available-prefix transport audit.',
        'No independent test, generalization or automatic model replacement is claimed.', '',
        '```json', json.dumps(decision, indent=2), '```']
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return decision


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    if args.test:
        print(json.dumps(numerical_tests()), flush=True)
    else:
        main()
