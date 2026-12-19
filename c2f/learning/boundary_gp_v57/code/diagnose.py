"""Per-case boundary diagnostics with mass-weighted separation measurements."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run as experiment
import audit_helpers as a
from diagnostic_helpers import transport_audit, velocity_parts

ROOT, DATA = experiment.ROOT, experiment.DATA
OUT = ROOT / 'diagnostics'


def body_kinematics(x, v, mass):
    centers, speeds, spins = [], [], []
    for body in (0, 1):
        sl = slice(body*49, (body+1)*49)
        m = mass[sl]
        center = np.einsum('n,tnc->tc', m, x[:, sl]) / m.sum()
        speed = np.einsum('n,tnc->tc', m, v[:, sl]) / m.sum()
        r = x[:, sl] - center[:, None]
        dv = v[:, sl] - speed[:, None]
        angular_momentum = np.sum(m[None] * (r[..., 0]*dv[..., 1] - r[..., 1]*dv[..., 0]), axis=1)
        inertia = np.sum(m[None] * np.sum(r*r, axis=-1), axis=1)
        centers.append(center); speeds.append(speed); spins.append(angular_momentum/inertia)
    return np.stack(centers, axis=1), np.stack(speeds, axis=1), np.stack(spins, axis=1)


def metric_tests():
    xx, yy = np.meshgrid(np.arange(7), np.arange(7))
    nodes = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    x = np.tile(np.vstack([nodes, nodes+[10., 0.]]), (3, 1, 1))
    mass = np.linspace(1., 2., 98)
    zero = np.zeros_like(x)
    center, _, _ = body_kinematics(x, zero, mass)
    v = np.tile([2., -3.], (3, 98, 1))
    for body in (0, 1):
        sl = slice(body*49, (body+1)*49)
        r = x[:, sl] - center[:, body, None]
        v[:, sl] += .2*np.stack([-r[..., 1], r[..., 0]], axis=-1)
    _, speed, spin = body_kinematics(x, v, mass)
    np.testing.assert_allclose(speed, np.tile([2., -3.], (3, 2, 1)), atol=1e-14)
    np.testing.assert_allclose(spin, .2, atol=1e-14)
    np.testing.assert_allclose(a.rms(np.ones((2, 98, 2))), np.sqrt(2))
    return dict(passed=True, mass_weighted_COM_spin_fixture=True, vector_RMS_fixture=True)


def analyze(cid, case, gp, offline, output, record):
    output.mkdir(parents=True, exist_ok=True)
    fine = a.load(case / 'reference_n120_projected/projected_trajectory.npz', ['times', 'x', 'v'])
    labels = a.load(case.parents[1] / 'processed' / (cid+'.npz'), ['nodal_mass'])
    mass = labels['nodal_mass'].reshape(-1)
    assert mass.shape == (98,) and np.all(mass > 0)
    times = np.arange(948)*2e-6
    assert fine['times'][0] <= times[0] and fine['times'][-1] >= times[-1]
    tx, tv = a.interp(fine['times'], fine['x'], times), a.interp(fine['times'], fine['v'], times)
    quality = a.read(case / 'quality.json')
    onset, release = [quality['contact'][key] for key in ('contact_start_s', 'contact_end_s')]
    masks = dict(all=np.ones(948, bool), approach=times < onset,
        contact=(times >= onset) & (times <= release), free=times > release)
    assert all(mask.any() for mask in masks.values())
    separation_index = int(np.flatnonzero(masks['free'])[0])
    _, target_COM, target_spin = body_kinematics(tx, tv, mass)
    folders = dict(raw=case/'replay/baseline', true_label=case/'replay/corrected', local36=gp)
    rows, series = {}, {}
    for arm, folder in folders.items():
        if not (folder / 'trajectory.npz').exists():
            rows[arm] = dict(complete=False)
            continue
        tr = a.load(folder/'trajectory.npz', ['times', 'external', 'x', 'v'])
        assert tr['times'][-1] >= times[-1]
        np.testing.assert_array_equal(tr['external'], np.arange(1, 99))
        np.testing.assert_allclose(tr['x'][0], fine['x'][0], atol=1e-9, rtol=0)
        x, v = a.interp(tr['times'], tr['x'], times), a.interp(tr['times'], tr['v'], times)
        dx, dv = x-tx, v-tv
        _, COM, spin = body_kinematics(x, v, mass)
        row = dict(complete=True, q_rms_mm=a.rms(dx)*1000, v_rms_m_s=a.rms(dv),
            free_q_rms_mm=a.rms(dx[masks['free']])*1000, free_v_rms_m_s=a.rms(dv[masks['free']]),
            final_q_mm=a.rms(dx[-1])*1000,
            body_q_rms_mm=[a.rms(dx[:, b*49:(b+1)*49])*1000 for b in (0, 1)],
            body_v_rms_m_s=[a.rms(dv[:, b*49:(b+1)*49]) for b in (0, 1)],
            phases={phase: dict(frames=int(mask.sum()), q_rms_mm=a.rms(dx[mask])*1000,
                v_rms_m_s=a.rms(dv[mask])) for phase, mask in masks.items()},
            velocity_error_components=velocity_parts(dv, tx, masks),
            separation_COM_velocity_error_m_s=(COM-target_COM)[separation_index],
            separation_equivalent_spin_error_rad_s=(spin-target_spin)[separation_index],
            free_COM_velocity_error_rms_m_s=a.rms((COM-target_COM)[masks['free']]),
            equivalent_spin_definition='mass-weighted angular momentum about COM / current polar inertia',
            separation_sample_s=float(times[separation_index]))
        if arm == 'local36':
            summary = a.read(folder.parent/'summary.json')
            np.testing.assert_allclose(row['q_rms_mm'], summary['result']['error']['position_rms_mm'], atol=1e-10, rtol=0)
            np.testing.assert_allclose(row['v_rms_m_s'], summary['result']['error']['velocity_rms_m_s'], atol=1e-10, rtol=0)
            row.update(absolute_gates_passed=summary['gate']['passed'],
                transport=transport_audit(folder)[0], force_error=a.read(offline),
                timing=dict(query=summary['latency'], engine_s=experiment.parent.engine_time(summary),
                            wrapper_s=summary['result']['timing']['wrapper_s']))
        rows[arm] = row
        series[arm] = dict(q=np.sqrt(np.mean(np.sum(dx*dx, axis=-1), axis=1))*1000,
                          v=np.sqrt(np.mean(np.sum(dv*dv, axis=-1), axis=1)))
    result = dict(case=cid, design=record, reference_release_s=release, arms=rows,
        frames=948, end_s=float(times[-1]), no_new_training=True,
        spin_is_body_equivalent_not_pointwise_material_spin=True)
    a.write(output/(cid+'.json'), result)
    np.savez_compressed(output/(cid+'_series.npz'), times=times,
        **{arm+'_'+field: value for arm, row in series.items() for field, value in row.items()})
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout='constrained')
    for arm, color in (('raw', '#bb5566'), ('true_label', '#228833'), ('local36', '#4477aa')):
        if arm in series:
            for ax, field in zip(axes, ('q', 'v')):
                ax.plot(times*1000, series[arm][field], color=color, label=arm)
    for ax in axes:
        ax.axvline(release*1000, color='.5', ls=':'); ax.grid(alpha=.2); ax.legend()
    axes[0].set(ylabel='Position RMS [mm]')
    axes[1].set(ylabel='Velocity RMS [m/s]', xlabel='Time [ms]')
    fig.suptitle(cid + ': ' + record['stratum'])
    fig.savefig(output/(cid+'_comparison.png'), dpi=150); plt.close(fig)
    return result


def case_metrics(cid):
    return analyze(cid, DATA/'cases'/cid, ROOT/'fem/local36'/cid/'1896us/neural',
        ROOT/'arms/local36/offline'/cid/'metrics.json', OUT, experiment.SELECTION['records'][cid])


def smoke():
    source = ROOT.parent/'independent_gp_v56'
    dataset = DATA.parent/'gp_independent_v56'
    row = analyze('X560', dataset/'cases/X560', source/'fem/candidate/X560/1896us/neural',
        source/'arms/candidate/offline/X560/metrics.json', ROOT/'tests/metric_smoke',
        dict(stratum='previous result: metric verification only'))
    expected = a.read(source/'diagnostics/X560.json')['arms']['candidate']
    for key in ('q_rms_mm', 'v_rms_m_s', 'free_q_rms_mm', 'free_v_rms_m_s', 'final_q_mm'):
        np.testing.assert_allclose(row['arms']['local36'][key], expected[key], rtol=0, atol=1e-12)
    return dict(passed=True, source_case='X560', no_solver_run=True, no_training=True,
        existing_trajectory_metrics_match=True, force_transport_passed=True)


def summarize():
    OUT.mkdir(exist_ok=True)
    cases = {cid: a.read(OUT/(cid+'.json')) for cid in experiment.SELECTION['test'] if (OUT/(cid+'.json')).exists()}
    groups = {}
    for group in ('interior', 'boundary', 'extrapolation'):
        chosen = [r for r in cases.values() if r['design']['stratum'] == group]
        rows = [r['arms']['local36'] for r in chosen if r['arms']['local36']['complete']]
        groups[group] = dict(diagnosed=len(chosen), GP_completed=len(rows),
            GP_passed=sum(bool(r['absolute_gates_passed']) for r in rows),
            metrics={key: dict(median=float(np.median([r[key] for r in rows])),
                               worst=max(r[key] for r in rows))
                     for key in ('q_rms_mm', 'v_rms_m_s', 'free_v_rms_m_s')} if rows else {})
    decision = dict(diagnosed_cases=len(cases), planned_cases=8, strata=groups,
        independent_final_test=False, extrapolation_not_certified=True,
        automatic_training=False, automatic_model_replacement=False)
    a.write(OUT/'decision.json', decision)
    lines = ['# v57 boundary diagnostics', '',
        'Relative to projected n120 on the common 2 us grid. Development diagnostics only.', '',
        '| Case | Group | Arm | q RMS mm | v RMS m/s | Free v RMS m/s | Final q mm |',
        '|---|---|---|---:|---:|---:|---:|']
    for cid, case in cases.items():
        for arm, row in case['arms'].items():
            if row['complete']:
                lines.append(f"| {cid} | {case['design']['stratum']} | {arm} | {row['q_rms_mm']:.6f} | {row['v_rms_m_s']:.6f} | {row['free_v_rms_m_s']:.6f} | {row['final_q_mm']:.6f} |")
            else:
                lines.append(f"| {cid} | {case['design']['stratum']} | {arm} | incomplete | incomplete | incomplete | incomplete |")
    lines += ['', '| Case | Offline force RMS % | Both-body update ms | Engine s | Absolute gates |',
        '|---|---:|---:|---:|---|']
    for cid, case in cases.items():
        r = case['arms']['local36']
        if r['complete']:
            lines.append(f"| {cid} | {100*r['force_error']['relative_l2']:.6f} | {r['timing']['query']['mean_ms']:.3f} | {r['timing']['engine_s']:.3f} | {r['absolute_gates_passed']} |")
    lines += ['', 'Offline force error uses true-label-replay histories; FEM errors are autonomous.',
        'Engine timing includes IPC, inference and output. Per-case JSON contains COM/spin and phase diagnosis.',
        'The two extrapolation cases are exploratory; do not pool them into an interpolation success claim.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return decision
