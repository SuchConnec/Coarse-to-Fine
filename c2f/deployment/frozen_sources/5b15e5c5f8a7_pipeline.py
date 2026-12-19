"""Bounded physical gates, impulse labels, truth replay, then two family GPs."""
import argparse
import csv
import gc
import importlib
import shlex
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from deps import *
import family_geometry as geometry

ENGINE = ROOT/'build/engine_face_audit'
CONVERTER = HOME/'Fortran/OpenRadioss_win64_latest-20260728/OpenRadioss/exec/th_to_csv_win64.exe'
BASE_MODEL_FILES = [FROZEN/'model/model.joblib', FROZEN/'model/normalization.json', FROZEN/'MANIFEST.json']
LIMITS = dict(q_rms_mm=.5, v_rms_m_s=6., fine_q_rms_mm=.1, fine_v_rms_m_s=1.,
              energy_drift=.02, momentum_drift=.01, penetration_m=.005,
              free_motion_s=.0005, final_q_rms_mm=1., training_force_relative_l2=.01)
REFERENCE_PROTOCOL = 'v84-r03-fixed-n120-target'


def configure():
    r74.SOURCE = DATA/'physical'
    r74.DATA = DATA/'labels'
    r74.ENGINE = ENGINE
    r74.contact = offline_contact
    # The older three-body reader has a fixed 147-node default.
    def frame_table(path, count=98):
        t, ids, val = r74.TABLE.frame_table(path)
        if len(ids) != count or not np.isfinite(val).all() or np.any(np.diff(t) <= 0):
            raise ValueError('Invalid two-body frame table')
        return t, ids, val
    r74.frame_table = frame_table


def freeze():
    files = list((ROOT/'code').glob('*'))+list((ROOT/'vendor').glob('*.py'))+[ROOT/'PROTOCOL.md']
    files += BASE_MODEL_FILES+[P73/'code/run.py', P74/'code/run.py', r74.PROBE,
        P73/'native/contact_descriptor.dll', HOME/'v016_learning/m2_targeted_gp_v72/config.json']
    files += [Path(m.__file__) for m in (mesh, extended, extended.BASE, extended.LEGACY, r74.TABLE)]
    value = {str(p): sha(p) for p in files if p.is_file()}
    dest = ROOT/'manifest.json'
    if dest.exists() and read(dest) != value:
        raise ValueError('Frozen source or baseline changed; do not resume edited code')
    if not dest.exists():
        write(dest, value)
    write(ROOT/'config.json', dict(cases=CASES, coarse_n=6, convergence_n=60, fine_n=120,
        end_s=END, tau_s=TAU, probe_cap_s=CAP, limits=LIMITS,
        reference_protocol=REFERENCE_PROTOCOL, resolution_check_role='diagnostic_only',
        continuum_convergence_established=False,
        geometry=dict(radius_m=geometry.RADIUS, square_side_m=2*geometry.HALF_SIDE),
        purpose='Three canonical TRAIN/diagnostic scenes, not independent generalization evidence',
        training='One fixed-budget pooled fit per own geometry family after all physical/replay gates',
        baseline_changed=False))


def wsl_check():
    p = subprocess.run(['wsl.exe', '-d', 'Ubuntu', '--', '/bin/true'], capture_output=True, timeout=45)
    if p.returncode:
        text = (p.stdout+p.stderr).decode('utf-16le', errors='replace')
        write(ROOT/'state/environment_failure.json', dict(returncode=p.returncode, message=text))
        raise RuntimeError('WSL unavailable: '+text)


def build():
    done = ROOT/'build/receipt.json'
    if done.exists():
        for path, checksum in read(done)['binaries'].items():
            if sha(path) != checksum:
                raise ValueError('Built binary changed')
        return
    (ROOT/'build').mkdir(parents=True, exist_ok=True)
    prior = HOME/'v016_learning/contact_projection_repair_v60/build'
    native = HOME/'Fortran/OpenRadioss'
    bridge = HOME/'v016_learning/single_A000_closed_loop_v04/build/nn_bridge.c'
    script = 'set -eu\ncd '+shlex.quote(linux(ROOT/'build'))+'\n'
    script += 'g++ -std=c++14 -O2 -Wall -Wextra -c ../code/scope_bridge.cpp -o scope_bridge.o\n'
    script += 'g++ -std=c++14 -O2 -Wall -Wextra ../code/offline_contact.cpp -o offline_contact\n'
    script += 'gcc -std=c11 -O2 -Wall -Wextra -Werror -c '+shlex.quote(linux(bridge))+' -o nn_bridge.o\n'
    script += 'gfortran -rdynamic -fopenmp -ldl -lrt -lstdc++ '
    script += ' '.join('@'+shlex.quote(linux(prior/f'replay_objects{i}.rsp')) for i in (1, 2, 3))
    script += ' -o engine_face_audit -lrt '+shlex.quote(linux(native/'extlib/zlib/linux64/lib/libz.a'))
    script += ' '+shlex.quote(linux(native/'extlib/md5/linux64/libmd5.a'))+' -ldl -lstdc++ scope_bridge.o '
    script += shlex.quote(linux(prior/'dependencies/projected_state_bridge.o'))+' -lstdc++ nn_bridge.o -Wl,--wrap=correct_\n'
    path = ROOT/'build/build.sh';path.write_text(script, encoding='ascii', newline='\n')
    with (ROOT/'build/build.log').open('w') as log:
        subprocess.run(['wsl.exe', '-d', 'Ubuntu', '--', 'bash', linux(path)],
                       stdout=log, stderr=log, check=True, timeout=600)
    write(done, dict(binaries={str(p): sha(p) for p in (ENGINE, ROOT/'build/offline_contact')},
                     unchanged_contact_kernel_sha=sha(ROOT/'code/nurbs_gpts_bridge.cpp')))


def load_trajectory(folder):
    with np.load(folder/'trajectory.npz') as f:
        return dict(f)


def errors(actual, reference, times, mask=None):
    q = r74.interp(actual['times'], actual['d'], times)-r74.interp(reference['times'], reference['d'], times)
    v = r74.interp(actual['times'], actual['v'], times)-r74.interp(reference['times'], reference['v'], times)
    if mask is not None:
        q, v = q[mask], v[mask]
    if not len(q):
        raise ValueError('No common scoring samples')
    rms = lambda a: float(np.sqrt(np.mean(np.sum(a*a, axis=-1))))
    return dict(q_rms_mm=rms(q)*1e3, v_rms_m_s=rms(v), last_q_rms_mm=rms(q[-1])*1e3,
        per_body=[dict(body=b, q_rms_mm=rms(q[:, b*49:(b+1)*49])*1e3,
                       v_rms_m_s=rms(v[:, b*49:(b+1)*49])) for b in range(2)])


def collect(folder):
    if (folder/'trajectory.npz').exists():
        return
    # Projection is solved on its physical mass matrix, not by nearest nodes.
    matrix = np.loadtxt(folder/'mass_project_matrix.txt')
    raw = np.loadtxt(folder/'mass_project_history.txt', ndmin=2)
    if len(raw) % 98 or matrix.shape != (98, 98):
        raise ValueError('Incomplete two-body projection')
    raw = raw.reshape(-1, 98, 9)
    t = raw[:, 0, 1]
    np.testing.assert_allclose(t, np.arange(len(t))*2e-6, atol=1e-12, rtol=0)
    if not np.isfinite(raw).all() or np.linalg.eigvalsh(matrix).min() <= 0:
        raise ValueError('Invalid projected states/mass')
    rhs = raw[:, :, 3:9].transpose(1, 0, 2).reshape(98, -1)
    solved = np.linalg.solve(matrix, rhs).reshape(98, len(t), 6).transpose(1, 0, 2)
    xall = r74.V73.coordinates(folder/'CONTACT_0000.rad')
    n = round(np.sqrt(len(xall)/2))-1
    indices = np.arange((n+1)**2).reshape(n+1, n+1)[::n//6, ::n//6].ravel()
    x0 = np.concatenate([xall[indices+b*(n+1)**2] for b in range(2)])
    np.savez_compressed(folder/'trajectory.npz', times=t, x=x0+solved[:, :, 2:4],
        d=solved[:, :, 2:4], v=solved[:, :, 4:6], mass_matrix=matrix)


def native_energy(folder):
    path = folder/'CONTACTT01.csv'
    if not path.exists():
        with (folder/'convert.log').open('w') as log:
            subprocess.run([str(CONVERTER), 'CONTACTT01'], cwd=folder, stdout=log, stderr=log,
                           check=True, timeout=60, creationflags=subprocess.CREATE_NO_WINDOW)
    with path.open() as f:
        reader = csv.DictReader(f);rows = list(reader)
        data = {key.strip(): np.asarray([float(r[key]) for r in rows]) for key in reader.fieldnames if key and key.strip()}
    contact = np.atleast_1d(np.genfromtxt(folder/'otto_gpts_history.csv', delimiter=',', names=True))
    total = sum(data[k] for k in ('INTERNAL ENERGY', 'KINETIC ENERGY', 'ROTATION ENERGY',
                                 'CONTACT ENERGY', 'HOURGLASS ENERGY'))-data['EXTERNAL WORK']
    balance = total+np.interp(data['time'], contact['time_s'], contact['potential_j'])
    return dict(initial_energy_j=float(balance[0]),
        maximum_relative_drift=float(np.max(abs(balance-balance[0]))/abs(balance[0])),
        mass_relative_variation=float(np.ptp(data['MASS'])/data['MASS'][0]))


def physics_metrics(case, folder, require_scope=True, require_full=True):
    collect(folder)
    traj = load_trajectory(folder)
    history = np.atleast_1d(np.genfromtxt(folder/'otto_gpts_history.csv', delimiter=',', names=True))
    active = history[history['active'] > 0]
    energy = native_energy(folder)
    matrix, v = traj['mass_matrix'], traj['v']
    momentum = np.einsum('ij,tjd->td', matrix, v)
    scale = max(float(np.sum(np.linalg.norm(matrix@v[0], axis=1))), 1.)
    pd = float(np.max(np.linalg.norm(momentum-momentum[0], axis=1))/scale)
    checks = dict(finite=np.isfinite(traj['x']).all().item(), nonzero_contact=bool(len(active)),
        penetration=float(history['penetration_m'].max()) <= LIMITS['penetration_m'],
        reduced_equation=float(history['residual'].max()) <= 1e-10,
        energy=energy['maximum_relative_drift'] <= LIMITS['energy_drift'],
        mass=energy['mass_relative_variation'] <= 1e-12,
        momentum=pd <= LIMITS['momentum_drift'])
    scope = None
    if require_scope:
        s = np.atleast_1d(np.genfromtxt(folder/'face_scope.csv', delimiter=',', names=True))
        occupied = s[s['active'] > 0]
        scope = dict(rejected_penetrating=int(s['rejected_penetrating'].sum()),
            maximum_rejected_depth_m=float(s['maximum_rejected_depth_m'].max()),
            min_active_fraction=float(occupied['min_active_fraction'].min()) if len(occupied) else None,
            max_active_fraction=float(occupied['max_active_fraction'].max()) if len(occupied) else None)
        checks['within_open_face_patch'] = scope['rejected_penetrating'] == 0
    separation = float(active['time_s'][-1]) if len(active) else None
    if require_full:
        checks['full_horizon'] = traj['times'][-1] >= END-2.1e-6
        checks['post_contact_coverage'] = separation is not None and traj['times'][-1]-separation >= LIMITS['free_motion_s']
    result = dict(case=case, end_s=float(traj['times'][-1]),
        contact_start_s=float(active['time_s'][0]) if len(active) else None,
        separation_s=separation, maximum_penetration_m=float(history['penetration_m'].max()),
        energy=energy, momentum_drift_relative=pd, scope=scope, checks=checks,
        passed=all(checks.values()), timing=read(folder/'run_complete.json'))
    write(folder/'metrics.json', result)
    return result


def run_physical(case, n):
    folder = geometry.prepare(case, n)
    r74.execute(folder, ENGINE, INPUTS, budget=14400 if n == 120 else 7200 if n == 60 else 1200)
    result = physics_metrics(case, folder)
    if not result['passed']:
        raise ValueError(f'Physical/face-scope gate failed: {case} n{n}: {result["checks"]}')
    return result


def reference_decision(physical_passed, diagnostic_passed):
    return dict(protocol=REFERENCE_PROTOCOL, target_n=120,
        accepted_for_label_generation=bool(physical_passed),
        physical_gate_passed=bool(physical_passed),
        resolution_diagnostic_passed=bool(diagnostic_passed),
        continuum_convergence_established=False,
        interpretation='Correction accuracy relative to the fixed n120 numerical target, not continuum-error certification.')


def convergence(case):
    fine = load_trajectory(physical_dir(case, 120))
    medium = load_trajectory(physical_dir(case, 60))
    t = fine['times'][fine['times'] <= medium['times'][-1]+1e-12]
    score = errors(medium, fine, t)
    ok = score['q_rms_mm'] <= LIMITS['fine_q_rms_mm'] and score['v_rms_m_s'] <= LIMITS['fine_v_rms_m_s']
    result = dict(case=case, n60_vs_n120=score, passed=ok,
        interpretation='Two-resolution sensitivity check of projected motion; not a convergence proof of point stresses.')
    path = DATA/'physical'/case/'resolution_check.json'
    if path.exists():
        old = read(path)
        if old != result:
            raise ValueError('Existing resolution diagnostic changed: '+case)
    else:
        write(path, result)
    physical = read(physical_dir(case, 120)/'metrics.json')
    decision = reference_decision(physical.get('passed') is True, ok)
    decision.update(case=case, diagnostic_file=str(path), diagnostic_sha256=sha(path),
                    trajectory_sha256=sha(physical_dir(case, 120)/'trajectory.npz'))
    write(DATA/'physical'/case/'reference_target_acceptance_r03.json', decision)
    if not decision['accepted_for_label_generation']:
        raise ValueError('Fixed n120 target failed physical gate: '+case)


def offline_contact(folder, name, x, mass, bulk):
    folder.mkdir(parents=True, exist_ok=True)
    inp, out = folder/'contact_input.bin', folder/'contact_output.bin'
    n = len(mass);x0 = r74.V73.coordinates(physical_dir(name, 6)/'CONTACT_0000.rad')
    packed = np.zeros((len(x), 2, n, 3))
    packed[:, 0, :, :2], packed[:, 1, :, :2] = x, bulk
    with inp.open('wb') as f:
        np.asarray([len(x), n], dtype='<i4').tofile(f)
        np.arange(1, n+1, dtype='<i4').tofile(f)
        np.asarray(mass, dtype='<f8').tofile(f)
        np.column_stack((x0, np.zeros(n))).astype('<f8').tofile(f)
        packed.astype('<f8').tofile(f)
    subprocess.run(['wsl.exe', '-d', 'Ubuntu', '--', linux(ROOT/'build/offline_contact'),
                    linux(inp), linux(out), linux(physical_dir(name, 6)/'otto_gpts.dat')],
                   check=True, capture_output=True, timeout=900)
    values = np.fromfile(out, dtype='<f8').reshape(len(x), n*3+5)
    if not np.isfinite(values).all() or values[:, -2].max() > 1e-10:
        raise ValueError('Offline frozen contact mismatch')
    return values[:, :n*3].reshape(-1, n, 3)[:, :, :2], values[:, -5:]


def probe(case, ref, end, mapping):
    folder = label_dir(case)/'probe'
    if (folder/'probe.npz').exists():
        a = read(folder/'audit.json')
        if a['probe_cap_s'] != CAP:
            raise ValueError('Probe cap changed')
        with np.load(folder/'probe.npz') as f:
            return tuple(f[k] for k in ('times', 'states', 'bulk', 'mass'))
    r74.stage_inputs(folder, physical_dir(case, 6), ['CONTACT_0000.rad'])
    if end+1e-6 > ref['times'][-1]+1e-12:
        raise ValueError('Probe target coverage')
    (folder/'CONTACT_0001.rad').write_text(r74.deck(end+1e-6, CAP), encoding='ascii')
    r74.write_target(folder/'target_kinematics.txt', ref, mapping['internal_ids'])
    (folder/'probe_max_step.txt').write_text(f'{CAP:.16e}\n', encoding='ascii')
    markers = ['force_probe_mode.on', 'dump_node_trajectory.on', 'dump_total_force.on']
    for p in markers:
        (folder/p).touch()
    names = ['CONTACT_0000.rad','CONTACT_0001.rad','target_kinematics.txt','probe_max_step.txt']+markers
    timing = r74.execute(folder, r74.PROBE, names, budget=1200)
    t, nodes, state = r74.frame_table(folder/'nodal_trajectory.txt')
    ft, fi, force = r74.frame_table(folder/'coarse_total_force.txt')
    np.testing.assert_array_equal(nodes, fi);np.testing.assert_allclose(t, ft, atol=1e-13, rtol=0)
    order = np.searchsorted(nodes, mapping['internal_ids'])
    np.testing.assert_array_equal(nodes[order], mapping['internal_ids'])
    state, force = state[:, order], force[:, order]
    mass = force[0, :, 0]
    np.testing.assert_allclose(mass, mapping['mass'], atol=1e-14, rtol=1e-12)
    np.testing.assert_allclose(force[:, :, 0], np.broadcast_to(mass, force[:, :, 0].shape), atol=1e-14, rtol=0)
    qe = float(np.max(abs(state[:, :, :2]-r74.interp(ref['times'], ref['x'], t))))
    ve = float(np.max(abs(state[:, :, 4:6]-r74.interp(ref['times'], ref['v'], t))))
    if qe > 1e-8 or ve > 1e-5 or t[-1] < end-1e-12:
        raise ValueError('Prescribed bulk probe failed')
    np.savez_compressed(folder/'probe.npz', times=t, states=state, bulk=force[:, :, 1:3], mass=mass)
    write(folder/'audit.json', dict(probe_cap_s=CAP, position_max_m=qe, velocity_max_m_s=ve,
        contact_disabled=True, timing=timing))
    return t, state, force[:, :, 1:3], mass


def replay(case, ref, end, mapping, starts, force):
    from replay_audit import audit
    folder = label_dir(case)/'replay'
    r74.stage_inputs(folder, physical_dir(case, 6), [f for f in INPUTS if f != 'CONTACT_0001.rad'])
    (folder/'CONTACT_0001.rad').write_text(r74.deck(end-CAP), encoding='ascii')
    r74.force_table(folder/'correction_force.txt', starts, force, mapping['internal_ids'])
    markers = ['force_correct_mode.on', 'correction_interval_mode.on', 'force_read_audit.on']
    for name in markers:
        (folder/name).touch()
    if any((folder/p).exists() for p in ('force_probe_mode.on', 'target_kinematics.txt', 'neural_force_mode.on')):
        raise ValueError('Target overwrite or conflicting mode in autonomous replay')
    r74.execute(folder, ENGINE, INPUTS+['correction_force.txt']+markers, budget=1200)
    collect(folder)
    rows = np.loadtxt(folder/'correction_impulse_audit.txt', ndmin=2)
    write(folder/'force_application_audit.json', audit(starts, force, mapping['internal_ids'], rows, TAU))
    actual, raw = load_trajectory(folder), load_trajectory(physical_dir(case, 6))
    if actual['times'][-1] < end-2.1e-6:
        raise ValueError('Incomplete replay')
    t = actual['times'];base, corr = errors(raw, ref, t), errors(actual, ref, t)
    sep = read(physical_dir(case, 120)/'metrics.json')['separation_s']
    post = dict(start_s=sep, raw=errors(raw, ref, t, t>sep), corrected=errors(actual, ref, t, t>sep))
    h = np.atleast_1d(np.genfromtxt(folder/'face_scope.csv', delimiter=',', names=True))
    contact = np.atleast_1d(np.genfromtxt(folder/'otto_gpts_history.csv', delimiter=',', names=True))
    checks = dict(q=corr['q_rms_mm'] <= LIMITS['q_rms_mm'], v=corr['v_rms_m_s'] <= LIMITS['v_rms_m_s'],
        final_q=corr['last_q_rms_mm'] <= LIMITS['final_q_rms_mm'],
        improves_q=corr['q_rms_mm'] < base['q_rms_mm'], improves_v=corr['v_rms_m_s'] < base['v_rms_m_s'],
        post_q=post['corrected']['q_rms_mm'] < post['raw']['q_rms_mm'],
        post_v=post['corrected']['v_rms_m_s'] < post['raw']['v_rms_m_s'],
        face_scope=int(h['rejected_penetrating'].sum()) == 0,
        bounded_contact=float(contact['penetration_m'].max()) <= LIMITS['penetration_m'],
        residual=float(contact['residual'].max()) <= 1e-10)
    result = dict(case=case, raw_n6=base, true_label_replay=corr, post_separation=post,
        checks=checks, passed=all(checks.values()), target_state_overwrite=False,
        reference_protocol=REFERENCE_PROTOCOL, continuum_convergence_established=False,
        interpretation='True table autonomous FEM replay, not GP prediction.')
    write(label_dir(case)/'quality.json', result)
    plot_errors(case, raw, actual, ref, t, sep)
    if not result['passed']:
        raise ValueError('Truth-label replay gate failed: '+case)
    return result


def labels(case):
    dest = label_dir(case)/'quality.json'
    if dest.exists():
        if not read(dest)['passed']:
            raise ValueError('Recorded failed replay gate: '+case)
        return read(dest)
    ref, end = r74.reference(case)
    end = min(end, supported_label_end(ref['times']))
    path = label_dir(case)/'mapping/mapping.json'
    status('node_mapping', case=case)
    mapping = read(path) if path.exists() else r74.mapping(case)
    path = label_dir(case)/'labels/interval_label.npz'
    if path.exists():
        with np.load(path) as f:
            starts, force = f['starts'], f['label']
    else:
        status('bulk_probe', case=case)
        evidence = probe(case, ref, end, mapping)
        status('impulse_labels', case=case)
        starts, force, _ = r74.labels(case, ref, end, mapping, evidence)
        del evidence;gc.collect()
    status('true_label_replay', case=case)
    return replay(case, ref, end, mapping, starts, force)


def supported_label_end(times):
    # The bulk probe needs 1 us of observed reference beyond its last label boundary.
    end = np.floor((float(times[-1])-1e-6+1e-12)/TAU)*TAU
    if end <= 0 or end+1e-6 > float(times[-1])+1e-12:
        raise ValueError('Reference cannot cover the probe guard')
    return float(end)


def plot_errors(case, raw, corrected, ref, t, sep):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(7, 5))
    for value, label in ((raw, 'Raw n6'), (corrected, 'True-label replay')):
        for a, key, scale in ((ax[0], 'd', 1e3), (ax[1], 'v', 1.)):
            err = r74.interp(value['times'], value[key], t)-r74.interp(ref['times'], ref[key], t)
            a.plot(t*1e3, np.sqrt(np.mean(np.sum(err*err, axis=-1), axis=1))*scale, label=label)
    ax[0].set_ylabel('Displacement RMS [mm]');ax[1].set_ylabel('Velocity RMS [m/s]')
    ax[1].set_xlabel('Time [ms]');ax[0].legend();fig.suptitle(case)
    for a in ax:
        a.axvline(sep*1e3, color='gray', ls='--', lw=1);a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(label_dir(case)/'error_history.png', dpi=150);plt.close(fig)


def report():
    table = {}
    for case in CASES:
        table[case] = {}
        for n in (6, 60, 120):
            p = physical_dir(case, n)/'metrics.json'
            if p.exists():
                table[case][f'n{n}'] = read(p)
        p = label_dir(case)/'quality.json'
        if p.exists():
            table[case]['truth_replay'] = read(p)
        for key, filename in (('resolution_diagnostic','resolution_check.json'),
                              ('fixed_reference','reference_target_acceptance_r03.json')):
            p = DATA/'physical'/case/filename
            if p.exists():
                table[case][key] = read(p)
    write(ROOT/'RESULTS.json', table)
    lines = ['# Shape-family GP v84', '', '| Case | n6 | n60 | n120 | Truth replay |', '|---|---|---|---|---|']
    for case, row in table.items():
        cells = [str(row[k]['passed']) if k in row else 'not completed' for k in ('n6','n60','n120','truth_replay')]
        lines.append('| '+case+' | '+' | '.join(cells)+' |')
    lines += ['', 'All three physical/replay gates are prerequisites for the two family GP fits.',
              'Protocol v84-r03: n120 is a fixed numerical target; continuum convergence is NOT established.',
              'n60/n120 differences retain their original measurements and pass/fail diagnostics, but do not block replay alone.',
              'These are canonical training/sanity cases, not held-out generalization tests.',
              'Timings include diagnostics. Frozen baseline remains unchanged.',
              f'Data: {DATA}', f'Status: {ROOT}/state/status.json']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', choices=('preflight', 'build', 'smoke', 'run'), default='run')
    args = parser.parse_args()
    configure()
    if args.job == 'preflight':
        import tests
        tests.run();geometry.plot_meshes();return
    freeze();wsl_check();status('build');build()
    if args.job == 'build':
        return
    import tests
    status('solver_smoke')
    tests.solver_smoke()
    if args.job == 'smoke':
        return
    try:
        for n in (6, 60, 120):
            for case in CASES:
                status('physical_FEM', case=case, n=n)
                run_physical(case, n);report()
                if n == 120:
                    status('reference_resolution_check', case=case);convergence(case)
                    labels(case);report()
        write(ROOT/'all_data_gates.json', dict(passed=True, cases=list(CASES), time=time.time(),
            reference_protocol=REFERENCE_PROTOCOL, continuum_convergence_established=False))
        status('family_GP_fit')
        import training
        training.run()
        freeze();status('complete', baseline_preserved=True)
    finally:
        report()


if __name__ == '__main__':
    with threadpool_limits(4):
        try:
            main()
        except Exception:
            write(ROOT/'state/status.json', dict(stage='failed', time=time.time(), pid=os.getpid(), error=traceback.format_exc()))
            raise
