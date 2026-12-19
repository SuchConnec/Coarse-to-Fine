from pathlib import Path
import csv,gc,subprocess
import numpy as np
from threadpoolctl import threadpool_limits
import label_core as r74
from io_utils import read,write
TAU=6e-6
CAP=1e-7
END=.0024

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
            runtime_call('th_to_csv', ['CONTACTT01'], cwd=folder, logfile=log, timeout=60)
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
    runtime_call('offline_contact', [str(inp), str(out), str(physical_dir(name, 6)/'otto_gpts.dat')],
                 cwd=folder, timeout=900)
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
