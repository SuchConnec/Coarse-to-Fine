"""Stock OpenRadioss threshold inverse and separate unrestricted force replay."""

import argparse
import hashlib
import json
import mmap
import re
from pathlib import Path

import numpy as np

import threshold


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
BASE = threshold.base
CASE = threshold.CASE
DEFAULT_DT = .5e-6
DEFAULT_LOAD_UPDATE_S = 2e-6
DT = DEFAULT_DT
DEFAULT_END = .0122
END = DEFAULT_END
STEPS = round(END/DT)
SMALL = threshold.build_model()
MASTER = int(SMALL['master'])
FREE = np.setdiff1d(np.arange(MASTER), SMALL['top'])
INDEPENDENT = np.r_[FREE, MASTER]
DOFS = [(int(node), axis) for node in INDEPENDENT for axis in ('X', 'Y')] + [(MASTER, 'ZZ')]


def configure_case(tilt_deg, end_s, dt_s=DEFAULT_DT, *, coarse_model=None):
    global SMALL, DT, END, STEPS, MASTER, FREE, INDEPENDENT, DOFS
    if not 0. < end_s <= threshold.MAX_END_S or abs(end_s / BASE.FORCE_DT - round(end_s / BASE.FORCE_DT)) > 1e-8:
        raise ValueError('Scoring duration must end at a 100 us force bin boundary')
    if not 0. < dt_s <= BASE.FORCE_DT or abs(end_s / dt_s - round(end_s / dt_s)) > 1e-8:
        raise ValueError('The integration step must divide the scoring duration exactly')
    SMALL = threshold.build_model(tilt_deg=tilt_deg) if coarse_model is None else coarse_model
    if float(SMALL['tilt_deg']) != tilt_deg:
        raise ValueError('Coarse model tilt differs from the requested case')
    MASTER = int(SMALL['master'])
    FREE = np.setdiff1d(np.arange(MASTER), SMALL['top'])
    INDEPENDENT = np.r_[FREE, MASTER]
    DOFS = [(int(node), axis) for node in INDEPENDENT for axis in ('X', 'Y')] + [(MASTER, 'ZZ')]
    DT, END, STEPS = dt_s, end_s, round(end_s / dt_s)


def engine():
    # A /TFILE interval shorter than the integration step records every cycle,
    # even when the native time stamp falls just below its nominal float value.
    lines = threshold.engine(DT, END, DT).splitlines()
    lines[lines.index('/TFILE/4') + 1] = BASE.numbers(.5*DT)
    return '\n'.join(lines) + '\n'


def sha(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def starter_summary(path):
    # The 100 ms inverse Starter listing can exceed 2 GiB. Scan the native
    # records without allocating a second copy of the full listing in Python.
    with path.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as listing:
        errors = re.findall(rb'(\d+) ERROR\(S\)', listing)
        warnings = sorted({item.decode('ascii') for item in re.findall(rb'WARNING ID\s*:\s*(\d+)', listing)})
    return errors[-1:] == [b'0'], warnings


def start(folder, model, stage, folder_factory, threads=1, timeout=300.):
    folder.mkdir(parents=True, exist_ok=False)
    sn, en = [folder / f'{CASE}_{i:04d}.rad' for i in (0, 1)]
    folder_factory(sn)
    en.write_text(engine(), encoding='ascii', newline='\n')
    np.savez_compressed(folder/'model.npz', **model)
    receipt = dict(stage=stage, status='prepared', dt_s=DT, end_s=END,
                   tilt_deg=float(model.get('tilt_deg', threshold.TILT_DEG)),
                   refinement=int(model['refinement']) if 'refinement' in model else int((model['grid'].shape[1]-1)//4),
                   pad_grid_shape=list(model['grid'].shape[1:]),
                   nodes=len(model['initial_m']), elements=len(model['quad']), requested_threads=threads,
                   starter_sha256=sha(sn), engine_sha256=sha(en),
                   generator_sha256=sha(Path(__file__)), threshold_source_sha256=sha(ROOT/'threshold.py'))
    try:
        starter_command = ['-i', sn.name, '-np', '1']
        if threads > 1:
            starter_command += ['-nthread', str(threads)]
        work_scale = max(1., STEPS / round(DEFAULT_END / DEFAULT_DT))
        receipt['starter_wall_s'] = BASE.execute(folder, 'starter_win64.exe', starter_command, 'starter.log',
                                                 timeout=300. * work_scale)
        accepted, warnings = starter_summary(sn.with_suffix('.out'))
        if not accepted:
            raise ValueError(f'Starter rejected {folder.name}')
        receipt['starter_warnings'] = warnings
        receipt['status'] = 'running'
        BASE.write_json(folder/'receipt.json', receipt)
        command = ['-i', en.name]
        if threads > 1:
            command += ['-nthread', str(threads)]
        receipt['engine_wall_s'] = BASE.execute(folder, 'engine_win64.exe', command, 'engine.log',
                                                timeout=timeout * work_scale)
        if 'NORMAL TERMINATION' not in en.with_suffix('.out').read_text(errors='replace'):
            raise RuntimeError(f'Engine did not terminate normally for {folder.name}')
        time, glob, _ = read_history(folder)
        receipt.update(status='native_completed', samples=len(time),
                       actual_dt_range_s=[float(glob[:, 6].min()), float(glob[:, 6].max())])
    except BaseException as err:
        receipt.update(status='failed', error=str(err))
        raise
    finally:
        BASE.write_json(folder/'receipt.json', receipt)
    print(json.dumps(receipt, indent=2), flush=True)


def read_history(folder, *, preload=False):
    time, glob, groups = BASE.history(folder/f'{CASE}T01', preload=preload)
    steps = np.rint(time / DT).astype(int)
    if (len(time) < STEPS + 2 or not np.array_equal(steps, np.arange(len(steps)))
            or not np.allclose(glob[:, 6], DT, rtol=1e-5, atol=0.)):
        raise ValueError(f'{folder.name}: expected a guard frame and every fixed {DT*1e6:g} us native step')
    return steps*DT, glob, groups


def baseline(folder, refine, threads=1, shared_node_history=False):
    model = threshold.build_model(refine, tilt_deg=float(SMALL['tilt_deg']))
    if not all(threshold.geometry_checks(model)['checks'].values()):
        raise ValueError('The threshold baseline failed the initial geometry checks')
    starter = threshold.build_starter(model)
    if shared_node_history:
        starter, _ = select_shared_history(starter, model)

    def deck(path):
        path.write_text(starter, encoding='ascii', newline='\n')

    start(folder, model, 'baseline', deck, threads=threads, timeout=1800. if refine >= 8 else 300.)


def source_model(folder):
    with np.load(folder/'model.npz', allow_pickle=False) as package:
        return {key: package[key] for key in package.files}


def shared_material_nodes(model):
    source = np.asarray(model['grid'].shape[1:])-1
    target = np.asarray(SMALL['grid'].shape[1:])-1
    step, remainder = np.divmod(source, target)
    if np.any(step < 1) or np.any(remainder):
        raise ValueError('Source grid does not nest the active coarse grid')
    indices = np.r_[model['grid'][:, ::step[0], ::step[1]].ravel(), int(model['master'])]
    if (indices.shape != (MASTER + 1,) or
            not np.allclose(model['initial_m'][indices], SMALL['initial_m'], rtol=0., atol=1e-13) or
            not np.array_equal(model['ground_profile_m'], SMALL['ground_profile_m'])):
        raise ValueError('Material-point mapping or ground profile changed')
    return indices


def source_motion(folder):
    model = source_model(folder)
    indices = shared_material_nodes(model)
    time, glob, groups = read_history(folder)
    state = BASE.channels(groups[4], [1, 2, 4, 5], (indices+1).tolist())
    position = SMALL['initial_m'] + state[..., :2]
    a, b = SMALL['top'][[0, -1]]
    lever = position[:, b] - position[:, a]
    velocity_diff = state[:, b, 2:] - state[:, a, 2:]
    angle = np.unwrap(np.arctan2(lever[:, 1], lever[:, 0]))
    omega = (lever[:, 0]*velocity_diff[:, 1] - lever[:, 1]*velocity_diff[:, 0])/np.sum(lever**2, axis=1)
    generalized_v = np.column_stack((state[:, INDEPENDENT, 2:].reshape(len(time), -1), omega))
    return time, glob, groups, position, state[..., 2:], angle, generalized_v, indices


def select_shared_history(starter, model):
    """Keep native-step motion on the coarse material points and the plate master."""
    factor = (model['grid'].shape[1]-1)//4
    selected = np.r_[model['grid'][:, ::factor, ::factor].ravel(), int(model['master'])]+1
    prefix, blocks = threshold._blocks(starter)
    if sum(block[0] == '/TH/NODE/4' for block in blocks) != 1:
        raise ValueError('Expected exactly one native pad motion history group')
    for i, block in enumerate(blocks):
        if block[0] == '/TH/NODE/4':
            blocks[i] = block[:3]+[BASE.fields(int(node), 0) for node in selected]
    replacement = '\n'.join(prefix + [line for block in blocks for line in block]) + '\n'
    return replacement, selected


def capture_reference(folder, source, threads):
    """Repeat the archived mesh with native-step output on shared material points."""
    model = source_model(source)
    archived = (source/f'{CASE}_0000.rad').read_text(encoding='ascii')
    replacement, selected = select_shared_history(archived, model)
    start(folder, model, 'dense_reference_capture', lambda path: path.write_text(
        replacement, encoding='ascii', newline='\n'), threads=threads, timeout=1800.)

    t_old, old_g, old_out = BASE.history(source/f'{CASE}T01')
    t_new, new_g, new_out = read_history(folder)
    ids = np.rint(t_old/DT).astype(int)
    in_window = ids <= STEPS
    ids = ids[in_window]
    if np.max(abs(t_old[in_window]-t_new[ids])) > 1e-9 or not np.allclose(old_g[:, 6], new_g[0, 6], rtol=1e-5):
        raise ValueError('Archived time samples do not match the dense native clock')
    a = BASE.channels(old_out[4], [1, 2, 4, 5], selected.tolist())[in_window]
    b = BASE.channels(new_out[4], [1, 2, 4, 5], selected.tolist())[ids]
    old_impulse, _, _ = force_packets(t_old, old_out)
    new_impulse, _, _ = force_packets(t_new, new_out)
    delta = a-b
    result = dict(archived_reference=str(source.resolve()), dense_reference=str(folder.resolve()),
                  archived_samples_checked=len(ids), archived_dt_s=float(old_g[0, 6]),
                  requested_threads=threads, selected_material_and_master_nodes=len(selected),
                  peak_same_node_displacement_difference_m=float(np.abs(delta[..., :2]).max()),
                  peak_same_node_velocity_difference_m_s=float(np.abs(delta[..., 2:]).max()),
                  peak_pad_impulse_component_difference_Ns=float(np.abs(old_impulse[in_window]-new_impulse[ids]).max()),
                  changes_to_model='TH/NODE/4 node list only; native step and contact cards retained')
    BASE.write_json(folder/'archive_match.json', result)
    print(json.dumps(result, indent=2), flush=True)


def write_loading(path, values, time, inverse, active=None, *, force_floor=1e-13):
    """Stream every integration knot to the native deck, one DOF at a time."""
    if values.shape != (len(time), len(DOFS)) or not np.isfinite(values).all():
        raise ValueError('Invalid native force/velocity trajectory')
    base = threshold.build_starter(SMALL)
    blocks = ['/TH/NODE/20', 'Master angular velocity', BASE.fields('VRZ'), BASE.fields(MASTER + 1, 0),
              '/TH/RBODY/21', 'Native moment from body slaves', BASE.fields('MZ'), BASE.fields(1)]
    if inverse:
        blocks += ['/TH/NODE/22', 'Inverse translational reaction impulses', BASE.fields('REACX', 'REACY'),
                   *(BASE.fields(int(node)+1, 0) for node in INDEPENDENT)]
    for node in INDEPENDENT:
        blocks += BASE.group(2000 + int(node), f'Independent moving node {node + 1}', [node])
    iid = 10000
    with path.open('w', encoding='ascii', newline='\n') as stream:
        stream.write(base[:base.rfind('/END')] + '\n'.join(blocks) + '\n')
        for col, (node, axis) in enumerate(DOFS):
            signal = values[:, col]
            if not inverse and np.max(np.abs(signal)) <= force_floor:
                continue
            gid, fid = 2000 + node, 4000 + col
            if inverse:
                switches = np.diff(np.r_[False, active[:, col], False].astype(int))
                spans = list(zip(np.flatnonzero(switches == 1), np.flatnonzero(switches == -1)))
                if not spans:
                    continue
            stream.write(f'/FUNCT/{fid}\n{"Target speed" if inverse else "Free applied load"} {axis}, node {node+1}\n')
            np.savetxt(stream, np.column_stack((time, signal)), fmt='%20.12E%20.12E')
            if inverse:
                for a, b in spans:
                    start_time, end_time = max(0., (a-.25)*DT), (b-.5)*DT
                    stream.write(f'/IMPVEL/{iid}\nInverse {axis} on node {node+1}\n')
                    stream.write(BASE.fields(fid, axis, 0, 0, gid, 0, 0)+'\n')
                    stream.write(BASE.numbers(1., 1., start_time, end_time)+'\n')
                    iid += 1
            else:
                stream.write(f'/CLOAD/{fid}\nReplay {axis} on node {node+1}\n')
                stream.write(BASE.fields(fid, axis, 0, 0, gid, '')+BASE.numbers(1., 1.)+'\n')
        stream.write('/END\n')


def inverse(folder, source):
    _, _, _, positions, _, _, speed, _ = source_motion(source)
    # At TT + dt/2 FIXVEL imposes the velocity used by the next step.
    values = speed[1:STEPS+2]
    active = np.ones(values.shape, dtype=bool)
    heel = set(map(int, SMALL['heel_contact_nodes']))
    for col, (node, axis) in enumerate(DOFS):
        if axis == 'Y' and node in heel:
            # The kinematic heel wall stays in charge of the held normal DOF.
            # The penalty-type forefoot stays fully driven during extraction.
            held = (positions[1:STEPS+2, node, 1] <= .35e-6) & (np.abs(values[:, col]) < 2e-5)
            active[:, col] = ~held
    start(folder, SMALL, 'inverse_probe', lambda output: write_loading(
        output, values, (np.arange(len(values))+.5)*DT, True, active))
    np.savez_compressed(folder/'target.npz', target_source=str(source.resolve()), active=active,
                        dof_node_ids=np.array([node+1 for node, _ in DOFS]), dof_axes=np.array([axis for _, axis in DOFS]))
    _, _, _, actual_q, _, _, actual_v, _ = source_motion(folder)
    n = STEPS + 1
    BASE.write_json(folder/'tracking.json', dict(
        target=str(source.resolve()), held_heel_normal_steps=int((~active).sum()),
        position_rms_m=float(vector_rms(actual_q[:n, FREE]-positions[:n, FREE])),
        velocity_component_rms_m_s=float(np.sqrt(np.mean((actual_v[:n, :-3]-speed[:n, :-3])**2))),
        plate_angular_speed_rms_rad_s=float(np.sqrt(np.mean((actual_v[:n, -1]-speed[:n, -1])**2)))))


def extract(source):
    _, _, groups = read_history(source)
    n = STEPS + 1
    planar_j = BASE.channels(groups[22], [620, 621], (INDEPENDENT+1).tolist())[:n].reshape(n, -1)
    rigid_j = BASE.channels(groups[21], [6], [1])[:n, 0, 0]
    omega = BASE.channels(groups[20], [12], [MASTER+1])[:n+1, 0, 0]
    with (source/f'{CASE}_0000.out').open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as listing:
        match = re.search(rb'NEW INERTIA xx yy zz\s+\S+\s+\S+\s+(\S+)', listing)
        if match is None:
            raise ValueError(f'{source}: native Starter did not report rigid-plate inertia')
        inertia_z = float(match.group(1))
    h = np.full(n, DT)
    h[0] *= .5
    forces = np.column_stack((np.diff(planar_j, axis=0, prepend=np.zeros_like(planar_j[:1])),
                              inertia_z*np.diff(omega) - np.diff(rigid_j, prepend=0.))) / h[:, None]
    # TYPE24 is part of the assembled forces before FIXVEL. The reaction above
    # already accounts for that native load and is not adjusted a second time.
    return forces, inertia_z


def force_packets(time, groups):
    impulse = np.zeros((len(time), 2, 2))
    impulse[:, 0, 1] = -BASE.channels(groups[3], [2], [1])[:, 0, 0]
    impulse[:, 1] = -BASE.channels(groups[5], [1, 2], [2])[:, 0]
    impulse -= impulse[:1]
    edges = np.arange(round(END/BASE.FORCE_DT) + 1)*BASE.FORCE_DT
    values = np.stack([np.interp(edges, time, component) for component in impulse.reshape(len(time), 4).T], axis=1)
    forces = (np.diff(values, axis=0)/np.diff(edges)[:, None]).reshape(-1, 2, 2)
    return impulse, edges, forces


def vector_rms(x):
    return np.sqrt(np.mean(np.sum(x*x, axis=-1)))


def hold_loads(values, steps_per_block):
    """Average the replay loads over consecutive native steps at fixed impulse."""
    if not 1 <= steps_per_block <= STEPS:
        raise ValueError('Load hold length must be between one step and the scoring window')
    if steps_per_block == 1:
        return values

    starts = np.arange(0, STEPS, steps_per_block)
    durations = np.full(STEPS, DT)
    durations[0] *= .5
    impulse = np.add.reduceat(values[:STEPS] * durations[:, None], starts, axis=0)
    mean = impulse / np.add.reduceat(durations, starts)[:, None]
    per_step = np.repeat(mean, np.diff(np.r_[starts, STEPS]), axis=0)
    return np.concatenate((per_step, values[STEPS:]), axis=0)


def forward(folder, source, steps_per_block=None):
    if steps_per_block is None:
        steps_per_block = round(DEFAULT_LOAD_UPDATE_S / DT)
        if not np.isclose(steps_per_block * DT, DEFAULT_LOAD_UPDATE_S, rtol=0., atol=1e-12):
            raise ValueError('The native step must divide 2 us, or specify a hold length in native steps')
    values, inertia_z = extract(source)
    values = hold_loads(values, steps_per_block)
    t = np.arange(len(values))*DT
    start(folder, SMALL, 'free_load_replay', lambda output: write_loading(output, values, t, False))
    np.savez_compressed(folder/'applied_load.npz', loads=values, time_s=t,
                        inverse_run=str(source.resolve()), plate_Izz_kg_m2=inertia_z,
                        hold_steps=steps_per_block, hold_interval_s=steps_per_block*DT,
                        node_ids=np.array([node+1 for node, _ in DOFS]), dof=np.array([axis for _, axis in DOFS]))
    audit = audit_forward(folder)
    BASE.write_json(folder/'audit.json', audit)
    print(json.dumps(audit, indent=2), flush=True)


def exposed_polyline_gap(positions, model):
    """Minimum vertical gap from the whole piecewise-linear edge to the ground."""
    ground = model['ground_profile_m']
    grid = model['grid'][1]
    path = np.r_[grid[:0:-1, 0], grid[0], grid[1:, -1]]
    xg, yg = ground.T
    minimum_node, minimum_edge = np.inf, np.inf
    for first in range(0, len(positions), 2048):
        sample = positions[first:first+2048, path]
        ngap = sample[..., 1]-np.interp(sample[..., 0], xg, yg)
        minimum_node = np.minimum(minimum_node, ngap.min())
        minimum_edge = min(minimum_edge, minimum_node)
        for k in range(len(path)-1):
            a, b = sample[:, k], sample[:, k+1]
            dx = b[:, 0]-a[:, 0]
            step = np.divide(xg[None, :]-a[:, 0, None], dx[:, None],
                             out=np.full((len(sample), len(ground)), np.nan), where=np.abs(dx[:, None])>1e-14)
            z = a[:, 1, None]+step*(b[:, 1]-a[:, 1])[:, None]-yg[None, :]
            minimum_edge = min(minimum_edge, float(np.min(np.where((step >= 0.) & (step <= 1.), z, np.inf))))
    return float(minimum_node), minimum_edge


def audit_forward(folder, *, loads=None):
    time, glob, groups, x, v, angle, _, _ = source_motion(folder)
    if loads is None:
        with np.load(folder/'applied_load.npz', allow_pickle=False) as a:
            loads = a['loads']
    values = loads[:STEPS]
    impulse, _, f_contact = force_packets(time, groups)
    n = STEPS+1
    time, glob, x, v, angle = time[:n], glob[:n], x[:n], v[:n], angle[:n]
    mass = BASE.cell_mass(SMALL)
    impulse = impulse[:n]
    dt_impulse = np.full(STEPS, DT)
    dt_impulse[0] *= .5
    applied_force = values[:, :-1].reshape(STEPS, -1, 2).sum(axis=1)
    applied_impulse = np.vstack((np.zeros(2), np.cumsum(applied_force*dt_impulse[:, None], axis=0)))
    p = np.einsum('tnc,n->tc', v-v[:1], mass)
    ext_p = impulse.sum(axis=1)+applied_impulse
    ext_p[:, 1] -= mass.sum()*BASE.GRAVITY*time
    discrepancy = p-ext_p
    q = np.column_stack((x[:, INDEPENDENT].reshape(n, -1), angle))
    load_work = float(np.sum(values*np.diff(q, axis=0)))
    gravity_work = -BASE.GRAVITY*((x[-1, :, 1]-x[0, :, 1]) @ mass)
    energy = glob[:, [0, 1, 7, 9, 10, 11]].sum(axis=1)-glob[:, 8]
    relative_energy = float(np.max(abs(energy-energy[0]))/(.5*mass.sum()*BASE.SPEED**2))
    relative_momentum = float(np.max(np.linalg.norm(discrepancy, axis=1))/(mass.sum()*BASE.SPEED))
    ground_group = groups[7]
    ground_ids = SMALL['terrain_node_ids'].tolist()
    max_ground_motion = np.max([float(np.max(np.abs(BASE.channels(
        dict(ground_group, data=ground_group['data'][first:min(first+2048, n)]), [1, 2, 3, 4, 5, 6], ground_ids))))
        for first in range(0, n, 2048)])
    quad = SMALL['quad']
    jac0 = BASE.corner_jacobians(SMALL['initial_m'], quad)
    min_jac = min(float(np.min(BASE.corner_jacobians(x[k:k+64], quad)/jac0)) for k in range(0, n, 64))
    node_gap, edge_gap = exposed_polyline_gap(x, SMALL)
    heel_gap = float(x[:, SMALL['heel_contact_nodes'], 1].min())
    with (folder/f'{CASE}_0000.rad').open(encoding='ascii') as deck:
        load_cards = [line.strip() for line in deck if line.startswith(('/IMP', '/CLOAD/', '/RWALL/', '/INTER/TYPE24/'))]
    imposed = sum(line.startswith(('/IMPVEL/', '/IMPDISP/', '/IMPACC/')) for line in load_cards)
    wall = sum(line.startswith('/RWALL/') for line in load_cards)
    contact = sum(line.startswith('/INTER/TYPE24/') for line in load_cards)
    ref_bond = np.linalg.norm(x[0, SMALL['top']]-x[0, MASTER], axis=1)
    bond_error = float(np.max(abs(np.linalg.norm(x[:, SMALL['top']]-x[:, MASTER, None], axis=2)-ref_bond)))
    checks = dict(no_imposed_motion=imposed == 0, both_contact_algorithms_present=wall == contact == 1,
                  both_pad_reactions_positive=bool(np.all(f_contact[..., 1].max(axis=0)>1.)),
                  positive_jacobians=min_jac>0., fixed_terrain=bool(max_ground_motion<1e-12),
                  native_mass_constant=bool(np.ptp(glob[:, 5])<1e-10), rigid_bond_geometry=bond_error<1e-7,
                  energy_residual_below_2pct=relative_energy<.02, xy_momentum_residual_below_2pct=relative_momentum<.02,
                  heel_node_gap_above_minus_5um=heel_gap>-5e-6, fore_node_gap_above_minus_5um=node_gap>-5e-6)
    return dict(checks=checks, imposed_motion_cards=imposed, native_rwall_cards=wall, native_type24_cards=contact,
                cload_cards=sum(line.startswith('/CLOAD/') for line in load_cards),
                applied_xy_impulse_Ns=applied_impulse[-1].tolist(), applied_work_estimate_J=load_work,
                estimated_wall_work_J=float(glob[-1,8]-glob[0,8]-gravity_work-load_work),
                max_relative_energy_residual=relative_energy, max_relative_xy_momentum_residual=relative_momentum,
                pad_vertical_peak_N=f_contact[..., 1].max(axis=0).tolist(),
                pad_impulse_xy_Ns=impulse[-1].tolist(), min_heel_node_gap_m=heel_gap,
                min_fore_node_gap_m=node_gap, min_fore_edge_gap_m=edge_gap, minimum_quad_jacobian_ratio=min_jac,
                max_rigid_bond_error_m=bond_error)


def export_comparison(sources, name, stride):
    if STEPS % stride:
        raise ValueError('Output stride must evenly divide the scoring native steps')
    out = ROOT/'figures'/name/'inputs'
    out.mkdir(parents=True, exist_ok=False)
    for label, source in zip(('raw', 'corrected', 'fine'), sources):
        with (source/'receipt.json').open(encoding='utf-8') as stream:
            receipt = json.load(stream)
        t, _, groups, x, v, angle, _, native_ids = source_motion(source)
        gi, ge, force = force_packets(t, groups)
        take = slice(0, STEPS+1, stride)
        a = angle[take]
        c, s = np.cos(a), np.sin(a)
        rotation = np.stack((c, s, -s, c), axis=-1).reshape(-1, 2, 2)
        plate = BASE.PLATE_LOCAL @ rotation + x[take, MASTER, None]
        np.savez_compressed(out/f'{label}.npz', time_s=t[take], nodes_m=x[take, :MASTER],
                            velocity_m_s=v[take, :MASTER], initial_nodes_m=SMALL['initial_m'][:MASTER],
                            pad_grid=SMALL['grid'], plate_m=plate, source_node_ids_zero_based=native_ids[:MASTER],
                            simulated_quad_elements=receipt['elements'], native_step_s=DT,
                            tilt_deg=float(SMALL['tilt_deg']),
                            native_source=str(source.resolve()/f'{CASE}T01'),
                            force_time_s=.5*(ge[1:]+ge[:-1]), force_edges_s=ge,
                            heel_N=force[:, 0, 1], fore_N=force[:, 1, 1])
    print(out, flush=True)


def score(raw, rep, target, output):
    from plot_replay import fine_support_events

    streams = [source_motion(folder) for folder in (raw, rep, target)]
    t = streams[2][0][:STEPS+1]
    _, edges, force = force_packets(streams[2][0], streams[2][2])
    events = fine_support_events(dict(force_edges_s=edges, heel_N=force[:, 0, 1], fore_N=force[:, 1, 1]),
                                 END, threshold=2., minimum_duration_s=.0002)
    if not events['forefoot_intervals_s'] or not events['shared_intervals_s']:
        raise ValueError('F8 history must cover forefoot onset and shared support')
    onset = events['forefoot_intervals_s'][0][0]
    windows = dict(whole=[0., END], front_touch=[onset-.0003, onset+.0006])
    shared = events['shared_intervals_s']
    for i, interval in enumerate(shared, 1):
        windows['shared_support' if len(shared) == 1 else f'shared_support_{i:02d}'] = interval
    report = dict(windows_s=windows, events=events, steps=STEPS+1, dt_s=DT, analysis={})
    for key, (start_time, stop_time) in windows.items():
        sel = (t>=start_time-1e-12) & (t<=stop_time+1e-12)
        result = {}
        for quantity, field in (('displacement', 3), ('native_velocity', 4)):
            c, f, ref = [item[field][:len(t)][sel][:, FREE] for item in streams]
            a, b = float(vector_rms(c-ref)), float(vector_rms(f-ref))
            result[quantity] = dict(raw=a, corrected=b, improves=b<a)
        report['analysis'][key] = result
    node_gap, edge_gap = exposed_polyline_gap(streams[2][3][:STEPS+1], SMALL)
    report.update(projected_target_fore_node_gap_m=node_gap, projected_target_fore_edge_gap_m=edge_gap)
    BASE.write_json(output, report)
    print(json.dumps(report, indent=2), flush=True)


def score_against_checks(raw, corrected, references, output, windows=None):
    from certify_threshold import force_metrics, load_for_comparison, rms_metrics

    clock = np.arange(round(END/20e-6)+1)*20e-6
    original, replay = [load_for_comparison(path, clock, common_refinement=1) for path in (raw, corrected)]
    if windows is None:
        if END != DEFAULT_END or float(SMALL['tilt_deg']) != threshold.TILT_DEG:
            raise ValueError('New landing cases require scoring windows from the F8 target')
        windows = dict(whole=[0., END], front_touch=[.0069, .0078], shared_support=[.0072, .0119])
    for start, stop in windows.values():
        if not 0. <= start < stop <= END + 1e-12:
            raise ValueError('Scoring windows must lie inside the native recording')
    report = dict(clock_s=20e-6, force_bin_s=BASE.FORCE_DT, scores={}, raw=raw.name, corrected=corrected.name,
                  window_intervals_s=windows,
                  interpolation='q and native half-step v sampled separately at the same physical time',
                  force_definition='Vertical native contact force averaged over each bin, computed from cumulative ground reaction impulse')
    for path in references:
        ref = load_for_comparison(path, clock, common_refinement=1)
        if not all(np.allclose(other['initial'], ref['initial'], atol=1e-13, rtol=0.)
                   and np.array_equal(other['ground_profile_m'], ref['ground_profile_m'])
                   for other in (original, replay)):
            raise ValueError('Independent comparison changed material coordinates or terrain')
        scores = {}
        free = ref['free']
        for name, (a, b) in windows.items():
            window = (clock>=a-1e-12) & (clock<=b+1e-12)
            fields = {}
            for key in ('global_q', 'global_v', 'local_q', 'local_v'):
                target = ref[key][window][:, free]
                before, after = [rms_metrics(other[key][window][:, free], target, clock[window])
                                 for other in (original, replay)]
                fields[key] = dict(raw=before, corrected=after, improves=after['rms_error']<before['rms_error'])
            before_force, after_force = [force_metrics(other, ref, clock, a, b, BASE.FORCE_DT)
                                         for other in (original, replay)]
            for pad in ('heel', 'forefoot'):
                before = before_force[pad]['vertical_rms_error_n']
                after = after_force[pad]['vertical_rms_error_n']
                fields[f'{pad}_fy'] = dict(raw={'rms_error': before}, corrected={'rms_error': after},
                                          unit='N', improves=after<before)
            scores[name] = fields
        report['scores'][path.name] = scores
    BASE.write_json(output, report)
    print(json.dumps({ref: {window: {key: [metric['raw']['rms_error'], metric['corrected']['rms_error']]
                                    for key, metric in fields.items()}
                            for window, fields in windows.items()} for ref, windows in report['scores'].items()},
                     indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('baseline', 'capture-reference', 'inverse', 'forward', 'score', 'check-independent', 'export'))
    parser.add_argument('name')
    parser.add_argument('--refine', type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument('--source', type=Path, nargs='+')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--hold-steps', type=int,
                        help='Load-average block length in native steps (default: 2 us; use 1 for native-step replay)')
    parser.add_argument('--tilt-deg', type=float, default=threshold.TILT_DEG)
    parser.add_argument('--end', type=float, default=DEFAULT_END, help='Scoring end time in seconds')
    parser.add_argument('--dt', type=float, default=DEFAULT_DT, help='Native integration step in seconds')
    parser.add_argument('--shared-node-history', action='store_true', help='Keep shared motion nodes in baseline history')
    parser.add_argument('--windows-from', type=Path, help='Native score JSON with F8 contact event windows')
    args = parser.parse_args()
    configure_case(args.tilt_deg, args.end, args.dt)
    folder = RUNS / args.name
    if args.mode == 'baseline':
        baseline(folder, args.refine, args.threads, args.shared_node_history)
    elif args.mode == 'capture-reference':
        capture_reference(folder, args.source[0], args.threads)
    elif args.mode == 'inverse':
        inverse(folder, args.source[0])
    elif args.mode == 'forward':
        forward(folder, args.source[0], args.hold_steps)
    elif args.mode == 'export':
        export_comparison(args.source, args.name, args.stride)
    elif args.mode == 'check-independent':
        windows = None
        if args.windows_from is not None:
            windows = json.loads(args.windows_from.read_text(encoding='utf-8'))['windows_s']
        score_against_checks(args.source[0], args.source[1], args.source[2:], folder/'independent_reference_score.json',
                             windows=windows)
    else:
        score(*args.source, folder/'gate.json')


if __name__ == '__main__':
    main()
