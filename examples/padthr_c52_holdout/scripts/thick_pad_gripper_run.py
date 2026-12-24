"""Run the planar thick-pad gripper with the stock OpenRadioss solver."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.extend(str(ROOT.parent / name) for name in (
    'enclosed_three_disks_b01', 'compliant_insertion_r01'))
from analyze_b01 import channels, node_history
from native_history import history

RADIOSS = ROOT.parents[1] / 'Fortran/OpenRadioss_win64_latest-20260728/OpenRadioss'
CASE = 'TPG01'
PAD_WIDTH = .010
PAD_HEIGHT = .030
THICKNESS = .008
PAD_YOUNG = 1.2e6
PAD_POISSON = .35
FACE_X = .01235
HALF_SIZE = .012
RADIUS = .007
OFFSET = np.array([.00015, .0025])
STROKE = .0018
DRIVE_END = .024
SCORE_END = .029
RUN_END = .02904
DT = 1e-6
HISTORY_DT = 1e-5
FORCE_DT = 5e-5
GAP = 5e-5
LINE_STIFFNESS = 4e7
PAD_GRIDS = {'C': (5, 15), 'F1': (10, 30), 'C_2x6': (2, 6), 'C_2x30': (2, 30)}


def fields(*values, width=10):
    return ''.join(f'{value!s:>{width}}' for value in values)


def group(gid, title, nodes):
    ids = nodes + 1
    return [f'/GRNOD/NODE/{gid}', title, *(fields(*ids[i:i+10]) for i in range(0, len(ids), 10))]


def quads(grid):
    return np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]),
                    axis=-1).reshape(-1, 4)


def rounded_workpiece():
    flat_half = HALF_SIZE - RADIUS
    tangent = flat_half / HALF_SIZE
    axis = np.concatenate((np.linspace(-1, -tangent, 8, endpoint=False),
                           np.linspace(-tangent, tangent, 12, endpoint=False),
                           np.linspace(tangent, 1, 9)))
    square = np.stack(np.meshgrid(axis, axis), axis=-1)
    square_radius = np.max(np.abs(square), axis=-1)
    direction = np.divide(square, square_radius[..., None], out=np.zeros_like(square),
                          where=square_radius[..., None] > 0.)
    arc = np.min(np.abs(direction), axis=-1) > tangent
    corner_rays = direction[arc]
    norm_sq = (corner_rays ** 2).sum(axis=-1)
    projection = flat_half * np.abs(corner_rays).sum(axis=-1)
    boundary = np.full_like(square_radius, HALF_SIZE)
    boundary[arc] = (projection + np.sqrt(projection**2 - norm_sq *
                                          (2 * flat_half**2 - RADIUS**2))) / norm_sq
    core = .4
    radius = np.where(square_radius <= core, HALF_SIZE * square_radius,
                      core * HALF_SIZE + (square_radius - core) / (1. - core) *
                      (boundary - core * HALF_SIZE))
    return direction * radius[..., None] + OFFSET


def mesh(level, pad_grid=None, *, workpiece=None):
    nx, ny = pad_grid if pad_grid is not None else (5 * level, 15 * level)
    y = np.linspace(-PAD_HEIGHT / 2, PAD_HEIGHT / 2, ny + 1)
    coords, cells, parts = [], [], []
    meta = {}
    for side, label, part in ((-1, 'left', 1), (1, 'right', 2)):
        x = np.sort(side * (FACE_X + np.linspace(0, PAD_WIDTH, nx + 1)))
        pad = np.stack(np.meshgrid(x, y), axis=-1)
        grid = sum(map(len, coords)) + np.arange((ny + 1) * (nx + 1)).reshape(ny + 1, nx + 1)
        coords.append(pad.reshape(-1, 2))
        cells.append(quads(grid))
        parts.append(np.full(nx * ny, part))
        meta.update({f'{label}_pad_grid': grid, f'{label}_back_nodes': grid[:, 0 if side < 0 else -1],
                     f'{label}_face_nodes': grid[:, -1 if side < 0 else 0]})
    if workpiece is None:
        workpiece = rounded_workpiece()
    payload = sum(map(len, coords)) + np.arange(workpiece.size // 2).reshape(workpiece.shape[:2])
    coords.append(workpiece.reshape(-1, 2))
    cells.append(quads(payload))
    parts.append(np.full(len(cells[-1]), 3))
    perimeter = np.r_[payload[0], payload[1:, -1], payload[-1, -2::-1], payload[-2:0:-1, 0]]
    return dict(**meta, coords_m=np.round(np.concatenate(coords), 12), elements=np.concatenate(cells),
                element_parts=np.concatenate(parts), payload_outline_nodes=perimeter, payload_nodes=payload.ravel(),
                drive_end_s=DRIVE_END, score_end_s=SCORE_END, mesh_level=level, contact_gap_m=GAP,
                pad_young_pa=PAD_YOUNG, pad_poisson=PAD_POISSON, thickness_m=THICKNESS,
                pad_width_m=PAD_WIDTH, pad_height_m=PAD_HEIGHT, payload_offset_m=OFFSET, jaw_stroke_m=STROKE)


def starter(model, *, case=CASE, title='Thick pads gripping a fixed rounded workpiece'):
    coords, elements, part_ids = (model[key] for key in ('coords_m', 'elements', 'element_parts'))
    ids = np.arange(len(coords))
    both_backs = np.r_[model['left_back_nodes'], model['right_back_nodes']]
    deck = ['#RADIOSS STARTER', '/BEGIN', case, fields(2023, 0), fields('kg', 'm', 's', width=20),
            fields('kg', 'm', 's', width=20), '/TITLE', title,
            '/IOFLAG', fields(1), '/SHFRA/V4']
    payload_modulus = model.get('payload_young_pa', 20e6)
    for mid, name, modulus in ((1, 'Elastic pads', PAD_YOUNG), (2, 'Fixed workpiece', payload_modulus)):
        deck += [f'/MAT/ELAST/{mid}', name, fields(1100., 0, width=20), fields(modulus, PAD_POISSON, width=20),
                 f'/PROP/SHELL/{mid}', 'Planar continuum QBAT', fields(12, 0, 30, 0, 0),
                 fields(.01, .01, .01, 0, 0), fields(0, 1, THICKNESS, .833, 0, 0)]
    deck += ['/NODE', *(fields(i+1) + fields(f'{x:.12E}', f'{y:.12E}', 0, width=20)
                        for i, (x, y) in zip(ids, coords))]
    for pid, name, mid in ((1, 'Left elastic pad', 1), (2, 'Right elastic pad', 1), (3, 'Fixed workpiece', 2)):
        deck += [f'/PART/{pid}', name, fields(mid, mid, 0), f'/SHELL/{pid}']
        deck += [fields(i+1, *(elements[i]+1)) for i in np.flatnonzero(part_ids == pid)]
    for gid, name, nodes in ((101, 'All planar nodes', ids), (102, 'Left backing', model['left_back_nodes']),
                             (103, 'Right backing', model['right_back_nodes']), (104, 'Both backings', both_backs),
                             (105, 'Fixed workpiece', model['payload_nodes'])):
        deck += group(gid, name, nodes)
    deck += ['/BCS/1', 'Out-of-plane and rotations fixed', '   001 111' + fields(0, 101),
             '/BCS/2', 'Backing y fixed', '   010 000' + fields(0, 104),
             '/BCS/3', 'Workpiece x and y fixed', '   110 000' + fields(0, 105),
             '/FUNCT/1', 'Smooth symmetric closing speed']
    drive_times = np.linspace(0., DRIVE_END, 97)
    shape = np.sin(np.pi * drive_times / DRIVE_END) ** 2
    shape[[0, -1]] = 0.
    deck += [fields(f'{t:.12E}', f'{speed:.12E}', width=20) for t, speed in zip(drive_times, shape)]
    end_drive_card = f'{RUN_END + .001:.12E}'
    deck += [fields(end_drive_card, 0., width=20)]
    for iid, sign in ((1, 1), (2, -1)):
        max_speed = sign * 2 * STROKE / DRIVE_END
        deck += [f'/IMPVEL/{iid}', f'Backing {iid} axial velocity', fields(1, 'X', 0, 0, 101+iid, 0, 0),
                 fields(1, f'{max_speed:.12E}', 0, end_drive_card, width=20)]
    deck += ['/SURF/PART/301', 'Fixed workpiece main surface', fields(3)]
    for iid, side in ((1, 'left'), (2, 'right')):
        face = model[f'{side}_face_nodes']
        ky = LINE_STIFFNESS * PAD_HEIGHT / (len(face) - 1)
        for contact_id, nodes, stiffness in ((iid, face[1:-1], ky), (iid+2, face[[0, -1]], ky/2)):
            gid = 200 + contact_id
            deck += group(gid, f'{side} contact nodes {contact_id}', nodes)
            deck += [f'/INTER/TYPE7/{contact_id}', f'{side} pad to workpiece {contact_id}',
                     fields(gid, 301, 1, 0, 0, '', 0, 0, 0, 0),
                     fields(0, 0, 0, width=20), fields(0, 0, 0, 0, width=20) + fields(0, 0),
                     fields(stiffness, 0, GAP, 0, 0, width=20),
                     fields('000', '', '', 0) + fields(1e-30, 0, 0, width=20),
                     fields(0, 0) + fields(0, width=20) + fields(0, 0, 0) + fields(0, width=20) + fields(0)]
    deck += ['/TH/PART/1', 'Part energy and mass', fields('IE', 'KE', 'MASS', 'HE'), fields(1, 2, 3),
             '/TH/INTER/2', 'Independent contact impulses', fields('FNX', 'FNY', 'FNZ'), fields(1, 2, 3, 4),
             '/TH/NODE/4', 'Native planar node motion', fields('DX', 'DY', 'VX', 'VY'),
             *(fields(i+1, 0) for i in ids),
             '/TH/NODE/5', 'Backing axial reaction impulses', fields('REACX'),
             *(fields(i+1, 0) for i in both_backs), '/END', '']
    return '\n'.join(deck)


def engine(dt=DT, *, case=CASE):
    return '\n'.join(['#RADIOSS ENGINE', f'/RUN/{case}/1', fields(f'{RUN_END:.12E}', width=20),
                      '/VERS/2023', '/PRINT/1000', '/DT/NODA/STOP', fields(.67, 1e-10, width=20) + fields(0),
                      '/DTIX', fields(f'{dt:.12E}', f'{dt:.12E}', width=20),
                      '/TFILE/4', fields(f'{HISTORY_DT:.12E}', width=20), ''])


def corner_jacobians(position, elements):
    points = position[..., elements, :]
    edges = np.roll(points, -1, axis=-2) - points
    following = np.roll(edges, -1, axis=-2)
    return edges[..., 0] * following[..., 1] - edges[..., 1] * following[..., 0]


def max_nodal_overlap(position, model):
    """Check secondary-node penetration into the convex workpiece outline."""
    outline = model['coords_m'][model['payload_outline_nodes']]
    edges = np.roll(outline, -1, axis=0) - outline
    normals = np.column_stack((-edges[:, 1], edges[:, 0])) / np.linalg.norm(edges, axis=-1)[:, None]
    offsets = np.einsum('ij,ij->i', outline, normals)
    pad_nodes = np.r_[model['left_pad_grid'].ravel(), model['right_pad_grid'].ravel()]
    return max(0., max(float((np.einsum('tni,ei->tne', position[i:i+32, pad_nodes], normals) -
                              offsets).min(axis=-1).max())
                       for i in range(0, len(position), 32)))


def export(folder, model, *, write_trajectory=True, case=CASE, expected_dt=DT):
    t, globals_, groups = history(folder / f'{case}T01')
    all_nodes = np.arange(1, len(model['coords_m']) + 1)
    native = node_history(groups[4], all_nodes)
    position = model['coords_m'] + native[..., :2]
    velocity = native[..., 2:4]
    dt = globals_[:, 6]
    if t[-1] - dt[-1] / 2 < SCORE_END:
        raise ValueError('Native displacements and staggered velocities must cover the whole hold')
    edge_times = np.arange(round(SCORE_END / FORCE_DT) + 1) * FORCE_DT
    impulse = channels(groups[2], [1, 2, 3], [1, 2, 3, 4])[:, :, :2]
    impulse = impulse[:, :2] + impulse[:, 2:]
    sampled = np.empty((len(edge_times), 2, 2))
    for side in range(2):
        for axis in range(2):
            sampled[:, side, axis] = np.interp(edge_times, t, impulse[:, side, axis])
    forces = np.diff(sampled, axis=0) / FORCE_DT
    axial = np.abs(forces[..., 0])
    jac0 = corner_jacobians(model['coords_m'], model['elements'])
    min_ratio = min(float((corner_jacobians(position[i:i+64], model['elements']) / jac0).min())
                    for i in range(0, len(t), 64))
    nodal_overlap = max_nodal_overlap(position, model)
    backs = np.r_[model['left_back_nodes'], model['right_back_nodes']]
    final_back_dx = native[-1, backs, 0]
    final_dx_error = np.abs(final_back_dx - np.repeat([STROKE, -STROKE],
                          [len(model['left_back_nodes']), len(model['right_back_nodes'])])).max()
    reactions = channels(groups[5], groups[5]['codes'], (backs+1).tolist())[..., 0]
    backing_work = float(np.sum(np.diff(reactions, axis=0) * .5 *
                                (velocity[:-1, backs, 0] + velocity[1:, backs, 0])))
    balance = globals_[:, [0, 1, 7, 9, 10, 11]].sum(axis=1) - globals_[:, 8]
    residual = float(np.abs(balance - balance[0]).max())
    peak_work = float(np.abs(globals_[:, 8]).max())
    final_work = float(globals_[-1, 8])
    rigid_motion = float(np.abs(native[:, model['payload_nodes'], :]).max())
    backing_y = float(np.abs(native[:, backs, 1]).max())
    mass_change = float(np.ptp(channels(groups[1], [6], [1, 2, 3])[..., 0], axis=0).max())
    hold = edge_times[:-1] >= DRIVE_END - 1e-12
    checks = dict(positive_jacobian=min_ratio > 0., nodal_overlap_below_20um=nodal_overlap <= 2e-5,
                  fixed_payload=rigid_motion <= 1e-10, backing_bcs=backing_y <= 1e-10 and final_dx_error <= 2e-7,
                  constant_mass=mass_change <= 1e-12,
                  actual_fixed_dt=np.allclose(dt, expected_dt, rtol=1e-3, atol=0.),
                  energy_balance=peak_work > 0. and residual <= .02 * peak_work,
                  backing_work=abs(backing_work - final_work) <= .02 * peak_work,
                  finite=np.isfinite(native).all() and np.isfinite(forces).all(),
                  touches_both_sides_in_hold=np.min(axial[hold]) > .1, no_initial_calculated_force=axial[0].max() < .01)
    if write_trajectory:
        np.savez_compressed(folder / 'trajectory.npz', **model, time_s=t, position_m=position,
                            velocity_m_s=velocity, velocity_time_s=np.maximum(0., t - .5 * dt),
                            actual_dt_s=dt, force_interval_edges_s=edge_times,
                            force_time_s=(edge_times[:-1] + edge_times[1:]) * .5,
                            contact_by_side_n=axial, contact_force_xy_n=forces)
    return dict(physical_checks={key: bool(value) for key, value in checks.items()},
                actual_dt_range_s=[float(dt.min()), float(dt.max())], last_saved_time_s=float(t[-1]),
                minimum_saved_corner_jacobian_ratio=min_ratio, max_geometric_pad_node_overlap_m=nodal_overlap,
                backing_work_j=backing_work, native_external_work_j=final_work,
                peak_external_work_j=peak_work, energy_residual_j=residual, part_mass_change_kg=mass_change,
                backing_final_stroke_error_m=float(final_dx_error), max_backing_y_displacement_m=backing_y,
                max_payload_dof_motion=rigid_motion, hold_min_force_n=axial[hold].min(axis=0).tolist(),
                peak_force_n=axial.max(axis=0).tolist())


def execute(folder, executable, args, logfile, *, timeout=300):
    env = os.environ.copy()
    env.update(OPENRADIOSS_PATH=str(RADIOSS), RAD_CFG_PATH=str(RADIOSS / 'hm_cfg_files'),
               RAD_H3D_PATH=str(RADIOSS / 'extlib/h3d/lib/win64'), KMP_STACKSIZE='400m', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1')
    library_paths = ('exec', 'extlib/hm_reader/win64', 'extlib/intelOneAPI_runtime/win64', 'extlib/h3d/lib/win64')
    env['PATH'] = os.pathsep.join([*(str(RADIOSS / item) for item in library_paths), env['PATH']])
    command = [str(RADIOSS / 'exec' / executable), *args]
    start = perf_counter()
    with (folder / logfile).open('wb') as stream:
        subprocess.run(command, cwd=folder, env=env, stdout=stream,
                       stderr=subprocess.STDOUT, check=True, timeout=timeout)
    seconds = perf_counter() - start
    print(f'{folder.name} {logfile}: {seconds:.2f} s', flush=True)
    return seconds


def verify_starter(folder, case=CASE):
    starter_listing = (folder / f'{case}_0000.out').read_text(encoding='ascii', errors='replace')
    if re.findall(r'(\d+) ERROR\(S\)', starter_listing)[-1:] != ['0']:
        raise RuntimeError('OpenRadioss Starter did not report zero errors')
    return starter_listing


def save_receipt(folder, name, model, timings, *, recheck=False, case=CASE, dt=DT):
    starter_listing = verify_starter(folder, case)
    log = (folder / f'{case}_0001.out').read_text(encoding='ascii', errors='replace')
    if 'NORMAL TERMINATION' not in log:
        raise RuntimeError('OpenRadioss Engine did not report normal termination')
    final_cycle = int(re.findall(r'TOTAL NUMBER OF CYCLES\s*:\s*(\d+)', log)[-1])
    audit = export(folder, model, write_trajectory=not recheck, case=case, expected_dt=dt)
    audit['physical_checks']['expected_cycle_count'] = abs(final_cycle - round(RUN_END / dt)) <= 1
    audit['physical_checks']['no_contact_deactivation_warning'] = not bool(re.search(
        r'WARNING[^\n]*DEACTIVAT|DEACTIVATED\s+(?:SECONDARY|SLAVE)', starter_listing + log, re.IGNORECASE))
    files = (f'{case}_0000.rad', f'{case}_0001.rad', 'mesh.npz', 'trajectory.npz', f'{case}T01')
    hashes = {}
    for name_on_disk in files:
        digester = hashlib.sha256()
        with (folder / name_on_disk).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digester.update(block)
        hashes[name_on_disk] = digester.hexdigest()
    if recheck:
        old_hashes = json.loads((folder / 'receipt.json').read_text(encoding='utf-8'))['source_hashes']
        if any(hashes[key] != value for key, value in old_hashes.items()):
            raise ValueError('An existing run artifact has changed since export')
    ny, nx = np.array(model['left_pad_grid'].shape) - 1
    receipt = dict(case=case, mesh=name, pad_elements_per_side=[int(nx), int(ny)],
                   requested_dt_s=dt,
                   status='solved' if all(audit['physical_checks'].values()) else 'audit_failed',
                   final_cycle=final_cycle, **timings,
                   engine_reported_seconds=float(re.findall(r'ELAPSED TIME\s*=\s*([\d.]+) s', log)[-1]),
                   starter_warning_ids=sorted(set(re.findall(r'WARNING ID\s*:\s*(\d+)', starter_listing))),
                   source_hashes=hashes, **audit)
    (folder / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    if receipt['status'] != 'solved':
        raise RuntimeError(f'Physical checks failed: {audit["physical_checks"]}')
    print(f'{folder.name} audited: {receipt["peak_force_n"]} N peak', flush=True)


def run_model(name, folder, model, *, case=CASE, dt=DT, title='Thick pads gripping a fixed rounded workpiece'):
    if np.min(corner_jacobians(model['coords_m'], model['elements'])) <= 0.:
        raise ValueError('Invalid Q4 connectivity')
    folder.mkdir(parents=True, exist_ok=False)
    start_deck = folder / f'{case}_0000.rad'
    engine_deck = folder / f'{case}_0001.rad'
    start_deck.write_bytes(starter(model, case=case, title=title).encode('ascii'))
    engine_deck.write_bytes(engine(dt, case=case).encode('ascii'))
    np.savez(folder / 'mesh.npz', **model)
    start = execute(folder, 'starter_win64.exe', ['-i', start_deck.name, '-np', '1'], 'starter.log')
    verify_starter(folder, case)
    speed = execute(folder, 'engine_win64.exe', ['-i', engine_deck.name, '-norst'], 'engine.log')
    save_receipt(folder, name, model, dict(starter_seconds=start, engine_seconds=speed), case=case, dt=dt)


def run(name, folder):
    model = mesh(2 if name == 'F1' else 1, PAD_GRIDS[name])
    run_model(name, folder, model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh', choices=PAD_GRIDS)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--recheck', action='store_true', help='Audit an existing native run without solving again')
    args = parser.parse_args()
    folder = (args.output or ROOT / 'runs' / args.mesh).resolve()
    if args.recheck:
        saved = json.loads((folder / 'receipt.json').read_text(encoding='utf-8'))
        if saved['mesh'] != args.mesh:
            raise ValueError('Requested mesh differs from the existing receipt')
        with np.load(folder / 'mesh.npz', allow_pickle=False) as model:
            timings = {key: saved[key] for key in ('starter_seconds', 'engine_seconds')}
            save_receipt(folder, args.mesh, dict(model), timings, recheck=True)
    else:
        run(args.mesh, folder)
