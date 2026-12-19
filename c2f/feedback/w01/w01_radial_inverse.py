"""Restrict a frozen R2 target and invert its original clock on the W01 R1 mesh."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np

from prepare_w01_speed_target import drive_cards
from run_reference_feedback import sha256
from run_w01_speed_references import CORE, REPO, add_import_paths


add_import_paths(REPO)
from audit_native_v02 import DOF_DTYPE, NODE_DTYPE, audit_target, expected_active, mapping, open_forces, open_target
from audit_probe_labels_streamed_v02 import audit as audit_labels
from force_table_from_capture import native_damping
from interval_labels_w01 import _edges, _mask
from prepare_labels import add_impulse
from prepare_target_w01 import node_map, topology
from read_capture_native import read_capture


STEP = 2.5e-7
BIN_S = 2e-6
CHUNK = 2048
TARGET = 'w01_target.bin'
LABELS = 'correction_native.bin'
TARGET_AUDIT = 'target_audit.json'
LABEL_AUDIT = 'label_audit.json'
INDEPENDENT = 'independent_audit.json'
STARTER = 'CONTACT_0000.rad'
RESTART = 'CONTACT_0000_0001.rst'
MAPPING = 'node_mapping.csv'
GEOMETRY = 'geometry.json'
W01_OUTPUT = Path('F:/' if os.name == 'nt' else '/mnt/f/')/'Coarse-to-Fine/W01-C2F'
REFERENCE = REPO/'FEM/v016_learning/wheel_obstacle_w01/reference_v03'


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def artifact(path):
    return dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=sha256(path))


def get_geometry(folder, radial=None):
    meta = load_json(folder/GEOMETRY)
    if radial is None:
        radial = meta['radial_elements']
    if radial not in (1, 2):
        raise ValueError(f'Expected a C64R1 or C64R2 grid in {folder}')
    level = f'C64R{radial}'
    moving = (radial+1)*64+1
    if ((meta['level'], meta['radial_elements'], meta['angular_elements'], meta['nodes'], meta['dt_cap_s'])
            != (level, radial, 64, moving+210, STEP)
            or len(meta['selected_nodes']) != moving or len(expected_active(meta)) != radial*128+1):
        raise ValueError(f'Expected the native quarter-microsecond {level} grid in {folder}')
    return meta


def get_speed(folder, meta):
    speed = float(drive_cards(folder/STARTER)[1][0])
    if 'drive_speed_mps' in meta and meta['drive_speed_mps'] != speed:
        raise ValueError(f'W01 metadata and Starter drive speeds differ: {folder}')
    return speed


def deck_coordinates(deck, meta):
    lines = deck.read_text(encoding='ascii').splitlines()
    first = lines.index('/NODE')+1
    stop = next(index for index in range(first, len(lines)) if lines[index].startswith('/'))
    coordinates = {}
    for line in lines[first:stop]:
        node, x, y, z = line.split()
        external = int(node)
        position = np.asarray([float(x), float(y)])
        if external in coordinates or not np.isfinite(position).all() or float(z) != 0.:
            raise ValueError(f'Invalid planar Starter node {external} in {deck}')
        coordinates[external] = position
    if len(coordinates) != meta['nodes']:
        raise ValueError(f'Starter node list is incomplete: {deck}')
    return coordinates


def target_layout(source, source_meta, coarse, coarse_meta, frozen):
    source_xy = node_map(source, source_meta)
    coarse_xy = deck_coordinates(coarse/STARTER, coarse_meta)
    has_mapping = (coarse/MAPPING).is_file()
    if has_mapping:
        actual_xy = node_map(coarse, coarse_meta)
        if actual_xy.keys() != coarse_xy.keys():
            raise ValueError('The C64R1 deck and native mapping have different external IDs')
        np.testing.assert_allclose([actual_xy[node] for node in coarse_xy], list(coarse_xy.values()),
                                   atol=1e-12, rtol=0.)
        coarse_xy = actual_xy
    source_ring, _, source_road, source_hub = topology(source_meta, source_xy)
    coarse_ring, coarse_inner, coarse_road, coarse_hub = topology(coarse_meta, coarse_xy)
    source_nodes = np.r_[source_ring[::2].ravel(), source_road, source_hub]
    coarse_nodes = np.r_[coarse_ring.ravel(), coarse_road, coarse_hub]
    np.testing.assert_allclose([source_xy[node] for node in source_nodes], [coarse_xy[node] for node in coarse_nodes],
                               atol=1e-12, rtol=0., err_msg='R1 and R2 material or road coordinates differ')
    if not np.array_equal(coarse_meta['selected_nodes'], np.r_[coarse_ring.ravel(), coarse_hub]):
        raise ValueError('C64R1 observer order does not match the inner ring, outer ring, and hub')
    source_curve, source_speeds = drive_cards(source/STARTER)
    coarse_curve, coarse_speeds = drive_cards(coarse/STARTER)
    np.testing.assert_array_equal(source_curve, coarse_curve)
    np.testing.assert_array_equal(source_speeds, coarse_speeds)
    if ('drive_speed_mps' in coarse_meta and coarse_meta['drive_speed_mps'] != coarse_speeds[0]):
        raise ValueError('C64R1 metadata speed differs from its Starter drive')
    for key in ('pressure_scale', 'preload_damping_alpha_y_s_inv', 'damping_stop_s',
                'drive_start_s', 'drive_ramp_end_s'):
        if source_meta[key] != coarse_meta[key]:
            raise ValueError(f'R1 and R2 change a frozen physical input: {key}')

    source_by_coarse = dict(zip(coarse_nodes, source_nodes))
    source_slots = {int(node): index for index, node in enumerate(frozen['moving']['external'])}
    road, inner = set(coarse_road), set(coarse_inner)
    header = np.array([(node, 0 if node in road else 2 if node in inner else 3 if node == coarse_hub else 1,
                        *coarse_xy[node]) for node in sorted(coarse_xy)], dtype=NODE_DTYPE)
    moving = header[header['role'] != 0]
    slots = np.asarray([source_slots[source_by_coarse[node]] for node in moving['external']])
    np.testing.assert_array_equal(frozen['moving']['role'][slots], moving['role'])
    return header, moving, slots, float(coarse_speeds[0]), has_mapping


def audit_projected(path, coarse, header, has_mapping):
    if has_mapping:
        return audit_target(path, coarse), 'native_node_mapping'
    # Starter external coordinates suffice for the kinematics audit. Internal
    # IDs and actual native masses are checked against the probe's real map later.
    with tempfile.TemporaryDirectory(prefix='deck_audit_', dir=path.parent) as temporary:
        grounded = Path(temporary)
        shutil.copyfile(coarse/GEOMETRY, grounded/GEOMETRY)
        with (grounded/MAPPING).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('external_id', 'internal_id', 'mass', 'x', 'y'))
            for index, row in enumerate(header, start=1):
                writer.writerow((int(row['external']), index, '', row['x0'], row['y0']))
        return audit_target(path, grounded), 'starter_external_coordinates'


def project(source_target, source_audit, source_coarse, coarse, out, end_s=None):
    source_meta, coarse_meta = get_geometry(source_coarse, 2), get_geometry(coarse, 1)
    certificate = load_json(source_audit)
    if (certificate.get('schema') not in ('w01-native-target-independent-v2', 'w01-exact-prescribed-constraints-patch-v2')
            or certificate.get('passed') is not True or not all(certificate.get('checks', {}).values())
            or certificate.get('active_dofs') != 257 or certificate.get('bytes') != source_target.stat().st_size):
        raise ValueError('Expected the passed frozen exact C64R2 target receipt')
    frozen = open_target(source_target, source_meta, mapping(source_coarse))
    frames = frozen['frames']
    stated_count = certificate.get('position_records', certificate.get('record_count'))
    if stated_count != len(frames) or frames[0]['tt'] != 0. or frames[0]['dt1'] != 0.:
        raise ValueError('Frozen target extent or first native half-cell does not match its receipt')
    capture = frozen['capture']
    if end_s is not None:
        if not np.isfinite(end_s) or end_s <= STEP or end_s > frames['tt'][-1]+1e-12:
            raise ValueError('The requested capture prefix is outside the frozen target')
        # Include the cycle nominally on the requested boundary even when the
        # native accumulated clock places it a fraction of a picosecond off it.
        capture = min(capture, int(np.floor(end_s/STEP+1e-7))+1)
    header, moving, slots, speed, has_mapping = target_layout(source_coarse, source_meta, coarse, coarse_meta, frozen)
    prefix = struct.pack('<8siiqq', b'W01NAT2\0', len(header), len(moving), capture+1, capture)+header.tobytes()
    frame_type = np.dtype([*frames.dtype.descr[:-1], ('data', '<f8', (len(moving), 6))], align=False)
    previous_time = None
    first_source = hashlib.sha256(frozen['header'])
    output = hashlib.sha256(prefix)
    out.mkdir(parents=True, exist_ok=False)
    partial = out/(TARGET+'.part')
    with source_target.open('rb') as incoming, partial.open('xb') as stream:
        incoming.seek(frozen['offset'])
        stream.write(prefix)
        for start in range(0, len(frames), CHUNK):
            count = min(CHUNK, len(frames)-start)
            raw = incoming.read(count*frames.dtype.itemsize)
            if len(raw) != count*frames.dtype.itemsize:
                raise ValueError('Frozen source target was truncated during the sequential read')
            first_source.update(raw)
            if start > capture:
                continue
            block = np.frombuffer(raw, dtype=frames.dtype)[:capture+1-start]
            np.testing.assert_array_equal(block['cycle'], np.arange(start, start+len(block)))
            np.testing.assert_array_equal(block['dt2'], STEP)
            if ((previous_time is not None and abs(block['tt'][0]-previous_time-STEP) > 2e-14)
                    or not np.allclose(np.diff(block['tt']), STEP, atol=2e-14, rtol=0.)):
                raise ValueError('Native quarter-step source clock is not consecutive')
            previous_time = block['tt'][-1]
            restricted = np.empty(len(block), dtype=frame_type)
            for key in frame_type.names[:-1]:
                restricted[key] = block[key]
            restricted['data'] = block['data'][:, slots]
            packed = restricted.tobytes()
            stream.write(packed)
            output.update(packed)
        if incoming.read(1) or first_source.hexdigest() != certificate['sha256']:
            raise ValueError('Frozen source target SHA-256 or extent changed')
    audit, mapping_source = audit_projected(partial, coarse, header, has_mapping)
    if not audit['passed'] or audit['sha256'] != output.hexdigest():
        raise ValueError('The C64R1 restriction failed its independent kinematics audit')
    target_path = out/TARGET
    partial.rename(target_path)
    audit.update(target=str(target_path.resolve()), source_target=dict(path=str(source_target),
                 sha256=first_source.hexdigest(), bytes=certificate['bytes']), source_audit=artifact(source_audit),
                 source_geometry=artifact(source_coarse/GEOMETRY), coarse_geometry=artifact(coarse/GEOMETRY),
                 coarse_starter=artifact(coarse/STARTER), speed_m_s=speed, geometry_check_source=mapping_source,
                 source_moving_external_ids=frozen['moving']['external'][slots].tolist(),
                 coarse_moving_external_ids=moving['external'].tolist(), native_dt_s=STEP,
                 required_probe_end_s=.5*(audit['last_capture_tt_s']+audit['ghost_position_tt_s']),
                 operation='Bitwise restriction of R2 inner/outer rings and hub including native half-step state and ghost')
    write_json(out/TARGET_AUDIT, audit)
    return audit


def generate_labels(probe, target, out, source_coarse=None):
    meta = get_geometry(probe)
    active_count = len(expected_active(meta))
    raw_mapping = mapping(probe)
    target_audit = load_json(target.parent/TARGET_AUDIT)
    frozen = open_target(target, meta, raw_mapping)
    status = load_json(probe/'status.json')
    restart = artifact(probe/RESTART)
    starter = artifact(probe/STARTER)
    speed = get_speed(probe, meta)
    if meta['level'] == 'C64R2' and source_coarse is None:
        source_coarse = target.parent.parent/'coarse_r2'
    if (target_audit['schema'] != 'w01-native-target-independent-v2' or not target_audit['passed']
            or not all(target_audit['checks'].values()) or meta.get('campaign_role') == 'test'
            or target_audit['capture_cells'] != frozen['capture'] or target_audit['active_dofs'] != active_count
            or target_audit.get('speed_m_s', speed) != speed
            or status['phase'] != 'complete' or status['input_sha256']['w01_target_native.bin'] != target_audit['sha256']
            or status['input_sha256'][STARTER] != starter['sha256']
            or (meta['level'] == 'C64R1' and 'coarse_starter' not in target_audit)
            or target_audit.get('coarse_starter', starter)['sha256'] != starter['sha256']
            or target_audit.get('coarse_restart', restart)['sha256'] != restart['sha256']
            or status['input_sha256'][RESTART] != restart['sha256']):
        raise ValueError(f'Completed native probe does not bind the approved {meta["level"]} target and Starter')
    if source_coarse is not None:
        source_meta = get_geometry(source_coarse, meta['radial_elements'])
        if (source_meta.get('campaign_role') == 'test' or get_speed(source_coarse, source_meta) != speed
                or sha256(source_coarse/STARTER) != starter['sha256']
                or sha256(source_coarse/RESTART) != restart['sha256']):
            raise ValueError('The probe did not reuse its original same-speed raw Starter and restart')
    ids, internal, capture, evidence = read_capture(probe, meta, chunk_size=CHUNK)
    with capture.stream, capture.panel:
        if len(capture) != frozen['capture'] or capture.first_frame['dt2'] != STEP:
            raise ValueError('Native capture extent or integration step differs from the prescribed target')
        nodes, axes = np.where(_mask(ids, meta['wheel_nodes'], meta['hub_id'],
                                     meta['hub_secondary_nodes'], meta['fixed_road_nodes']))
        mass = capture.first_frame['data'][nodes, 0]
        dofs = np.empty(len(nodes), dtype=DOF_DTYPE)
        hub = ids[nodes] == meta['hub_id']
        if len(nodes) != active_count or not np.isfinite(mass).all() or np.any(mass <= 0.) or int(hub.sum()) != 1:
            raise ValueError(f'Invalid {meta["level"]} mass or active DOF map')
        dofs['external'], dofs['internal'], dofs['axis'], dofs['mass'] = ids[nodes], internal[nodes], axes, mass
        dofs['role'] = np.where(hub, 3, 1)
        hy = int(np.flatnonzero(hub)[0])
        alpha, damp_start, damp_stop = native_damping(probe, meta)
        prefix = struct.pack('<8siiq', b'W01NCF2\0', meta['nodes'], len(dofs), len(capture))+dofs.tobytes()
        frame_type = np.dtype([*capture.dtype.descr[:-1], ('force', '<f8', (len(dofs),))], align=False)
        digest = hashlib.sha256(prefix)
        residual = np.zeros(len(dofs))
        peak_force, closure, recurrence = 0., 0., 0.
        out.mkdir(parents=True, exist_ok=False)
        path = out/LABELS
        with path.open('xb') as stream:
            stream.write(prefix)
            for block in capture.blocks():
                tt, d1, d2 = (block[name] for name in ('tt', 'dt1', 'dt2'))
                h = (d1+d2)/2
                data = block['data']
                if not np.isfinite(data).all() or np.any(h <= 0.) or not np.all(d2 == STEP):
                    raise ValueError('Invalid native captured state or cell step')
                np.testing.assert_allclose(data[:, nodes, 0], np.broadcast_to(mass, (len(block), len(dofs))),
                                           rtol=1e-12, atol=1e-15)
                f_native, vm, vp = (data[:, nodes, field+axes] for field in (1, 3, 5))
                delta = vp-vm
                momentum = delta*mass
                prior = h[:, None]*f_native
                alpha_active = alpha*((tt >= damp_start) & (tt <= damp_stop))
                damping = np.zeros_like(momentum)
                damping[:, hy] = -mass[hy]*alpha_active*(h*vm[:, hy]+.5*d1*delta[:, hy])
                force = (momentum-prior-damping)/h[:, None]
                if not np.isfinite(force).all():
                    raise ValueError('Nonfinite native inverse force')
                error = momentum-(prior+h[:, None]*force+damping)
                residual += error.sum(axis=0)
                closure = max(closure, float(np.max(np.abs(error))))
                acceleration = (f_native+force)/mass
                acceleration[:, hy] = (acceleration[:, hy]-alpha_active*vm[:, hy])/(1+.5*d1*alpha_active)
                recurrence = max(recurrence, float(np.max(np.abs(vm+h[:, None]*acceleration-vp))))
                peak_force = max(peak_force, float(np.max(np.abs(force))))
                record = np.empty(len(block), dtype=frame_type)
                for key in frame_type.names[:-1]:
                    record[key] = block[key]
                record['force'] = force
                packed = record.tobytes()
                stream.write(packed)
                digest.update(packed)
        if not capture.finished or recurrence > 1e-10 or closure > 1e-12:
            raise ValueError('The native force reconstruction did not close')

    label_audit = dict(**evidence, schema='w01-native-cell-labels-v2', force_table=str(path.resolve()),
                       force_table_bytes=path.stat().st_size, force_table_sha256=digest.hexdigest(),
                       capture_sha256=capture.capture_hash.hexdigest(), active_dofs=len(dofs),
                       native_cells=len(capture), native_dt_s=STEP, first_cell_width_s=STEP/2,
                       averaging=False, zero_force_control=False, damping_alpha_s_inv=alpha,
                       damping_interval_s=[damp_start, damp_stop], max_abs_force_n=peak_force,
                       max_cell_momentum_residual_ns=closure, max_reconstructed_velocity_error_mps=recurrence,
                       total_balance_max_residual_ns=float(np.max(np.abs(residual))), source_sha256=sha256(Path(__file__)))
    write_json(out/LABEL_AUDIT, label_audit)
    independent = audit_labels(probe, path, target, target.parent/TARGET_AUDIT, out/LABEL_AUDIT, chunk=CHUNK)
    independent.update(speed_m_s=speed, coarse_starter=starter, coarse_restart=restart,
                       probe_status=artifact(probe/'status.json'), grid=meta['level'])
    write_json(out/INDEPENDENT, independent)
    if not independent['passed']:
        raise ValueError('Independent native target and label verification failed')
    return independent


def bin_labels(coarse, labels, out):
    meta = get_geometry(coarse)
    frozen = open_forces(labels, b'W01NCF2\0', meta, mapping(coarse))
    provenance = load_json(labels.parent/INDEPENDENT)
    active_count = len(frozen['dofs'])
    if (not provenance['passed'] or not all(provenance['checks'].values())
            or provenance['native_cells'] != len(frozen['frames']) or provenance['active_dofs'] != active_count):
        raise ValueError(f'Only independently verified {meta["level"]} labels can be binned')
    last = frozen['frames'][-1]
    end = float(last['tt']+last['dt2']/2)
    edges = _edges(end, BIN_S, 1e-14)
    impulse = np.zeros((len(edges)-1, len(frozen['dofs'])))
    total = np.zeros(impulse.shape[1])
    digest = hashlib.sha256(frozen['header'])
    previous_right = None
    for start in range(0, len(frozen['frames']), CHUNK):
        block = frozen['frames'][start:start+CHUNK]
        digest.update(block.tobytes())
        left, right = block['tt']-.5*block['dt1'], block['tt']+.5*block['dt2']
        if (not np.isfinite(block['force']).all() or np.any(block['dt2'] != STEP)
                or (previous_right is None and (left[0] != 0. or block['dt1'][0] != 0.))
                or (previous_right is not None and abs(left[0]-previous_right) > 2e-14)
                or np.max(np.abs(left[1:]-right[:-1]), initial=0.) > 2e-14):
            raise ValueError('Invalid or discontinuous native residual force clock')
        np.testing.assert_array_equal(block['cycle'], np.arange(start, start+len(block)))
        previous_right = right[-1]
        total += np.sum(.5*(block['dt1']+block['dt2'])[:, None]*block['force'], axis=0)
        add_impulse(impulse, block, edges, block['force'])
    if digest.hexdigest() != provenance['labels']['sha256']:
        raise ValueError('Native residual force SHA-256 differs from its independent audit')
    balance = float(np.max(np.abs(impulse.sum(axis=0)-total)))
    if balance > 1e-8:
        raise ValueError('Averaging changed native force impulse beyond rounding tolerance')
    folder = out/'avg2us'
    folder.mkdir(parents=True, exist_ok=False)
    table = folder/'interval_table.npz'
    np.savez(table, edges_s=edges, force_n=impulse/np.diff(edges)[:, None])
    report = dict(source_sha256=digest.hexdigest(), interval_table=artifact(table),
                  target_sha256=provenance['target']['sha256'], averaging_interval_s=BIN_S,
                  native_cells=len(frozen['frames']), active_dofs=active_count, bins=len(impulse),
                  coverage_end_s=end, total_impulse_roundoff_max_ns=balance,
                  operation='Native velocity-cell impulses split by exact overlap into physical-time bins')
    write_json(folder/LABEL_AUDIT, report)
    receipt = dict(native=dict(path=str(labels.resolve()), sha256=digest.hexdigest(), averaging_interval_s=None), avg2us=report)
    write_json(out/'labels.json', receipt)
    return receipt


def adopt_file(source, destination, expected_sha):
    """Bind an immutable input by hard link, or copy and hash across volumes."""
    if source.stat().st_dev == destination.parent.stat().st_dev:
        actual = sha256(source)
        if actual != expected_sha:
            raise ValueError(f'Archived binary did not match its receipt: {source}')
        try:
            os.link(source, destination)
        except FileExistsError:
            raise
        except OSError:
            method = None
        else:
            method = 'hard_linked'
    else:
        method = None
    if method is None:
        digest = hashlib.sha256()
        with source.open('rb') as incoming, destination.open('xb') as outgoing:
            while raw := incoming.read(1 << 20):
                digest.update(raw)
                outgoing.write(raw)
        actual, method = digest.hexdigest(), 'copied'
    if actual != expected_sha or destination.stat().st_size != source.stat().st_size:
        raise ValueError(f'Archived binary did not match its receipt: {source}')
    return dict(path=str(destination), bytes=destination.stat().st_size, sha256=actual,
                source=str(source), transfer=method)


def legacy_r2_inputs(archive_root, speed):
    multicase = archive_root/'multicase_speed_01_retry01'
    baseline = multicase/'speed_1p95_models/fit_receipt.json'
    case = multicase/'speed_1p90'
    native = REFERENCE/'replay_native_v02'
    if speed == 1.90:
        raw, probe = case/'coarse_raw', case/'probe_native'
        target, labels, bins = case/'target_native_025', case/'labels_native', case/'force_bins'
        target_audit, independent = target/TARGET_AUDIT, labels/INDEPENDENT
    else:
        raw, probe = REFERENCE/'revisions/c64r2/C64R2_raw_01', native/'probe_full_01'
        target, labels = native/'full_target_exact_constraints_01', native/'labels_full_01'
        bins = archive_root/'averaging_diagnostic_20261119_01/labels'
        target_audit = native/'postprocess/full_exact_target_independent_audit_01.json'
        independent = native/'postprocess/probe_labels_full_audit_01.json'
    return dict(raw=raw, probe=probe, target=target/TARGET, labels=labels/LABELS,
                target_audit=target_audit, label_audit=labels/LABEL_AUDIT, independent=independent,
                bins=bins/'avg2us/interval_table.npz', bin_audit=bins/'labels.json', baseline=baseline)


def stage_r2_coarse(raw, coarse, speed):
    starter, restart = (artifact(raw/name) for name in (STARTER, RESTART))
    coarse.mkdir(parents=True, exist_ok=True)
    for name, expected in ((STARTER, starter), (RESTART, restart)):
        if (coarse/name).exists() and sha256(coarse/name) != expected['sha256']:
            raise ValueError(f'The existing case R2 input differs from its frozen archive: {coarse/name}')
    for name in (*CORE, RESTART, MAPPING):
        destination = coarse/name
        if not destination.exists():
            with (raw/name).open('rb') as incoming, destination.open('xb') as outgoing:
                shutil.copyfileobj(incoming, outgoing)
    coarse_meta = get_geometry(coarse, 2)
    if (get_speed(coarse, coarse_meta) != speed or sha256(coarse/STARTER) != starter['sha256']
            or sha256(coarse/RESTART) != restart['sha256'] or mapping(coarse) != mapping(raw)):
        raise ValueError('The case R2 Starter, initial restart, or node mapping differs from its archive')
    return artifact(coarse/STARTER), artifact(coarse/RESTART)


def adopt_middle_r2(archive_root, out):
    from w01_cross_oracle import copy_target_prefix

    speed, end_s = 1.95, .096
    campaign = archive_root/'multicase_speed_01_retry01'
    archived = campaign/'speed_1p95'
    raw = archived/'coarse_raw'
    source = archived/'target_native_025'/TARGET
    source_receipt = archived/'target_native_025'/TARGET_AUDIT
    status = load_json(archived/'status.json')
    audit = load_json(source_receipt)
    previous_probe = load_json(campaign/'speed_1p95_cross_ablation_01/inputs/oracle_nominal_receipt.json')
    previous_inputs = previous_probe['provenance']['inputs']
    meta = get_geometry(raw, 2)
    original = open_target(source, meta, mapping(raw))
    cells = round(end_s/STEP)+1
    if (status['phase'] != 'complete' or status['config']['speed_mps'] != speed
            or get_speed(raw, meta) != speed or audit['schema'] != 'w01-native-target-independent-v2'
            or not audit['passed'] or not all(audit['checks'].values())
            or audit['capture_cells'] != original['capture'] or not cells < original['capture']
            or audit['sha256'] != status['stages']['target_exact_constraints']['sha256']
            or audit['sha256'] != previous_inputs['heldout_target_sha256']
            or sha256(raw/STARTER) != status['stages']['decks']['coarse_raw']['input_sha256'][STARTER]
            or sha256(raw/RESTART) != previous_inputs['coarse_restart_sha256']):
        raise ValueError('The archived 1.95 m/s full exact target or original R2 input provenance changed')

    target = out/'target_r2_025'
    receipt = out/'r2_adoption.json'
    if any(path.exists() for path in (target, out/'labels_r2', out/'force_bins_r2', receipt)):
        raise FileExistsError(f'R2 artifact directories or adoption receipt already exist in {out}')
    coarse = out/'coarse_r2'
    starter, restart = stage_r2_coarse(raw, coarse, speed)
    target.mkdir(parents=True, exist_ok=False)
    partial = target/(TARGET+'.part')
    copy_target_prefix(source, partial, audit['sha256'], cells)
    cropped = audit_target(partial, coarse)
    if not cropped['passed'] or cropped['capture_cells'] != cells:
        raise ValueError('The cropped 1.95 m/s R2 target failed its native kinematics audit')
    published = target/TARGET
    partial.rename(published)
    native_end = .5*(cropped['last_capture_tt_s']+cropped['ghost_position_tt_s'])
    cropped.update(target=str(published), speed_m_s=speed, coarse_starter=starter,
                   coarse_restart=restart, required_probe_end_s=native_end, native_dt_s=STEP,
                   archived_receipt=artifact(source_receipt), source_sha256=audit['sha256'],
                   operation='Exact native prefix through 96 ms and one trailing ghost position')
    write_json(target/TARGET_AUDIT, cropped)
    report = dict(schema='w01-r2-adopted-target-v1', grid='C64R2', speed_m_s=speed,
                  native_cells=cells, requested_label_end_s=end_s, required_probe_end_s=native_end,
                  target=dict(path=str(published), bytes=cropped['bytes'], sha256=cropped['sha256']),
                  source_target=dict(path=str(source), bytes=audit['bytes'], sha256=audit['sha256']),
                  coarse_starter=starter, coarse_restart=restart,
                  previous_oracle_force_coverage_s=previous_inputs['force_horizon_s'],
                  new_inverse_probe_required=True)
    write_json(receipt, report)
    return report


def adopt_r2(archive_root, speed, out):
    """Publish the original full-extent R2 endpoint artifacts in the case layout."""
    if speed == 1.95:
        return adopt_middle_r2(archive_root, out)
    source = legacy_r2_inputs(archive_root, speed)
    baseline = load_json(source['baseline'])
    if baseline['schema'] != 'w01_speed_surrogates_v1' or [row['speed_m_s'] for row in baseline['training']] != [1.90, 2.00]:
        raise ValueError('The frozen W01 endpoint fit provenance changed')
    endpoint = next(row for row in baseline['training'] if row['speed_m_s'] == speed)
    independent = load_json(source['independent'])
    target_audit = load_json(source['target_audit'])
    if target_audit['schema'] == 'w01-native-independent-audit-v2':
        target_audit = target_audit['target']
    label_audit = load_json(source['label_audit'])
    bin_audit = load_json(source['bin_audit'])
    probe_status = load_json(source['probe']/'status.json')
    starter, restart = (artifact(source['raw']/name) for name in (STARTER, RESTART))
    meta = get_geometry(source['raw'], 2)
    native_mapping = mapping(source['raw'])
    frozen_target = open_target(source['target'], meta, native_mapping)
    frozen_force = open_forces(source['labels'], b'W01NCF2\0', meta, native_mapping)
    target_sha, label_sha = independent['target']['sha256'], independent['labels']['sha256']
    coverage = float(frozen_force['frames'][-1]['tt']+STEP/2)
    if (get_speed(source['raw'], meta) != speed or not independent['passed'] or not all(independent['checks'].values())
            or target_audit['schema'] != 'w01-native-target-independent-v2'
            or not target_audit['passed'] or not all(target_audit['checks'].values())
            or not target_sha == target_audit['sha256'] == endpoint['target']['sha256']
            or not label_sha == label_audit['force_table_sha256'] == bin_audit['native']['sha256']
            or not label_sha == bin_audit['avg2us']['source_sha256']
            or not frozen_target['capture'] == len(frozen_force['frames']) == independent['native_cells']
            or target_audit['capture_cells'] != frozen_target['capture'] or independent['active_dofs'] != 257
            or float(frozen_force['frames'][-1]['dt2']) != STEP or coverage < .096
            or probe_status['phase'] != 'complete' or probe_status['input_sha256']['w01_target_native.bin'] != target_sha
            or probe_status['input_sha256'][STARTER] != starter['sha256']
            or probe_status['input_sha256'][RESTART] != restart['sha256']):
        raise ValueError('The archived R2 endpoint no longer satisfies its target, force, clock, or probe provenance')

    coarse = out/'coarse_r2'
    target = out/'target_r2_025'
    labels = out/'labels_r2'
    bins = out/'force_bins_r2'
    if any(path.exists() for path in (target, labels, bins, out/'r2_adoption.json')):
        raise FileExistsError(f'R2 artifact directories or adoption receipt already exist in {out}')
    starter, restart = stage_r2_coarse(source['raw'], coarse, speed)
    for folder in (target, labels, bins/'avg2us'):
        folder.mkdir(parents=True, exist_ok=False)
    adopted_target = adopt_file(source['target'], target/TARGET, target_sha)
    adopted_labels = adopt_file(source['labels'], labels/LABELS, label_sha)
    adopted_bin = adopt_file(source['bins'], bins/'avg2us/interval_table.npz', endpoint['nominal_bins']['sha256'])
    target_audit.update(target=str(target/TARGET), speed_m_s=speed, coarse_starter=starter, coarse_restart=restart,
                        archived_receipt=artifact(source['target_audit']), preserved_full_native_extent=True)
    label_audit.update(force_table=str(labels/LABELS), archived_receipt=artifact(source['label_audit']))
    independent.update(target=adopted_target, labels=adopted_labels, speed_m_s=speed,
                       coarse_starter=starter, coarse_restart=restart, grid='C64R2',
                       archived_receipt=artifact(source['independent']))
    avg2us = dict(bin_audit['avg2us'], interval_table=adopted_bin, target_sha256=target_sha,
                  archived_receipt=artifact(source['bin_audit']))
    write_json(target/TARGET_AUDIT, target_audit)
    write_json(labels/LABEL_AUDIT, label_audit)
    write_json(labels/INDEPENDENT, independent)
    write_json(bins/'avg2us'/LABEL_AUDIT, avg2us)
    write_json(bins/'labels.json', dict(native=dict(adopted_labels, averaging_interval_s=None), avg2us=avg2us))
    report = dict(schema='w01-r2-adopted-endpoint-v1', grid='C64R2', speed_m_s=speed, native_cells=independent['native_cells'],
                  coverage_end_s=coverage, target=adopted_target, labels=adopted_labels, interval_table=adopted_bin,
                  source_fit_receipt=artifact(source['baseline']), source_probe_status=artifact(source['probe']/'status.json'),
                  coarse_starter=starter, coarse_restart=restart,
                  operation='Verified full archived endpoint artifacts. Numerical inputs preserved byte for byte.')
    write_json(out/'r2_adoption.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    target = stages.add_parser('project', help='Restrict a frozen exact C64R2 target and audit C64R1 kinematics')
    for key in ('source-target', 'source-coarse', 'coarse', 'out'):
        target.add_argument('--'+key, type=Path, required=True)
    target.add_argument('--source-audit', type=Path)
    target.add_argument('--end-s', type=float)
    labels = stages.add_parser('labels', help='Build and audit force labels from a completed C64R1 or C64R2 probe')
    for key in ('probe', 'target', 'out'):
        labels.add_argument('--'+key, type=Path, required=True)
    labels.add_argument('--source-coarse', type=Path, help='Original raw Starter and restart used by the probe')
    bins = stages.add_parser('bins', help='Average independently verified force labels by native impulse overlap')
    for key in ('coarse', 'labels', 'out'):
        bins.add_argument('--'+key, type=Path, required=True)
    adopt = stages.add_parser('adopt-r2', help='Adopt an archived R2 endpoint or prepare the 1.95 m/s probe target')
    adopt.add_argument('--speed', type=float, choices=(1.90, 1.95, 2.00), required=True)
    adopt.add_argument('--out', type=Path, required=True)
    adopt.add_argument('--archive-root', type=Path, default=W01_OUTPUT)
    args = parser.parse_args()
    if args.stage == 'project':
        source = args.source_target.resolve()
        audit = (args.source_audit or source.parent/TARGET_AUDIT).resolve()
        result = project(source, audit, args.source_coarse.resolve(), args.coarse.resolve(), args.out.resolve(), args.end_s)
    elif args.stage == 'labels':
        source_coarse = args.source_coarse.resolve() if args.source_coarse else None
        result = generate_labels(args.probe.resolve(), args.target.resolve(), args.out.resolve(), source_coarse)
    elif args.stage == 'bins':
        result = bin_labels(args.coarse.resolve(), args.labels.resolve(), args.out.resolve())
    else:
        result = adopt_r2(args.archive_root.resolve(), args.speed, args.out.resolve())
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
