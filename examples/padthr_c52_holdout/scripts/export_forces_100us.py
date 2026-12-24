"""Export 100 us heel/forefoot vertical force balance from PADTHRT01 native histories.

Reproduces the exact 33-column CSV format of the 18-degree F16 feedback case
(tilt18_F16_feedback/force_balance/forces_100us.csv) for the C52/F16 18.25 and
19.75 degree angle-holdout cases.

Four native lanes are required per angle:
  fine    : 26,624-element F16 reference (references/a18p25,
            references/a19p75_serial)
  raw     : 52-element uncorrected coarse (raw)
  nominal : 52-element nominal-correction-only coarse (nominal)
  pd      : 52-element reference-PD coarse (reference_pd)

Only numpy is required. PADTHRT01 parsing follows native_history.py
(compliant_insertion_r01), force packets follow threshold_replay.py, and the
force balance follows plot_f16_feedback_forces.py.

Usage:
  python export_forces_100us.py --root <c52_gp_angle_holdout_20261129_r01> \
      --angle 18.25 --out <output_dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import struct
from pathlib import Path

import numpy as np

FORCE_DT = 100e-6
NATIVE_DT = 4e-7
END = 0.074
STEPS = round(END / NATIVE_DT)
NOMINAL_DT = 2e-6
NOMINAL_BINS = round(END / NOMINAL_DT)
EDGES = np.arange(round(END / FORCE_DT) + 1) * FORCE_DT

SERIES = [
    'nominal_total', 'nominal_heel', 'pd_heel', 'nominal_forefoot',
    'pd_forefoot', 'nominal_plate', 'pd_plate', 'pd_total', 'kick',
    'raw_heel_native', 'raw_forefoot_native', 'raw_native_support',
    'nominal_heel_native', 'nominal_forefoot_native', 'nominal_native_support',
    'pd_heel_native', 'pd_forefoot_native', 'pd_native_support',
    'fine_heel_native', 'fine_forefoot_native', 'fine_native_support',
    'nominal_forefoot_deficit', 'nominal_heel_deficit', 'nominal_native_deficit',
    'nominal_with_load', 'nominal_support_residual',
    'pd_forefoot_deficit', 'pd_heel_deficit', 'pd_native_deficit',
    'pd_with_load', 'pd_support_residual',
]


def history(path: Path, *, preload: bool = False):
    """Read the stock T01 format, retaining external IDs for nonconsecutive parts."""
    data = np.fromfile(path, dtype='u1') if preload else np.memmap(path, dtype='u1', mode='r')
    cursor = 0

    def record():
        nonlocal cursor
        size = struct.unpack_from('>I', data, cursor)[0]
        start, stop = cursor + 4, cursor + 4 + size
        if struct.unpack_from('>I', data, stop)[0] != size:
            raise ValueError(f'Unmatched T01 record markers at {cursor}')
        cursor = stop + 4
        return data[start:stop]

    def integers(payload):
        return np.frombuffer(payload, dtype='>i4').tolist()

    preamble = [record() for _ in range(4)]
    if tuple(map(len, preamble)) != (84, 80, 24, 88):
        raise ValueError('Unexpected T01 preamble')
    count = integers(preamble[2])[0]
    parts, codes = [], []
    for _ in range(count):
        descriptor, variables = record(), integers(record())
        if len(descriptor) != 60 or (codes and variables != codes):
            raise ValueError('Unexpected T01 part metadata')
        parts.append(struct.unpack_from('>I', descriptor)[0])
        codes = variables
    while struct.unpack_from('>I', data, cursor)[0] == 44:
        record()
    part_info, part_set = integers(record()), integers(record())
    if part_info[:5] != [0, 0, 0, count, 0] or part_set not in (parts, list(range(1, count + 1))):
        raise ValueError('Unexpected T01 part set')
    groups = [{'id': 1, 'entity_ids': parts, 'codes': codes}]
    while struct.unpack_from('>I', data, cursor)[0] == 60:
        gid, _, _, count, variable_count = integers(record())[:5]
        descriptors = [record() for _ in range(count)]
        ids = [struct.unpack_from('>I', item)[0] for item in descriptors]
        codes = integers(record())
        if any(len(item) != 44 for item in descriptors) or len(codes) != variable_count:
            raise ValueError(f'Unexpected T01 group {gid} descriptors')
        groups.append({'id': gid, 'entity_ids': ids, 'codes': codes})
    lengths = [4, 88, *(4 * len(g['entity_ids']) * len(g['codes']) for g in groups)]
    stride = sum(length + 8 for length in lengths)
    rows, trailing = divmod(len(data) - cursor, stride)
    if not rows or trailing:
        raise ValueError(f'Incomplete T01, {rows} complete samples and {trailing} trailing bytes')
    blocks = []
    for length in lengths:
        for marker in (cursor, cursor + 4 + length):
            lengths_saved = np.ndarray((rows,), dtype='>u4', buffer=data,
                                       offset=marker, strides=(stride,))
            if np.any(lengths_saved != length):
                raise ValueError('T01 sample framing changed')
        blocks.append(np.ndarray((rows, length // 4), dtype='>f4', buffer=data,
                                 offset=cursor + 4, strides=(stride, 4)))
        cursor += length + 8
    time, global_history = blocks[0][:, 0].astype(float), blocks[1].astype(float)
    if not (np.isfinite(global_history).all() and np.isfinite(time).all()
            and np.all(np.diff(time) > 0)):
        raise ValueError('T01 time or global history is invalid')
    for group, block in zip(groups, blocks[2:]):
        group['data'] = block.reshape(rows, len(group['entity_ids']), len(group['codes']))
    return time, global_history, {group['id']: group for group in groups}


def channels(group, codes, ids):
    all_ids, all_codes = group['entity_ids'], group['codes']
    if not set(ids).issubset(all_ids) or not set(codes).issubset(all_codes):
        raise ValueError(f"Native group {group['id']} schema differs: {all_codes}")
    return group['data'][:, [all_ids.index(i) for i in ids], :][:, :,
                                                                 [all_codes.index(c) for c in codes]].astype(float)


def force_packets(time, groups):
    """Heel (RWALL/3) and forefoot (TYPE24/2) cumulative impulses -> 100 us forces."""
    impulse = np.zeros((len(time), 2, 2))
    impulse[:, 0, 1] = -channels(groups[3], [2], [1])[:, 0, 0]
    impulse[:, 1] = -channels(groups[5], [1, 2], [2])[:, 0]
    impulse -= impulse[:1]
    values = np.stack([np.interp(EDGES, time, component)
                       for component in impulse.reshape(len(time), 4).T], axis=1)
    forces = (np.diff(values, axis=0) / np.diff(EDGES)[:, None]).reshape(-1, 2, 2)
    return impulse, EDGES, forces[..., 1]


def packet(force, dt, clock):
    """Integrate a stepwise force on its native clock and average over 100 us bins."""
    h = np.full(len(force), dt)
    h[0] *= .5  # Same native first-step contribution as the 18-degree momentum audit.
    cumulative = np.r_[0., np.cumsum(force * h)]
    return np.diff(np.interp(EDGES, clock, cumulative)) / np.diff(EDGES)


def compute_angle(root: Path, angle: float, fine_sub: str):
    tag = f'a{angle:.2f}'.replace('.', 'p')
    lane_dirs = {
        'fine': root / 'references' / fine_sub,
        'raw': root / tag / 'raw',
        'nominal': root / tag / 'nominal',
        'pd': root / tag / 'reference_pd',
    }
    model = dict(np.load(lane_dirs['raw'] / 'model.npz', allow_pickle=False))
    if float(model['tilt_deg']) != angle or len(model['quad']) != 52:
        raise ValueError(f'Unexpected coarse model for {angle} degrees')
    master = int(model['master'])
    free = np.setdiff1d(np.arange(master), model['top'])
    independent = np.r_[free, master]
    dofs = [(int(node), axis) for node in independent for axis in ('X', 'Y')] + [(master, 'ZZ')]
    if len(dofs) != 115:
        raise ValueError('Expected 115 independent DOFs in the C52 model')
    parts = {'heel': model['grid'][0], 'forefoot': model['grid'][1], 'plate': [master]}
    node_ids = np.array([node for node, _ in dofs])
    vertical = np.array([axis == 'Y' for _, axis in dofs])
    where = {name: np.isin(node_ids, group_ids) & vertical for name, group_ids in parts.items()}
    where_free = {name: np.isin(free, group_ids) for name, group_ids in parts.items()}

    series = {}

    # 1) Nominal GP correction force: frozen 2 us bins, identical to the native applied load.
    nominal_bins = np.fromfile(lane_dirs['nominal'] / 'nominal_bins.f64',
                               dtype='<f8').reshape(NOMINAL_BINS, len(dofs))
    clock_nominal = np.arange(NOMINAL_BINS + 1) * NOMINAL_DT
    series['nominal_total'] = packet(nominal_bins[:, vertical].sum(axis=1), NOMINAL_DT, clock_nominal)
    for name, mask in where.items():
        series[f'nominal_{name}'] = packet(nominal_bins[:, mask].sum(axis=1), NOMINAL_DT, clock_nominal)

    # 2) PD feedback callback: native 4e-7 s rows, 6 + 2*len(FREE) columns (Y at 7::2).
    trace = np.memmap(lane_dirs['pd'] / 'pd_applied.f64', dtype='<f8', mode='r',
                      shape=(STEPS, 6 + 2 * len(free)))
    np.testing.assert_array_equal(trace[:, 0], np.arange(1, STEPS + 1))
    pd = trace[1:-1, 7::2]  # First row is cycle 1, last row is the end guard.
    clock_native = np.arange(STEPS + 1) * NATIVE_DT
    for name, mask in where_free.items():
        feedback = np.zeros(STEPS)
        feedback[2:] = pd[:, mask].sum(axis=1)
        series[f'pd_{name}'] = packet(feedback, NATIVE_DT, clock_native)
    series['pd_total'] = sum(series[f'pd_{name}'] for name in parts)
    series['kick'] = np.zeros(len(EDGES) - 1)  # No artificial pulse in the C52 holdout lanes.

    # 3) Native contact force on each of the four lanes (positive upward in global Y).
    native = {}
    for name, folder in lane_dirs.items():
        time, _, groups = history(folder / 'PADTHRT01', preload=(name == 'fine'))
        if time[-1] < END - 1e-9:
            raise ValueError(f'Incomplete native history in {folder}')
        expected_elements = 26624 if name == 'fine' else 52
        src_model = dict(np.load(folder / 'model.npz', allow_pickle=False))
        if len(src_model['quad']) != expected_elements or float(src_model['tilt_deg']) != angle:
            raise ValueError(f'Unexpected model in {folder}')
        _, _, force = force_packets(time, groups)
        native[name] = force
        series[f'{name}_heel_native'], series[f'{name}_forefoot_native'] = force.T
        series[f'{name}_native_support'] = force.sum(axis=1)
        del time, groups
    del trace

    # 4) Deficits and force-balance residuals, matching the 18-degree case.
    for name in ('nominal', 'pd'):
        for pad in ('forefoot', 'heel'):
            series[f'{name}_{pad}_deficit'] = series[f'fine_{pad}_native'] - series[f'{name}_{pad}_native']
        series[f'{name}_native_deficit'] = series['fine_native_support'] - series[f'{name}_native_support']
        series[f'{name}_with_load'] = (series[f'{name}_native_support'] + series['nominal_total']
                                       + series['kick'])
        if name == 'pd':
            series[f'{name}_with_load'] += series['pd_total']
        series[f'{name}_support_residual'] = series[f'{name}_with_load'] - series['fine_native_support']

    return EDGES * 1e3, {key: series[key] for key in SERIES}, lane_dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True,
                    help='Path to c52_gp_angle_holdout_20261129_r01')
    ap.add_argument('--angle', type=float, required=True, choices=(18.25, 19.75))
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    fine_sub = 'a18p25' if args.angle == 18.25 else 'a19p75_serial'
    edges, series, lanes = compute_angle(args.root, args.angle, fine_sub)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'forces_100us.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['left_ms', 'right_ms', *(f'{name}_N' for name in series)])
        writer.writerows(zip(edges[:-1], edges[1:], *series.values()))
    report = dict(angle_deg=args.angle, force_packet_us=FORCE_DT * 1e6,
                  csv_force_unit='N (100 us impulse average)',
                  sign='positive upward in global Y',
                  sources={key: str(path) for key, path in lanes.items()},
                  whole_impulse_Ns={key: float(np.diff(EDGES) @ values)
                                    for key, values in series.items()})
    (args.out / 'force_balance.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'{args.angle} deg -> {args.out / "forces_100us.csv"} '
          f'({len(edges)-1} bins, {len(series)} series)')


if __name__ == '__main__':
    main()
