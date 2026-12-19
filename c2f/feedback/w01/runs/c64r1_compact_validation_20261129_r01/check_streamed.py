"""Check a short obstacle-window fit with real full and compact W01 donor archives."""

from argparse import ArgumentParser
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
sys.path.insert(0, str(CODE))

from compact_w01_donor import is_compact_case
from conditional_phase_gp_streamed import fit_phase_gp_streamed
from fit_w01_grid_conditional_force_gp import (
    BETA_RECEIPT, BIN, PHASE_SPEED, STEP, UPDATE, ProgressClock, map_work_array,
    read_donor, read_json, speed_case, streamed_training,
)


ARCHIVE = Path('F:/Coarse-to-Fine/W01-C2F')
TRAINING = (1.85, 1.90, 1.95, 2.00, 2.05)
QUERIES = (1.925, 1.975)
PHASE = .076+UPDATE*np.arange(1537)
CONFIG = dict(phase_length_samples=6., speed_length_m_s=.05, block_size=256, overlap=24,
              max_support=192, dense_windows=((.074, float(PHASE[-1])),), nugget=1e-10)


def digest(values):
    return hashlib.sha256(memoryview(np.ascontiguousarray(values)).cast('B')).hexdigest()


def true_bins(path):
    with np.load(path, allow_pickle=False) as table:
        edges, values = table['edges_s'], table['force_n']
    return values if abs(edges[-1]-edges[-2]-BIN) <= 2e-15 else values[:-1]


def query_points(clock, speed):
    first, last = clock.map(PHASE[[0, -1]], PHASE_SPEED, speed)
    # Leave one update at each end for the mapped old half-step query and roundoff.
    start = int(np.ceil(first/UPDATE))+1
    stop = int(np.floor(last/UPDATE))
    times = UPDATE*np.arange(start, stop)
    return (times, clock.map(times, speed, PHASE_SPEED),
            clock.map(times-STEP, speed, PHASE_SPEED))


def read_streamed(root, scratch, *, expected_compact):
    started = perf_counter()
    slopes = read_json(BETA_RECEIPT)
    beta = (slopes['linear_gp_beta_q_s2'], slopes['linear_gp_beta_v_s1'])
    with TemporaryDirectory(prefix='w01_streamed_parity_', dir=scratch) as temporary, ExitStack() as resources:
        maps = {}

        def work_array(name, shape):
            array = map_work_array(Path(temporary)/name, shape, resources)
            maps[name] = array
            return array

        donors, bins = [], {}
        for speed in TRAINING:
            name = speed_case(speed)
            if is_compact_case(root/'cases'/name) != expected_compact:
                raise ValueError(f'Unexpected donor storage for {speed:g} at {root}')
            donor = read_donor(root, 'C64R1', Path('.'), speed, work_array)
            if not np.shares_memory(donor.bins, maps[f'{name}_bins.work']):
                raise AssertionError('The streamed donor did not use its mapped force-bin work array')
            archive = Path(donor.provenance['artifacts']['bins']['path'])
            np.testing.assert_array_equal(donor.bins, true_bins(archive))
            donors.append(donor)
            bins[name] = dict(speed_m_s=speed, shape=list(donor.bins.shape), sha256=digest(donor.bins),
                              original_bin_path=str(archive), archive_bin_sha256=donor.provenance['artifacts']['bins']['sha256'],
                              matched_disk_mapped_array=True, matched_true_bins=True)
            print(f'Loaded {"compact" if expected_compact else "full"} {name}', flush=True)
        clock = ProgressClock(*donors[0].curve.T)
        read_support, width, _, mass, _ = streamed_training(donors, PHASE, clock, PHASE_SPEED, beta)
        dofs = len(donors[0].dofs)
        if (width, dofs, len(mass)) != (385, 129, 128):
            raise AssertionError('Unexpected streamed C64R1 dimensions')
        sampled = []

        def audited_support(indices):
            values = read_support(indices)
            sampled.append(dict(first=int(indices[0]), last=int(indices[-1]), samples=len(indices), sha256=digest(values)))
            return values

        model = fit_phase_gp_streamed(PHASE, TRAINING, width, audited_support,
                                      phase_weights=np.full(len(PHASE), 4.), **CONFIG)
        blocks = [(block.left, block.right, len(block.support)) for block in model.blocks]
        if len(blocks) < 2 or not all(next_left < right for (_, right, _), (next_left, _, _) in zip(blocks, blocks[1:])):
            raise AssertionError('Need at least two overlapping structural phase blocks')

        queries, columns, times = [], [], []
        for speed in QUERIES:
            time, phase, old_phase = query_points(clock, speed)
            times.append(time)
            queries.extend(((speed, phase), (speed, old_phase)))
            columns.extend((slice(None), slice(dofs, dofs+len(mass))))
        forecasts = model.predict_many(queries, columns=columns)
        if len(sampled) < 2 or not all(np.isfinite(array).all() for array in forecasts):
            raise AssertionError('Expected finite posterior rows across multiple active support blocks')
        print(f'Fitted and queried {"compact" if expected_compact else "full"} streamed backend', flush=True)
        return forecasts, times, bins, blocks, sampled, perf_counter()-started


def compare(native_root, compact_root, scratch):
    full, full_times, full_bins, blocks, rows, full_s = read_streamed(native_root, scratch, expected_compact=False)
    new, new_times, new_bins, new_blocks, new_rows, compact_s = read_streamed(compact_root, scratch, expected_compact=True)
    if full_bins != new_bins or blocks != new_blocks or rows != new_rows:
        raise AssertionError('Full and compact sources differ in bins, phase blocks or sampled GP training rows')
    results = {}
    for i, speed in enumerate(QUERIES):
        np.testing.assert_array_equal(full_times[i], new_times[i])
        a, b = full[2*i], new[2*i]
        old_a, old_b = full[2*i+1], new[2*i+1]
        checks = {
            'all_385': (a, b), 'nominal_129': (a[:, :129], b[:, :129]),
            'phase_position_128': (a[:, 129:257], b[:, 129:257]),
            'direct_intercept_128': (a[:, 257:], b[:, 257:]), 'previous_phase_position_128': (old_a, old_b),
            'phase_velocity_128': ((a[:, 129:257]-old_a)/STEP, (b[:, 129:257]-old_b)/STEP),
        }
        hashes = {}
        for field, (expected, actual) in checks.items():
            first, second = digest(expected), digest(actual)
            if first != second:
                raise AssertionError(f'Nonidentical posterior row in {speed:g} {field}')
            hashes[field] = dict(shape=list(expected.shape), sha256=first, bitwise_equal=True)
        results[speed_case(speed)] = dict(speed_m_s=speed, frames=len(a), physical_range_s=full_times[i][[0, -1]].tolist(),
                                         posterior=hashes)
    return dict(schema='w01-compact-streamed-obstacle-parity-v1', passed=True,
                scope='Short-window, five-donor streamed backend check. No full horizon export or native replay.',
                native_root=str(native_root), compact_root=str(compact_root), training_speeds_m_s=TRAINING,
                heldout_query_data_opened=False, canonical_range_s=PHASE[[0, -1]].tolist(), canonical_step_s=UPDATE,
                phase_configuration=CONFIG, phase_blocks=blocks, accessed_training_support=rows, force_bins=full_bins,
                query_cases=results, full_load_fit_query_wall_s=full_s, compact_load_fit_query_wall_s=compact_s)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--native-root', type=Path, default=ARCHIVE/'direct_intercept_speed_stage1_20261125_r01')
    parser.add_argument('--compact-root', type=Path, default=ARCHIVE/'c64r1_compact_validation_20261129_r01')
    parser.add_argument('--scratch', type=Path, default=CODE.parent/'tmp')
    parser.add_argument('--report', type=Path, default=HERE/'streamed_parity.json')
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    result = compare(args.native_root.resolve(), args.compact_root.resolve(), args.scratch.resolve())
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'Bitwise streamed parity across {len(result["phase_blocks"])} phase blocks ({args.report})')


if __name__ == '__main__':
    main()
