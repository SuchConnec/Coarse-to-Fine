"""Measure the already-frozen boundary reconstructor on archived C144 samples."""

import json
import statistics
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from reconstruct_boundary import (ARCHIVE, HERE, LANES, QUERY, TRAIN, Geometry,
                                  archive_motion, digest, mesh, read_json, write_json,
                                  RETRAIN)


def main():
    frozen = read_json(HERE / 'frozen.json')
    model_path = HERE / 'model.npz'
    if digest(model_path) != frozen['model_sha256']:
        raise ValueError('Frozen model changed')
    campaign, case = TRAIN[0]
    folder = ARCHIVE / campaign / 'cases' / case
    geometry = Geometry(mesh(folder / 'C144'), mesh(folder / 'F3'))
    with np.load(model_path, allow_pickle=False) as data:
        coefficient = data['coefficient']
        for key, array in (('indices', geometry.indices), ('weights', geometry.weights),
                           ('affine_basis', geometry.affine_basis)):
            if not np.array_equal(data[key], array):
                raise ValueError(f'Geometry differs from frozen model: {key}')
    results = {}
    with threadpool_limits(limits=1):
        for case in QUERY:
            comparison = read_json(RETRAIN / case / 'comparison.json')
            results[case] = {}
            for lane in LANES:
                source = comparison['source'][lane]
                values = archive_motion(Path(source['path']), source, geometry.coarse['coords_m'],
                    geometry.coarse_ids)
                end = comparison['windows_s']['full'][1]
                q, v = (value[t <= end + 1e-9] for t, value in values.values())
                result = dict(observations_q=len(q), observations_v=len(v),
                              physical_end_s=end, source=source)
                for method, predict in (('q4', geometry.lift),
                    ('learned', lambda value: geometry.reconstruct(value, coefficient))):
                    # Warm the exact operation. Keep preallocated input arrays resident.
                    predict(q[:16]); predict(v[:16])
                    elapsed = []
                    for _ in range(3):
                        started = time.perf_counter()
                        q_hat, v_hat = predict(q), predict(v)
                        elapsed.append(time.perf_counter() - started)
                        if not np.isfinite(q_hat).all() or not np.isfinite(v_hat).all():
                            raise ValueError('Nonfinite reconstruction during timing')
                        del q_hat, v_hat
                    result[method] = dict(seconds=elapsed, median_seconds=statistics.median(elapsed))
                results[case][lane] = result
                print(case, lane, result['q4']['median_seconds'], result['learned']['median_seconds'], flush=True)
    write_json(HERE / 'reconstruction_timing.json', dict(
        scope='Single-thread batch prediction of boundary q and v from archived C144 50 us observations; inputs and frozen model already resident. Excludes file reads, fitting, FEM, score alignment, finiteness scans and artifact writes.',
        model_sha256=frozen['model_sha256'], script_sha256=digest(Path(__file__)), runs_per_lane=3, results=results))


if __name__ == '__main__':
    main()
