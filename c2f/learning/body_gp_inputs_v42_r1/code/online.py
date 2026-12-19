"""Reuse the frozen socket/impulse protocol; extend causal state retention only."""
import argparse
from collections import deque
import importlib.util
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from body_gp import LAGS, restore_force
from v42_model import sample_lags, EXTRA_LAGS, pack

SOURCE = Path('D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/geometry_protocol_v32/code')
spec = importlib.util.spec_from_file_location('v42_transport_source', SOURCE / 'online.py')
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)
interval_average = transport.interval_average


class Predictor:
    def __init__(self, bundle):
        bundle = Path(bundle)
        with np.load(bundle/'deployment.npz') as f:
            self.data = {k: f[k] for k in f.files}
        self.meta = json.loads((bundle/'body_meta.json').read_text())
        self.norm = json.loads((bundle/'body_normalization.json').read_text())
        self.extra_norm = self.meta.get('summary_normalization')
        self.variant = self.meta['variant']
        self.model = joblib.load(bundle/'gp.joblib')
        self.times, self.positions, self.velocities = deque(), deque(), deque()

    def observe(self, t, x, v):
        if self.times and t <= self.times[-1]:
            raise ValueError('Non-increasing causal observation')
        self.times.append(t)
        self.positions.append(x.copy())
        self.velocities.append(v.copy())
        window = 194e-6 if self.variant == 'history192' else 26e-6
        while len(self.times) > 2 and self.times[1] < t-window:
            self.times.popleft()
            self.positions.popleft()
            self.velocities.popleft()

    def predict(self, t):
        x0 = self.data['initial_geometry']
        times, x, v = np.asarray(self.times), np.asarray(self.positions), np.asarray(self.velocities)
        # The first solver query has one observation; a constant causal extension is exact there.
        if len(times) == 1:
            times = np.r_[times[0]-1e-12, times[0]]
            x, v = np.repeat(x, 2, axis=0), np.repeat(v, 2, axis=0)
        raw, valid = sample_lags(times, x, v, [t], x0, LAGS)
        case = dict(raw=raw, valid=valid, record=self.meta['record'],
                    velocity0=self.data['initial_velocity'],
                    data=dict(initial_geometry=x0, edge_index=self.data['edge_index'],
                              nodal_mass=self.data['nodal_mass'], label_starts=np.array([t])))
        if self.variant == 'history192':
            case['extra_raw'], case['extra_valid'] = sample_lags(times, x, v, [t], x0, EXTRA_LAGS)
        features, p = pack(case, self.norm, self.variant, self.extra_norm)
        return restore_force(self.model.predict(features, p, np.array([0, 1])), self.meta['record'], self.norm)[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    transport.Predictor = Predictor
    transport.serve(args.config)
