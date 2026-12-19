"""Existing solver transport with a float64 causal GP predictor."""
import argparse
import bisect
import importlib.util
import json
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from body_gp import feature_rows, restore_force, LAGS
from contact_features import ContactFields, own_feature_rows

SOURCE = Path('D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/geometry_protocol_v32/code/online.py')
spec = importlib.util.spec_from_file_location('frozen_transport_v45', SOURCE)
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)


class Predictor:
    def __init__(self, bundle):
        bundle = Path(bundle)
        self.meta = json.loads((bundle/'body_meta.json').read_text())
        self.norm = json.loads((bundle/'body_normalization.json').read_text())
        with np.load(bundle/'deployment.npz') as f:
            self.x0, self.edge, self.v0 = f['initial_geometry'], f['edge_index'], f['initial_velocity']
        self.gp = joblib.load(bundle/'gp.joblib')
        self.times, self.states = [], []
        self.evaluator = ContactFields(bundle/'otto_gpts.dat', self.x0) if self.meta['variant']=='local_contact' else None
        self.compute_limits = threadpool_limits(limits=8)

    def observe(self, t, x, v):
        if self.times and t<=self.times[-1]:
            raise ValueError('Nonincreasing observation time')
        self.times.append(float(t))
        self.states.append(np.concatenate((x-self.x0, v), axis=-1))
        while len(self.times)>2 and self.times[1]<t-26e-6:
            self.times.pop(0); self.states.pop(0)

    def history(self, t):
        raw, valid = [], []
        for lag in LAGS:
            q = t-lag
            ok = q>=-2e-14
            q = max(q, 0.)
            if not ok:
                value = np.zeros((98, 4))
            else:
                if q>self.times[-1]+2e-14 or q<self.times[0]-2e-14:
                    raise ValueError('Request outside observed causal history')
                k = bisect.bisect_right(self.times, q)
                if k==0: value=self.states[0]
                elif k==len(self.times): value=self.states[-1]
                else:
                    a,b = self.times[k-1:k+1]
                    w=(q-a)/(b-a)
                    value=(1-w)*self.states[k-1]+w*self.states[k]
            raw.append(value); valid.append(ok)
        return np.asarray(raw)[None], np.asarray(valid)[None]

    def predict(self, t):
        raw, valid = self.history(t)
        rec = self.meta['record']
        if self.meta['variant']=='full_context':
            x,p = feature_rows(raw, valid, [t], self.x0, self.edge, rec, self.v0, self.norm)
        else:
            fields = None
            if self.evaluator:
                fields = np.zeros((1, 4, 98, 9))
                for k in range(4):
                    if valid[0,k]:
                        fields[0,k] = self.evaluator.evaluate(raw[0,k,:,:2]+self.x0, raw[0,k,:,2:])[0]
            x,p = own_feature_rows(raw, valid, [t], self.x0, self.edge, rec, self.norm, fields)
        return restore_force(self.gp.predict(x,p,np.arange(2)), rec, self.norm)[0]


transport.Predictor = Predictor
interval_average = transport.interval_average
serve = transport.serve

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    serve(parser.parse_args().config)
