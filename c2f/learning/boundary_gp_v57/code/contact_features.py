"""Causal own-boundary contact fields; the GP never receives opponent interior states."""
from pathlib import Path
import ctypes as ct
import numpy as np
from body_gp import rotation, DURATION

CHANNELS = ['proximity_length_m', 'gap_length_m2', 'normal_x_length_m',
            'normal_y_length_m', 'relative_vx_length_m2_s', 'relative_vy_length_m2_s',
            'pressure_length_Pa_m', 'contact_fx_N', 'contact_fy_N']


class ContactFields:
    def __init__(self, model_path, x0):
        dllpath = Path(__file__).resolve().parent.parent/'native/contact_descriptor.dll'
        self.dll = ct.CDLL(str(dllpath))
        integer = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
        double = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        self.dll.ocb_create.argtypes = [ct.c_char_p]
        self.dll.ocb_create.restype = ct.c_void_p
        self.dll.ocb_destroy.argtypes = [ct.c_void_p]
        self.dll.local_fields.argtypes = [ct.c_void_p, ct.c_int, integer, double, double, double, double]
        self.dll.local_fields.restype = ct.c_int
        self.dll.ocb_evaluate.argtypes = [ct.c_void_p, ct.c_int, integer, double, double, double, double]
        self.dll.ocb_evaluate.restype = ct.c_int
        self.dll.ocb_control_count.argtypes = [ct.c_void_p]
        self.dll.ocb_control_count.restype = ct.c_int
        self.handle = self.dll.ocb_create(str(model_path).encode('utf-8'))
        if not self.handle:
            raise ValueError('Native GPTS descriptor model failed to load')
        self.ids = np.arange(1, 99, dtype=np.int32)
        self.evaluate(x0, np.zeros_like(x0))

    def close(self):
        if self.handle:
            self.dll.ocb_destroy(self.handle)
            self.handle = None

    def evaluate(self, x, v):
        xx, vv = np.zeros((98, 3)), np.zeros((98, 3))
        xx[:, :2], vv[:, :2] = x, v
        result, audit = np.zeros((98, 9)), np.zeros(3)
        if self.dll.local_fields(self.handle, 98, self.ids, xx, vv, result, audit):
            raise ValueError('Contact descriptor evaluation failed; no clipping/fallback')
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite contact descriptor')
        return result, audit

    def original_force(self, x, model_path):
        # A fresh original evaluator independently checks the added descriptor wrapper.
        handle = self.dll.ocb_create(str(model_path).encode('utf-8'))
        try:
            x0 = self.x0_for_audit
            xx = np.zeros((98, 3)); xx[:, :2] = x0
            nodal = np.zeros_like(xx)
            control = np.zeros((self.dll.ocb_control_count(handle), 2))
            audit = np.zeros(8)
            assert self.dll.ocb_evaluate(handle, 98, self.ids, xx, nodal, control, audit) == 0
            xx[:, :2] = x
            assert self.dll.ocb_evaluate(handle, 98, self.ids, xx, nodal, control, audit) == 0
            return nodal[:, :2], control, audit
        finally:
            self.dll.ocb_destroy(handle)


def local_fields(fields, record, body):
    value = fields[..., body*49:(body+1)*49, :].copy()
    r = rotation(record[f'angle_{body+1}_deg'])
    for a in (2, 4, 7):
        value[..., a:a+2] = value[..., a:a+2] @ r
    return value


def build_contact_history(case, model_path):
    d = case['data']
    evaluator = ContactFields(model_path, d['initial_geometry'])
    fields, audit = [], []
    try:
        for raw in case['raw'][:, -1]:
            f, a = evaluator.evaluate(raw[:, :2]+d['initial_geometry'], raw[:, 2:])
            fields.append(f); audit.append(a)
    finally:
        evaluator.close()
    fields = np.asarray(fields)
    indices = np.maximum(np.arange(len(fields))[:, None]-np.array([4, 2, 1, 0]), 0)
    history = fields[indices] * case['valid'][:, :, None, None]
    return history, np.asarray(audit)


def fit_extra_normalization(cases, norm):
    values = np.concatenate([local_fields(c['contact'][:, -1], c['record'], b).reshape(-1, 9)
                             for c in cases for b in (0, 1)])
    norm = dict(norm)
    norm['contact_mean'] = values.mean(axis=0).tolist()
    norm['contact_std'] = np.where(values.std(axis=0)>1e-10, values.std(axis=0), 1.).tolist()
    ratios = [c['record'][f'axis_ratio_{b+1}'] for c in cases for b in (0, 1)]
    norm['self_parameter_mean'] = [float(np.mean(ratios))]
    norm['self_parameter_std'] = [max(float(np.std(ratios)), 1e-8)]
    return norm


def own_feature_rows(raw, valid, starts, x0, edge, record, norm, fields=None):
    rows, parameters = [], []
    for body in (0, 1):
        sl = slice(body*49, (body+1)*49)
        r = rotation(record[f'angle_{body+1}_deg'])
        state = raw[:, :, sl].copy()
        state[..., :2] = state[..., :2] @ r
        state[..., 2:] = state[..., 2:] @ r
        geometry = (x0[sl]-x0[sl].mean(axis=0)) @ r
        mask = (edge[0]//49 == body) & (edge[1]//49 == body)
        src, dst = edge[:, mask]-body*49
        delta0 = geometry[dst]-geometry[src]
        length = np.linalg.norm(delta0, axis=-1)
        h = np.median(length)
        current = geometry[None]+state[:, -1, :, :2]
        delta = current[:, dst]-current[:, src]
        ef = np.concatenate((np.broadcast_to(delta0/h, delta.shape), delta/h,
                             (np.linalg.norm(delta, axis=-1)/length)[..., None]), axis=-1)
        hist = ((state-norm['state_mean'])/norm['state_std'])*valid[:, :, None, None]
        groups = [hist.reshape(len(raw), -1), valid.astype(float), ef.reshape(len(raw), -1),
                  np.broadcast_to((geometry/.1).ravel(), (len(raw), geometry.size))]
        if fields is not None:
            contact = local_fields(fields, record, body)
            contact = ((contact-norm['contact_mean'])/norm['contact_std'])*valid[:, :, None, None]
            groups.append(contact.reshape(len(raw), -1))
        rows.append(np.concatenate([np.asarray(starts)[:, None]/DURATION] +
                                   [g/np.sqrt(g.shape[1]) for g in groups], axis=1))
        parameters.append((np.array([record[f'axis_ratio_{body+1}']])-norm['self_parameter_mean']) /
                          norm['self_parameter_std'])
    return np.concatenate(rows), np.asarray(parameters)


def feature_case(case, norm, variant):
    d = case['data']
    if variant == 'full_context':
        from body_gp import feature_rows
        return feature_rows(case['raw'], case['valid'], d['label_starts'], d['initial_geometry'],
                            d['edge_index'], case['record'], case['velocity0'], norm)
    return own_feature_rows(case['raw'], case['valid'], d['label_starts'], d['initial_geometry'],
                            d['edge_index'], case['record'], norm,
                            case['contact'] if variant == 'local_contact' else None)
