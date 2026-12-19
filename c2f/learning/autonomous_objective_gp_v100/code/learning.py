"""Four shared output directions; a coefficient update with no extra GP query."""
from experiment import *
import joblib
from scipy.optimize import lsq_linear


def transform(values, basis, theta):
    """Three leading output modes and their full complement, without truncation."""
    theta = np.asarray(theta)
    return values*(1+theta[3]) + ((values @ basis)*(theta[:3]-theta[3])) @ basis.T


def model_root(tag):
    return ROOT / 'models' / tag


def basis():
    return load(ROOT / 'training/algebra.npz')['basis']


def load_model(tag, family):
    gp = joblib.load(SOURCE / 'models' / family / 'model.joblib')
    if family == 'circle':
        theta = np.asarray(read(model_root(tag) / 'adapter.json')['theta'])
        if np.any(theta):
            gp.coefficient = transform(gp.coefficient, basis(), theta)
    return gp


def initialize():
    began = time.perf_counter()
    norm = read(SOURCE / 'models/circle/normalization.json')
    p, y, spans, offset = [], [], [], 0
    for row in records():
        if row['case'] not in old.TRAIN:
            raise ValueError('Only original TRAIN force tables may fit output directions')
        data = load(SOURCE / 'models/circle' / f"{row['case']}_body{row['body']}.npz")
        pp, yy = data['prediction'], data['truth']
        p.append(((pp-norm['force_mean'])/norm['force_std']).reshape(len(pp), 98))
        y.append(((yy-norm['force_mean'])/norm['force_std']).reshape(len(yy), 98))
        spans.append(dict(case=row['case'], body=row['body'], start=offset, end=offset+len(pp)))
        offset += len(pp)
    p, y = np.concatenate(p), np.concatenate(y)
    _, vectors = np.linalg.eigh(y.T @ y)
    u = vectors[:, -3:][:, ::-1]
    for j in range(3):
        if u[np.argmax(abs(u[:, j])), j] < 0:
            u[:, j] *= -1
    components = [(p @ u[:, j:j+1]) @ u[:, j:j+1].T for j in range(3)]
    components.append(p-sum(components))
    # Five-column Gram factor reproduces the full force loss exactly.
    labels_n = y.reshape(-1, 49, 2)*norm['force_std']+norm['force_mean']
    denominator = np.linalg.norm(labels_n)/norm['force_std']*FORCE_SCALE
    design = np.stack([(p-y).ravel()]+[a.ravel() for a in components], axis=1)/denominator
    gram = design.T @ design
    w, q = np.linalg.eigh(gram)
    factor = np.sqrt(np.maximum(w, 0.))[:, None]*q.T
    np.savez_compressed(ROOT / 'training/algebra.npz', basis=u, gram=gram, factor=factor,
        prediction=p, truth=y)
    write(ROOT / 'training/spans.json', spans)
    fitted = lsq_linear(factor[:, 1:], -factor[:, 0], bounds=(-BOUND, BOUND), tol=1e-13)
    write(ROOT / 'training/force_fit.json', dict(theta=fitted.x.tolist(), success=bool(fitted.success),
        force_loss=float(np.linalg.norm(factor @ np.r_[1., fitted.x])**2),
        rows=len(p), output_directions=DIM, initialization_s=time.perf_counter()-began,
        compression=False, residual_output_modes_retained=True, dynamic_training=list(DYNAMIC_TRAIN)))
    save('zero', np.zeros(DIM))
    save('force_only', fitted.x)
    return fitted.x


def force_residual(theta):
    return load(ROOT / 'training/algebra.npz')['factor'] @ np.r_[1., theta]


def force_score(theta):
    a = load(ROOT / 'training/algebra.npz')
    norm = read(SOURCE / 'models/circle/normalization.json')
    prediction = transform(a['prediction'], a['basis'], theta)
    error = (prediction-a['truth'])*norm['force_std']
    truth = a['truth'].reshape(-1, 49, 2)*norm['force_std']+norm['force_mean']
    truth = truth.reshape(-1, 98)
    scores = []
    for r in read(ROOT / 'training/spans.json'):
        ids = slice(r['start'], r['end'])
        scores.append(dict(case=r['case'], body=r['body'],
            relative_l2=float(np.linalg.norm(error[ids])/np.linalg.norm(truth[ids]))))
    worst = max(r['relative_l2'] for r in scores)
    return dict(relative_l2=float(np.linalg.norm(error)/np.linalg.norm(truth)),
        worst_body_relative_l2=worst, passed=worst <= .01, per_body=scores)


def save(tag, theta):
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (DIM,) or not np.isfinite(theta).all() or abs(theta).max() > BOUND+1e-12:
        raise ValueError('Coefficient trust domain violated')
    value = dict(theta=theta.tolist(), basis_sha=sha(ROOT / 'training/algebra.npz'),
        source_model=str(SOURCE / 'models/circle/model.joblib'),
        source_sha=sha(SOURCE / 'models/circle/model.joblib'))
    path = model_root(tag) / 'adapter.json'
    if path.exists() and read(path) != value:
        raise ValueError('Do not overwrite an evaluated coefficient checkpoint')
    write(path, value)
    write(model_root(tag) / 'force_fit.json', force_score(theta))


def verify_model(tag):
    v = read(model_root(tag) / 'adapter.json')
    if v['basis_sha'] != sha(ROOT / 'training/algebra.npz') or v['source_sha'] != sha(v['source_model']):
        raise ValueError('Model evidence changed')


def table(tag, name):
    path = ROOT / 'tables' / tag / 'predictions' / (name+'.npz')
    if path.exists():
        return
    c = load(prepared_path(name))
    from body_interface import restore_force
    s = scene(name)
    norm = read(SOURCE / 'models/circle/normalization.json')
    rows, _ = old.feature_rows(s, c['raw'], c['valid'], c['starts'], norm, c['fields'])
    gp = load_model(tag, 'circle')
    prediction = restore_force(s, gp.predict(rows, np.zeros((1, 1)), np.zeros(len(rows), dtype=int)), norm, len(c['starts']))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, starts=c['starts'], prediction=prediction, truth=c['force'])
    write(path.with_suffix('.json'), dict(case=name, candidate=tag, diagnostic_only=True,
        reference_used_to_build_table=True, deployable=False))
