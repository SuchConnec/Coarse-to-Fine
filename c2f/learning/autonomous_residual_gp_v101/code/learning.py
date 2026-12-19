"""Full-output 16-inducing-history GP mean residual; no output truncation."""
from experiment import *
import joblib
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist


def kernel(x, z, length):
    r = np.sqrt(3.)*cdist(x, z)/length
    return (1.+r)*np.exp(-r)


def features(x, a):
    return solve_triangular(a['chol'], kernel(x, a['Z'], float(a['length'])).T,
                            lower=True, check_finite=False).T


class ResidualGP:
    def __init__(self, base, a, u):
        self.base, self.a, self.u = base, a, u

    def predict(self, x, parameters, row_context):
        original = self.base.predict(x, parameters, row_context)
        return original + features(x, self.a) @ self.u


def save(tag, u):
    u = np.asarray(u, dtype=float)
    if u.shape != (M, OUTPUTS) or not np.isfinite(u).all():
        raise ValueError('Invalid full-output inducing coefficients')
    p = ROOT / 'models' / tag / 'coefficients.npz'
    if p.exists():
        np.testing.assert_array_equal(load(p)['U'], u)
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, U=u)
    write(p.with_suffix('.json'), dict(sha=sha(p), zero=bool(not np.any(u)),
        inducing_sha=sha(ROOT/'training/inducing.npz') if np.any(u) else None,
        baseline_model=str(SOURCE/'models/circle/model.joblib'),
        interpretation='MAP/kernel mean residual; no calibrated posterior variance'))


def verify_model(tag):
    p = ROOT/'models'/tag/'coefficients.npz'
    r = read(p.with_suffix('.json'))
    if r['sha'] != sha(p) or (not r['zero'] and r['inducing_sha'] != sha(ROOT/'training/inducing.npz')):
        raise ValueError('Checkpoint or inducing histories changed')


def load_model(tag, family):
    verify_model(tag)
    gp = joblib.load(SOURCE/'models'/family/'model.joblib')
    u = load(ROOT/'models'/tag/'coefficients.npz')['U']
    if family != 'circle' or not np.any(u):
        return gp
    return ResidualGP(gp, load(ROOT/'training/inducing.npz'), u)


def reference_rows(name, norm):
    c = load(prepared_path(name))
    rows, _ = old.feature_rows(scene(name), c['raw'], c['valid'], c['starts'], norm, c['fields'])
    return rows


def autonomous_rows(name, folder, norm):
    from body_gp import sample_history
    s = scene(name)
    a = load(folder/'online_history.npz')
    t, states = a['query_times'], a['query_states']
    np.testing.assert_allclose(t, np.arange(399)*TAU, atol=2e-12, rtol=0)
    current = np.concatenate((states[:, :, :2]-s.x0, states[:, :, 4:6]), axis=-1)
    index = np.maximum(np.arange(len(t))[:, None]-[4,2,1,0], 0)
    valid = (np.arange(len(t))[:, None] >= [4,2,1,0]).astype(float)
    provider = old.ContactSet(ROOT/'native/contact_descriptor.dll', s,
                             [(('0','1'), physical_dir(name,6)/'otto_gpts.dat')])
    try:
        values = np.asarray([provider.evaluate(r[:, :2], r[:, 4:6])[0] for r in states])
    finally:
        provider.close()
    fields = values[index]*valid[:, :, None, None]
    rows, _ = old.feature_rows(s, current[index], valid, t, norm, fields)
    return rows


def farthest(x, count):
    chosen, distance = [0], np.full(len(x), np.inf)
    for _ in range(count-1):
        d = cdist(x, x[chosen[-1]:chosen[-1]+1])[:, 0]**2
        distance = np.minimum(distance, d)
        distance[chosen] = -1
        chosen.append(int(np.argmax(distance)))
    return chosen


def initialize(base_folders):
    if (ROOT/'training/algebra.npz').exists():
        return
    began = time.perf_counter()
    norm = read(SOURCE/'models/circle/normalization.json')
    bycase, p, y, x, spans = {}, [], [], [], []
    offset = 0
    for r in records():
        name, body = r['case'], r['body']
        if name not in old.TRAIN:
            raise ValueError('Non-TRAIN force row encountered')
        if name not in bycase:
            bycase[name] = reference_rows(name, norm)
        arrays = load(SOURCE/'models/circle'/f'{name}_body{body}.npz')
        pp, yy = arrays['prediction'], arrays['truth']
        n = len(pp)
        x.append(bycase[name][body*n:(body+1)*n])
        p.append(((pp-norm['force_mean'])/norm['force_std']).reshape(n, OUTPUTS))
        y.append(((yy-norm['force_mean'])/norm['force_std']).reshape(n, OUTPUTS))
        spans.append(dict(case=name, body=body, start=offset, end=offset+n))
        offset += n
    x, p, y = np.concatenate(x), np.concatenate(p), np.concatenate(y)
    gp = joblib.load(SOURCE/'models/circle/model.joblib')
    # Verify original cached predictions and row ordering before using analytic losses.
    indices = np.arange(0, len(x), 173)
    check = gp.predict(x[indices], np.zeros((1,1)), np.zeros(len(indices), dtype=int))
    np.testing.assert_allclose(check, p[indices], atol=3e-8, rtol=2e-7)
    pools, provenance = [], []
    for name in DYNAMIC_TRAIN:
        auto = autonomous_rows(name, base_folders[name], norm)
        frames = np.array([20,120,300])
        sample = np.r_[frames,frames+399]
        from body_interface import restore_force
        reconstructed = restore_force(scene(name),gp.predict(auto[sample],np.zeros((1,1)),
            np.zeros(len(sample),dtype=int)),norm,len(frames))
        expected = load(base_folders[name]/'online_history.npz')['predicted_force'][frames]
        np.testing.assert_allclose(reconstructed,expected,atol=1e-3,rtol=2e-6)
        for source, xx in [('reference', bycase[name]),('autonomous', auto)]:
            ids = np.arange(0, len(xx), 6)
            pools.append(xx[ids])
            provenance += [dict(case=name, source=source, body=int(i//399), frame=int(i%399)) for i in ids]
    pool = np.concatenate(pools)
    refids = [i for i, r in enumerate(provenance) if r['source']=='reference']
    autoids = [i for i, r in enumerate(provenance) if r['source']=='autonomous']
    selected = [refids[i] for i in farthest(pool[refids], M//2)]
    # Autonomous anchors complement reference anchors instead of duplicating t=0.
    distances = np.min(cdist(pool[autoids],pool[selected])**2,axis=1)
    for _ in range(M//2):
        index = int(np.argmax(distances))
        selected.append(autoids[index])
        distances = np.minimum(distances,cdist(pool[autoids],pool[autoids[index]:autoids[index]+1])[:,0]**2)
        distances[index] = -1
    z = pool[selected]
    length = float(np.exp(gp.theta[1]))
    chol = np.linalg.cholesky(kernel(z,z,length)+1e-8*np.eye(M))
    a = dict(Z=z, length=length, chol=chol)
    phi = features(x,a)
    labels = y.reshape(-1,49,2)*norm['force_std']+norm['force_mean']
    denominator = float(np.sum(labels*labels)/norm['force_std']**2*FORCE_SCALE**2)
    gram = phi.T @ phi/denominator
    cross = phi.T @ (p-y)/denominator
    np.savez_compressed(ROOT/'training/inducing.npz', **a)
    np.savez_compressed(ROOT/'training/algebra.npz', phi=phi, prediction=p, truth=y,
                        gram=gram, cross=cross, denominator=denominator,
                        force_std=norm['force_std'], force_mean=norm['force_mean'])
    write(ROOT/'training/spans.json', spans)
    write(ROOT/'training/inducing.json', dict(points=[provenance[i] for i in selected],
        feature_count=x.shape[1], rows=len(x), train_only=True, length_frozen_from_v93=length,
        output_dimensions=OUTPUTS, trainable_coefficients=M*OUTPUTS,
        initialization_s=time.perf_counter()-began))
    fit = np.linalg.solve(gram+PRIOR/(M*OUTPUTS)*np.eye(M), -cross)
    save('force_only', fit)
    write(ROOT/'models/force_only/force_fit.json', force_score(fit))


_ALG = None


def algebra():
    global _ALG
    if _ALG is None:
        _ALG = load(ROOT/'training/algebra.npz')
    return _ALG


def analytic(u):
    a = algebra()
    err = a['prediction']-a['truth']+a['phi'] @ u
    loss = float(np.sum(err*err)/a['denominator']+PRIOR*np.mean(u*u))
    grad = 2*(a['gram'] @ u+a['cross'])+2*PRIOR*u/u.size
    return loss, grad


def force_score(u):
    a = algebra()
    err = (a['prediction']-a['truth']+a['phi']@u)*a['force_std']
    truth = a['truth'].reshape(-1,49,2)*a['force_std']+a['force_mean']
    truth = truth.reshape(-1,98)
    rows = []
    for r in read(ROOT/'training/spans.json'):
        ids = slice(r['start'], r['end'])
        rows.append(dict(case=r['case'], body=r['body'], relative_l2=float(np.linalg.norm(err[ids])/np.linalg.norm(truth[ids]))))
    worst = max(r['relative_l2'] for r in rows)
    return dict(relative_l2=float(np.linalg.norm(err)/np.linalg.norm(truth)),
                worst_body_relative_l2=worst, passed=worst<=.01, per_body=rows)


def admissible(u):
    # Training-only trust region. No clipping is applied to online forces.
    if force_score(u)['passed']:
        return u
    for _ in range(12):
        u = u*.5
        if force_score(u)['passed']:
            return u
    raise ValueError('Unable to satisfy the unchanged 1% TRAIN force gate')


def table(tag,name):
    from body_interface import restore_force
    p = ROOT/'tables'/tag/'predictions'/(name+'.npz')
    if p.exists():
        return
    c = load(prepared_path(name))
    norm = read(SOURCE/'models/circle/normalization.json')
    rows = reference_rows(name,norm)
    gp = load_model(tag,'circle')
    pred = restore_force(scene(name), gp.predict(rows,np.zeros((1,1)),np.zeros(len(rows),dtype=int)),norm,len(c['starts']))
    p.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(p,starts=c['starts'],prediction=pred,truth=c['force'])
    write(p.with_suffix('.json'),dict(diagnostic_only=True,deployable=False,case=name,candidate=tag))
