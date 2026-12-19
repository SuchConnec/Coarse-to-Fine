"""Force-objective algebra, split, deployment and unchanged gate fixtures."""
from experiment import *
import ast
import learning


def fixtures():
    rng = np.random.default_rng(100)
    u, _ = np.linalg.qr(rng.normal(size=(98,3)))
    a, k = rng.normal(size=(17,98)), rng.normal(size=(5,17))
    zero = np.zeros(4)
    np.testing.assert_array_equal(learning.transform(a,u,zero), a)
    theta = np.array([.002,-.003,.001,.004])
    np.testing.assert_allclose(k @ learning.transform(a,u,theta),
        learning.transform(k @ a,u,theta), atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(learning.transform(a,u,np.full(4,.01)),1.01*a,atol=1e-12)
    if not set(DYNAMIC_TRAIN) <= set(old.TRAIN) or set(DYNAMIC_TRAIN) & set(old.DEV+old.TEST):
        raise ValueError('Split leak')
    return dict(zero_identity=True, coefficient_prediction_equivalence=True,
        all_output_modes_retained=True, dynamics_TRAIN_only=True)


def algebra_checks():
    a = load(ROOT / 'training/algebra.npz')
    theta = np.array([.002,-.003,.001,.004])
    actual = learning.force_score(theta)['relative_l2']/FORCE_SCALE
    expected = np.linalg.norm(learning.force_residual(theta))
    np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-10)
    # Check real GP coefficient transport on actual own-body features.
    norm = read(SOURCE / 'models/circle/normalization.json')
    c = load(prepared_path('T010')); s = scene('T010')
    pick = np.array([0,20,70,130,200,398])
    rows,_ = old.feature_rows(s,c['raw'][pick],c['valid'][pick],c['starts'][pick],norm,c['fields'][pick])
    original = learning.load_model('zero','circle')
    context = np.zeros(len(rows), dtype=int)
    prediction = original.predict(rows,np.zeros((1,1)),context)
    original.coefficient = learning.transform(original.coefficient,a['basis'],theta)
    changed = original.predict(rows,np.zeros((1,1)),context)
    desired = learning.transform(prediction,a['basis'],theta)
    delta = float(abs(changed-desired).max()*norm['force_std'])
    np.testing.assert_allclose(changed,desired,atol=1e-7,rtol=1e-7)
    write(ROOT / 'tests/training_algebra.json',dict(passed=True,
        sufficient_statistic_force_loss_error=abs(actual-expected),real_GP_prediction_max_n=delta))


def main():
    for p in (ROOT / 'code').glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'))
    previous = module('v100_acceptance_fixture', PHASE / 'code/driver.py')
    b75 = HOME / 'v016_learning/eccentric_candidate_balance_v97'
    rows = {n:read(b75 / 'comparisons' / ('B75_'+n+'.json')) for n in old.DEV}
    if not previous.improvement(rows)['eligible']:
        raise ValueError('Original acceptance changed')
    selected = read(HOME / 'v016_learning/CURRENT_BASELINE.json')
    if selected['selected_version'] != 'v93':
        raise ValueError('Expected the user-selected v93 baseline')
    old.verify()
    write(ROOT / 'tests/preflight.json',dict(passed=True,original_acceptance_fixture=True,**fixtures()))
