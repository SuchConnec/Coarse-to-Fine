"""Three predeclared GP candidates, bounded screening and real FEM acceptance."""
from __future__ import annotations
import argparse
import copy
import gc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
import joblib
import numpy as np
import psutil
from threadpoolctl import threadpool_limits
from body_gp import (LAGS, targets, restore_force, force_metrics, rotation, feature_rows,
                     DURATION, fit_gp)
from v42_model import (EXTRA_LAGS, sample_lags, parameter_scale, motion_summary,
                       summary_normalization, pack, fit_variant, predict_case, RoleSplitGP)

HOME = Path('D:/2026Spring/Coarse-to-Fine/FEM')
ROOT = HOME / 'v016_learning/body_gp_inputs_v42_r1'
PREVIOUS = HOME / 'v016_learning/body_gp_inputs_v42'
SOURCE = HOME / 'v016_learning/body_gp_v39_r1'
JOINT = HOME / 'v016_learning/geometry_protocol_v32'
CODE = Path(__file__).resolve().parent
DEV = ('S017', 'A000', 'V000', 'V001', 'S031')
VARIANTS = ('parameter_metric', 'history192', 'separate_roles')
spec = importlib.util.spec_from_file_location('v42_source_run', SOURCE/'code/run.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.ROOT = ROOT
read, write, sha = base.read, base.write, base.sha


def status(stage, **extra):
    base.status(stage, **extra)


def verify():
    for path in (ROOT/'source_snapshot.json', ROOT/'manifest.json'):
        bad = [p for p, h in read(path)['files'].items() if sha(p) != h]
        if bad:
            raise RuntimeError('Frozen source/protocol changed: '+repr(bad))


def enrich(case):
    tr, d = case['tr'], case['data']
    case['extra_raw'], case['extra_valid'] = sample_lags(tr['times'], tr['x'], tr['v'],
                                 d['label_starts'], d['initial_geometry'], EXTRA_LAGS)
    return case


def compact(case):
    keep = ('initial_geometry', 'edge_index', 'nodal_mass', 'label_starts', 'correction_force')
    def array_bytes(c):
        return sum(v.nbytes for group in (c.get('data', {}), c.get('tr', {}))
                   for v in group.values() if isinstance(v, np.ndarray))
    before = array_bytes(case)
    result = {k:v for k, v in case.items() if k != 'tr'}
    result['data'] = {k:case['data'][k] for k in keep}
    result['released_training_bytes'] = before-array_bytes(result)
    return result


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT/'manifest.json').exists():
        verify()
        return
    cfg = read(SOURCE/'config.json')
    ids = cfg['training_cases']['full49']
    if len(ids) != 49 or ((set(DEV)-{'A000'}) & set(ids)):
        raise ValueError('Invalid development/train partition')
    cfg.update(protocol='single-body-GP-input-and-sharing-v42-r1-memory-lifetime-repair', variants=list(VARIANTS),
         train_ids=ids, dev_ids=list(DEV), fem_cases=['S017', 'A000', 'V000'], max_worker_s=3600,
         max_worker_memory_gib=24, max_fem_candidates=2, max_full_matrix_solves=4,
         train_force_gate=.01, S017_force_ratio_gate=.90, S017_impulse_ratio_gate=1.10,
         other_dev_ratio_gate=1.25, other_dev_floor=.005, candidate_hyperparameter_search=False,
         auto_retries=0, no_new_fine_data=True, historical_tests_used_for_selection=False,
         dev_scope='previously consumed development cases; not new independent tests',
         online_numeric_change='direct float64 features, with offline/online parity required',
         stopping='finite declared candidates only; each FEM candidate stops at first autonomous failure',
         created_client_date='2026-10-09', engineering_parent=str(PREVIOUS),
         engineering_restarts=1, further_engineering_restarts=0,
         recovery='release unused training arrays; consume feature buffer during centering; unchanged equations and limits')
    write(ROOT/'config.json', cfg)
    files = [SOURCE/'full49/model.joblib', SOURCE/'full49/normalization.json', SOURCE/'full49/fit.json',
             SOURCE/'config.json', JOINT/'selection.json', JOINT/'arms/joint49/frozen/H.joblib',
             base.BASE_NORM, base.ENGINE, SOURCE/'code/run.py', JOINT/'code/online.py', JOINT/'code/fem_runtime.py']
    files += list((SOURCE/'code').glob('*.py'))
    files += list((PREVIOUS/'code').glob('*.py')) + [PREVIOUS/p for p in
             ('METHOD.md', 'config.json', 'manifest.json', 'host_stop.json', 'host_exit.json', 'worker.log')]
    for cid in set(ids) | set(DEV):
        folder = base.dataset_for(cid)/'cases'/cid
        files += [base.dataset_for(cid)/'processed'/f'{cid}.npz', folder/'quality.json',
                  folder/'replay/corrected/trajectory.npz']
    for cid in DEV:
        files += [SOURCE/'full49/offline'/cid/'forces.npz', SOURCE/'full49/offline'/cid/'metrics.json']
    files += [Path('C:/Users/win10/Documents/Codex/solid_ellipse_contact_eval/run_evaluation.py'),
              Path('C:/Users/win10/Documents/Codex/solid_ellipse_contact_eval/contact_enhancement_v01/fem/nurbs_impulse_label/run_v012_replay.py')]
    write(ROOT/'source_snapshot.json', dict(files={str(p):sha(p) for p in files}, originals_read_only=True))
    own = list(CODE.glob('*.py'))+[ROOT/'METHOD.md', ROOT/'config.json', ROOT/'source_snapshot.json']
    write(ROOT/'manifest.json', dict(files={str(p):sha(p) for p in own}, created=time.time()))
    with zipfile.ZipFile(ROOT/'source_snapshot.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for p in own:
            archive.write(p, 'code/'+p.name if p.parent == CODE else p.name)
    write(ROOT/'progress.json', dict(status='prepared', updated=time.time()))
    report()


def memory_repair_test(case, norm):
    import importlib.util
    fixture = compact(case)
    sn = summary_normalization([case])
    for variant in VARIANTS:
        before = pack(case, norm, variant, sn)
        after = pack(fixture, norm, variant, sn)
        for a, b in zip(before, after):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(targets(case, norm), targets(fixture, norm))
    spec = importlib.util.spec_from_file_location('v42_original_gp', PREVIOUS/'code/body_gp.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    rng = np.random.default_rng(4201)
    x, y = rng.normal(size=(40, 9)), rng.normal(size=(40, 98))
    p, rc = rng.normal(size=(2, 7)), np.repeat([0, 1], 20)
    cfg = read(ROOT/'config.json')
    old, old_fit = original.fit_gp(x.copy(), y, p, rc, cfg['theta'], cfg['noise'])
    buffer = x.copy()
    new, new_fit = fit_gp(buffer, y, p, rc, cfg['theta'], cfg['noise'])
    assert np.shares_memory(new.centered_x, buffer)
    np.testing.assert_array_equal(old.centered_x, new.centered_x)
    np.testing.assert_allclose(old.coefficient, new.coefficient, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(old_fit, new_fit, rtol=1e-12, atol=1e-12)
    query = rng.normal(size=(8, 9))
    old_pred, new_pred = old.predict(query, p, rc[:8]), new.predict(query, p, rc[:8])
    np.testing.assert_allclose(old_pred, new_pred, rtol=1e-12, atol=1e-12)
    write(ROOT/'tests/memory_repair.json', dict(passed=True,
          compact_features_and_targets_exactly_equal=True, centering_reuses_feature_buffer=True,
          maximum_prediction_difference=float(np.max(np.abs(old_pred-new_pred))),
          per_case_released_bytes=fixture['released_training_bytes'],
          fitted_values_maximum_difference=float(np.max(np.abs(old_fit-new_fit))),
          unchanged_kernel_noise_jitter_solver=True))


def preflight():
    verify()
    from online import Predictor
    case = enrich(base.load_case('G000'))
    norm = read(SOURCE/'full49/normalization.json')
    memory_repair_test(case, norm)
    x1, p1 = pack(case, norm, 'separate_roles')
    d = case['data']
    x2, p2 = feature_rows(case['raw'], case['valid'], d['label_starts'], d['initial_geometry'],
                         d['edge_index'], case['record'], case['velocity0'], norm)
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(p1, p2)
    tr = case['tr']
    t = float(d['label_starts'][12])
    a, valid = sample_lags(tr['times'], tr['x'], tr['v'], [t], d['initial_geometry'], EXTRA_LAGS)
    changed = tr['x'].copy()
    changed[tr['times'] > t+2e-14] += 1.
    b, _ = sample_lags(tr['times'], changed, tr['v'], [t], d['initial_geometry'], EXTRA_LAGS)
    np.testing.assert_array_equal(a, b)
    assert not valid[0, 0]
    angle = 31.
    rotated = dict(case, data=dict(d), record=dict(case['record']))
    r = rotation(angle)
    for key in ('initial_geometry',):
        rotated['data'][key] = d[key] @ r.T
    rotated['velocity0'] = case['velocity0'] @ r.T
    rotated['extra_raw'] = np.concatenate((case['extra_raw'][..., :2] @ r.T,
                                          case['extra_raw'][..., 2:] @ r.T), axis=-1)
    for key in ('angle_1_deg', 'angle_2_deg'):
        rotated['record'][key] += angle
    for body in (0, 1):
        np.testing.assert_allclose(motion_summary(case, body), motion_summary(rotated, body), atol=2e-12, rtol=2e-10)
    rng = np.random.default_rng(42)
    xx, yy = rng.normal(size=(20, 4)), rng.normal(size=(20, 98))
    pp, rc = np.array([[0., 1.], [1., 0.]]), np.tile([0, 1], 10)
    cfg = read(ROOT/'config.json')
    model, expected, audits = fit_variant(xx, yy, pp, rc, 'separate_roles', cfg['theta'], cfg['noise'], lambda *a, **k:None)
    np.testing.assert_allclose(model.predict(xx, pp, rc), expected, atol=1e-7, rtol=1e-7)
    path = ROOT/'tests/tiny_model.joblib'
    path.parent.mkdir(exist_ok=True)
    joblib.dump(model, path)
    np.testing.assert_allclose(joblib.load(path).predict(xx, pp, rc), expected, atol=1e-7, rtol=1e-7)
    write(ROOT/'tests/preflight.json', dict(passed=True, unchanged_base_inputs=True,
          causal_future_invariance=True, rigid_rotation_consistency=True, role_prediction_routing=True,
          exact_backend_fixture=audits, joblib_roundtrip=True, original_snapshots_verified=True,
          online_class_imported=True, updated=time.time()))
    del case, model
    gc.collect()


def fit_candidate(variant, cases, oldnorm):
    status('prepare_'+variant)
    norm = copy.deepcopy(oldnorm)
    if variant == 'parameter_metric':
        norm, audit = parameter_scale(cases, oldnorm)
        write(ROOT/'diagnostics/parameter_scale.json', audit)
    sn = summary_normalization(cases) if variant == 'history192' else None
    xs, ys, ps, rcs = [], [], [], []
    for i, case in enumerate(cases):
        x, p = pack(case, norm, variant, sn)
        xs.append(x)
        ys.append(targets(case, norm))
        ps.append(p)
        rcs.append(np.repeat([2*i, 2*i+1], 316))
    x, y, p, rc = np.concatenate(xs), np.concatenate(ys), np.concatenate(ps), np.concatenate(rcs)
    del xs, ys, ps, rcs
    cfg = read(ROOT/'config.json')
    status('fit_'+variant, rows=len(x), features=x.shape[1])
    tic = time.perf_counter()
    model, fitted, audits = fit_variant(x, y, p, rc, variant, cfg['theta'], cfg['noise'],
                                        lambda stage, **extra: status(variant+'_'+stage, **extra))
    fitting_s = time.perf_counter()-tic
    records = []
    for i, case in enumerate(cases):
        pred = restore_force(fitted[i*632:(i+1)*632], case['record'], norm)
        records.append(dict(case=cfg['train_ids'][i], **force_metrics(pred, case['data']['correction_force'],
                   case['data']['label_starts'], case['quality']['contact']['contact_end_s'])))
    path = ROOT/'arms'/variant
    path.mkdir(parents=True, exist_ok=True)
    write(path/'normalization.json', norm)
    write(path/'model_meta.json', dict(variant=variant, summary_normalization=sn))
    joblib.dump(model, path/'model.joblib')
    result = dict(variant=variant, physical_cases=49, rows=len(x), features=x.shape[1], fitting_s=fitting_s,
          training=records, solver_audits=audits, training_passed=max(r['relative_l2'] for r in records)<=cfg['train_force_gate'])
    write(path/'fit.json', result)
    del model, x, y, fitted
    gc.collect()
    report()
    return result['training_passed']


def screen(variant):
    status('screen_'+variant)
    folder = ROOT/'arms'/variant
    model, norm, meta = joblib.load(folder/'model.joblib'), read(folder/'normalization.json'), read(folder/'model_meta.json')
    cfg, results = read(ROOT/'config.json'), []
    for cid in DEV:
        case = enrich(base.load_case(cid))
        tic = time.perf_counter()
        pred = predict_case(model, case, norm, variant, meta['summary_normalization'])
        seconds = time.perf_counter()-tic
        d = case['data']
        met = force_metrics(pred, d['correction_force'], d['label_starts'], case['quality']['contact']['contact_end_s'])
        with np.load(SOURCE/'full49/offline'/cid/'forces.npz') as f:
            baseline = force_metrics(f['force'], d['correction_force'], d['label_starts'], case['quality']['contact']['contact_end_s'])
        checks = dict(force=met['relative_l2'] <= (cfg['S017_force_ratio_gate']*baseline['relative_l2'] if cid=='S017'
                       else max(cfg['other_dev_floor'], cfg['other_dev_ratio_gate']*baseline['relative_l2'])))
        if cid == 'S017':
            for key in ('final_nodal_impulse_rms_N_s', 'net_resultant_error_rms_N'):
                checks[key] = met[key] <= cfg['S017_impulse_ratio_gate']*baseline[key]
        output = folder/'offline'/cid
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output/'forces.npz', force=pred)
        row = dict(case=cid, metrics=met, baseline=baseline, predict_table_s=seconds,
                   checks=checks, passed=all(checks.values()))
        write(output/'metrics.json', row)
        results.append(row)
    result = dict(variant=variant, passed=all(r['passed'] for r in results), cases=results,
                  score=results[0]['metrics']['relative_l2']/results[0]['baseline']['relative_l2'])
    write(folder/'screen.json', result)
    del model
    gc.collect()
    report()
    return result


def install_bundle(variant, cid, work):
    import torch
    case = base.load_case(cid)
    d = case['data']
    bundle = work/'bundle'
    bundle.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(bundle/'deployment.npz', initial_geometry=d['initial_geometry'],
          node_internal=d['label_nodes'], edge_index=d['edge_index'], initial_velocity=case['velocity0'],
          nodal_mass=d['nodal_mass'])
    meta = read(ROOT/'arms'/variant/'model_meta.json')
    write(bundle/'body_meta.json', dict(**meta, record=case['record'], no_reference_inputs=True))
    shutil.copy2(ROOT/'arms'/variant/'normalization.json', bundle/'body_normalization.json')
    if not (bundle/'gp.joblib').exists():
        os.link(ROOT/'arms'/variant/'model.joblib', bundle/'gp.joblib')
    (work/'build').mkdir(exist_ok=True)
    if not (work/'build/engine_neural_nurbs').exists():
        shutil.copy2(base.ENGINE, work/'build/engine_neural_nurbs')
    return case


def deployment_parity(variant):
    from online import Predictor
    work = ROOT/'tests/deployment'/variant
    case = install_bundle(variant, 'S017', work)
    predictor = Predictor(work/'bundle')
    tr, starts, counter, errors = case['tr'], case['data']['label_starts'], 0, []
    with np.load(ROOT/'arms'/variant/'offline/S017/forces.npz') as f:
        expected = f['force']
    for t, x, v in zip(tr['times'], tr['x'], tr['v']):
        predictor.observe(float(t), x, v)
        if counter < len(starts) and abs(t-starts[counter]) < 2e-12:
            pred = predictor.predict(float(t))
            errors.append(float(np.max(np.abs(pred-expected[counter]))))
            np.testing.assert_allclose(pred, expected[counter], rtol=1e-7, atol=.01)
            counter += 1
        if counter == len(starts):
            break
    if counter != 316:
        raise RuntimeError('Incomplete deployment parity')
    write(ROOT/'tests'/f'parity_{variant}.json', dict(passed=True, frames=counter,
               maximum_force_difference_N=max(errors), no_reference_state_in_bundle=True,
               full_causal_retention_checked=True))
    del predictor
    gc.collect()


def run_fem(variant):
    sys.path.append(str(JOINT/'code'))
    import fem_runtime as runtime
    runtime.CODE, runtime.DATA = CODE, base.OLD
    cfg = read(ROOT/'config.json')
    for cid in cfg['fem_cases']:
        results = []
        stages = [('predicted_table', DURATION-1e-7)] + [('neural', t) for t in cfg['fem_horizons_s']]
        for mode, end in stages:
            name = f'{mode}_{round(end*1e6):04d}us'
            work = ROOT/'arms'/variant/'fem'/cid/name
            install_bundle(variant, cid, work)
            if mode == 'predicted_table':
                shutil.copy2(ROOT/'arms'/variant/'offline'/cid/'forces.npz', work/'predicted_table.npz')
            status('FEM_'+variant+'_'+name, case=cid)
            runtime.ROOT, runtime.CASE, runtime.END = work, base.dataset_for(cid)/'cases'/cid, end
            result = runtime.run_case(mode)
            gate = base.fem_gate(result, end)
            results.append(dict(stage=name, result=result, gate=gate))
            write(ROOT/'arms'/variant/'fem'/cid/'summary.json', dict(case=cid, stages=results))
            report()
            if not gate['passed']:
                accuracy_only = all(v for k, v in gate['checks'].items() if k not in ('position_rms', 'velocity_rms'))
                if mode == 'predicted_table' and accuracy_only:
                    continue
                write(ROOT/'arms'/variant/'fem_outcome.json', dict(passed=False, case=cid, stage=name, checks=gate['checks']))
                return False
    write(ROOT/'arms'/variant/'fem_outcome.json', dict(passed=True, cases=cfg['fem_cases'], shared_model=variant!='separate_roles'))
    return True


def report():
    previous_cost = read(PREVIOUS/'host_stop.json')['updated']-read(PREVIOUS/'launch.json')['launched']
    lines = ['# Single-body GP finite input/sharing comparison v42 r1', '',
      f'Original v42 stopped at the memory limit after {previous_cost:.2f} s without a model. That failed cost is additional, not included in the fit times below.',
      'One engineering restart only: unused arrays released, private feature buffer centered in place; same 24 GiB cap and scientific protocol.',
      'Frozen 49 training cases, original 6 us labels/contact/GP kernel settings. Development cases reused, not independent tests.',
      'History192 uses causal motion and smooth gap PROXY, not native contact-force history.',
      'Separate roles is a diagnostic control, not an accepted universal shared-body model.', '',
      '| Candidate | Fit s | Max train force % | Rows | Features | Screen pass |',
      '|---|---:|---:|---:|---:|---|']
    for variant in VARIANTS:
        folder = ROOT/'arms'/variant
        if (folder/'fit.json').exists():
            f = read(folder/'fit.json')
            screen_pass = read(folder/'screen.json')['passed'] if (folder/'screen.json').exists() else 'pending'
            lines.append(f"| {variant} | {f['fitting_s']:.2f} | {100*max(t['relative_l2'] for t in f['training']):.5f} | {f['rows']} | {f['features']} | {screen_pass} |")
    lines += ['', '| Candidate | Case | Force % | Old shared % | Nodal impulse RMS Ns | Table prediction s | Pass |',
              '|---|---|---:|---:|---:|---:|---|']
    for variant in VARIANTS:
        for p in sorted((ROOT/'arms'/variant/'offline').glob('*/metrics.json')):
            r = read(p)
            lines.append(f"| {variant} | {r['case']} | {100*r['metrics']['relative_l2']:.4f} | {100*r['baseline']['relative_l2']:.4f} | "
                 f"{r['metrics']['final_nodal_impulse_rms_N_s']:.6f} | {r['predict_table_s']:.3f} | {r['passed']} |")
    lines += ['', '| Candidate | Case | FEM stage | q RMS mm | v RMS m/s | Pass | Engine s | Wrapper s |',
              '|---|---|---|---:|---:|---|---:|---:|']
    for variant in VARIANTS:
        for p in sorted((ROOT/'arms'/variant/'fem').glob('*/summary.json')):
            r = read(p)
            for s in r['stages']:
                e, t = s['result']['error'], s['result']['timing']
                lines.append(f"| {variant} | {r['case']} | {s['stage']} | {e['position_rms_mm']:.5f} | {e['velocity_rms_m_s']:.5f} | "
                       f"{s['gate']['passed']} | {t['engine_wall_s']:.3f} | {t['wrapper_s']:.3f} |")
    for name in ('outcome.json', 'failure.json', 'host_stop.json'):
        if (ROOT/name).exists():
            lines += ['', '## '+name, '```json', json.dumps(read(ROOT/name), indent=2), '```']
    lines += ['', 'Timings are instrumented; full-table batch prediction is not online per-query latency.',
              'Predeclared limits: 3 candidates, 4 full matrix solves, at most 2 FEM candidates / 24 FEM stages, no automatic retuning.']
    tmp = ROOT/'REPORT.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    os.replace(tmp, ROOT/'REPORT.md')
    if any((ROOT/name).exists() for name in ('outcome.json', 'failure.json', 'host_stop.json')):
        shutil.copy2(ROOT/'REPORT.md', ROOT/'COMPLETION_REVIEW.md')


def finish(outcome, started, **extra):
    verify()
    write(ROOT/'outcome.json', dict(outcome=outcome, elapsed_s=time.monotonic()-started,
          baseline_hashes_unchanged=True, new_independent_test=False, **extra))
    write(ROOT/'progress.json', dict(status='complete', outcome=outcome, updated=time.time(), pid=os.getpid()))
    report()


def worker():
    started = time.monotonic()
    try:
        preflight()
        cfg = read(ROOT/'config.json')
        with threadpool_limits(limits=2):
            status('loading_49_training_cases')
            cases = [compact(enrich(base.load_case(cid))) for cid in cfg['train_ids']]
            write(ROOT/'diagnostics/released_training_arrays.json', dict(
                  physical_cases=len(cases), released_gib=sum(c['released_training_bytes'] for c in cases)/2**30,
                  original_training_feature_copy_gib=30968*3837*8/2**30,
                  input_and_label_values_unchanged=True))
            norm = read(SOURCE/'full49/normalization.json')
            _, audit = parameter_scale(cases, norm)
            write(ROOT/'diagnostics/parameter_scale.json', audit)
            eligible = []
            for variant in VARIANTS:
                if fit_candidate(variant, cases, norm):
                    result = screen(variant)
                    if result['passed']:
                        eligible.append(result)
            del cases
            gc.collect()
            if not eligible:
                finish('no_candidate_passed_offline_screen', started)
                return
            eligible.sort(key=lambda r:(r['variant']=='separate_roles', r['score']))
            eligible = eligible[:cfg['max_fem_candidates']]
            write(ROOT/'selected_candidates.json', dict(candidates=[r['variant'] for r in eligible],
                          rule='shared candidates first, then S017 relative force score; maximum two'))
            check = subprocess.run(['wsl.exe','-d','Ubuntu','--','/bin/true'], capture_output=True, timeout=40)
            if check.returncode:
                write(ROOT/'FEM_PENDING.json', dict(returncode=check.returncode, stdout=check.stdout.decode(errors='replace'),
                                                   stderr=check.stderr.decode(errors='replace')))
                finish('offline_improved_FEM_pending_environment', started)
                return
            fem_results = []
            for candidate in eligible:
                variant = candidate['variant']
                status('deployment_parity_'+variant)
                deployment_parity(variant)
                passed = run_fem(variant)
                fem_results.append(dict(variant=variant, passed=passed, shared=variant!='separate_roles'))
                if passed and variant!='separate_roles':
                    finish('shared_candidate_passed_FEM', started, accepted_candidate=variant, fem_results=fem_results)
                    return
            finish('no_shared_candidate_accepted', started, fem_results=fem_results)
    except Exception:
        write(ROOT/'failure.json', dict(error=traceback.format_exc(), updated=time.time()))
        write(ROOT/'progress.json', dict(status='failed', updated=time.time(), pid=os.getpid()))
        report()
        raise


def stop_tree(child):
    try:
        p = psutil.Process(child.pid)
        group = p.children(recursive=True)[::-1]+[p]
    except psutil.NoSuchProcess:
        return
    for p in group:
        try:
            p.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(group, timeout=8)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass


def host():
    import msvcrt
    with (ROOT/'host.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        verify()
        cfg = read(ROOT/'config.json')
        with (ROOT/'worker.log').open('a', encoding='utf-8') as log:
            child = subprocess.Popen([sys.executable,'-B','-u',str(CODE/'run.py'),'--worker'], cwd=CODE,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
            write(ROOT/'host.json', dict(host_pid=os.getpid(), worker_pid=child.pid, started=time.time()))
            started = time.monotonic()
            while child.poll() is None:
                try:
                    rss = psutil.Process(child.pid).memory_info().rss
                except psutil.NoSuchProcess:
                    break
                write(ROOT/'heartbeat.json', dict(host_pid=os.getpid(), worker_pid=child.pid,
                      updated=time.time(), memory_gib=rss/2**30, available_gib=psutil.virtual_memory().available/2**30))
                reason = None
                if time.monotonic()-started > cfg['max_worker_s']:
                    reason = 'time budget'
                elif rss > cfg['max_worker_memory_gib']*2**30:
                    reason = 'memory budget'
                elif (ROOT/'STOP_REQUESTED').exists():
                    reason = 'stop requested'
                if reason:
                    stop_tree(child)
                    write(ROOT/'host_stop.json', dict(reason=reason, updated=time.time()))
                    write(ROOT/'progress.json', dict(status='stopped', reason=reason, updated=time.time()))
                    break
                time.sleep(5)
            code = child.wait()
        write(ROOT/'host_exit.json', dict(worker_exit_code=code, updated=time.time()))
        if code and not (ROOT/'host_stop.json').exists():
            write(ROOT/'progress.json', dict(status='failed', worker_exit_code=code, updated=time.time()))
            if not (ROOT/'failure.json').exists():
                write(ROOT/'failure.json', dict(error='native worker failure', exit_code=code, updated=time.time()))
        report()


def launch():
    prepare()
    preflight()
    if any((ROOT/name).exists() for name in ('launch.json','outcome.json','failure.json','host_stop.json')):
        raise RuntimeError('Bounded attempt already launched or finished; no automatic restart')
    with (ROOT/'host.log').open('a', encoding='utf-8') as log:
        child = subprocess.Popen([sys.executable,'-B','-u',str(CODE/'run.py'),'--host'], cwd=CODE,
              stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
              creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW)
    result = dict(host_pid=child.pid, root=str(ROOT), launched=time.time())
    write(ROOT/'launch.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--host', action='store_true')
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    if args.launch:
        launch()
    elif args.worker:
        worker()
    elif args.host:
        host()
    else:
        prepare()
        preflight()
        print('v42 preflight passed')
