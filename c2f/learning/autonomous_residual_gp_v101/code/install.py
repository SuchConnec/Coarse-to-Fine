"""Install audited scripts on D; preserve all frozen source experiments."""
from experiment import *
import ast
import shutil
import zipfile


def main():
    if (ROOT/'run_manifest.json').exists():
        raise RuntimeError('Bound experiment already exists')
    if shutil.disk_usage(HOME).free<12*2**30:
        raise RuntimeError('Need 12 GiB free on D')
    old.verify()
    for name in ('code','state','tests','training','models','native','build','geometry','fem','tables','comparisons','backups','prepared'):
        (ROOT/name).mkdir(parents=True,exist_ok=True)
    stage=Path(__file__).resolve().parent
    for p in stage.glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'))
        shutil.copy2(p,ROOT/'code'/p.name)
    shutil.copy2(stage/'PROTOCOL.md',ROOT/'PROTOCOL.md')
    for p in (SOURCE/'geometry').glob('*.npz'):
        shutil.copy2(p,ROOT/'geometry'/p.name)
    for p in ('native/contact_descriptor.dll','build/offline_contact'):
        shutil.copy2(SOURCE/p,ROOT/p)
    write(ROOT/'plan.json',dict(version='v101',baseline='v93',date='2026-10-22',
        arms=['v93_reused',*TAGS],force_train=list(old.TRAIN),dynamic_train=list(DYNAMIC_TRAIN),
        dev=list(old.DEV),reused_tests=list(old.TEST),fresh_tests=FRESH_RECORDS,
        limits=dict(updates=MAX_UPDATES,n6_calls=MAX_N6,wall_s=HOST_BUDGET_S),
        inducing_count=M,output_dimensions=OUTPUTS,output_truncation=False,
        kernel='v93 length, unit-variance Matern32; frozen 8 reference + 8 autonomous TRAIN inducing histories',
        updates='SPSA dynamics gradient plus exact force/prior gradient; two TRAIN scenes per pair',
        force_scale=FORCE_SCALE,q_scale=Q_SCALE,v_scale=V_SCALE,prior=PRIOR,
        windows_us=[24,48,96],full_horizon_s=END,
        early_stop='Two consecutive six-update full-TRAIN checks without >=1% objective reduction',
        fresh_gate='Only after unchanged DEV and <=10% regression gates; fresh no-case regression >10%, mean q/v >=5% better',
        baseline_replaced=False))
    module('v101_preflight',ROOT/'code/checks.py').preflight()
    sources=list((SOURCE/'code').glob('*.py'))
    sources += [PHASE/'code/driver.py',old.base.ENGINE,HOME/'v016_learning/CURRENT_BASELINE.json']
    sources += [SOURCE/'models'/family/n for family in ('circle','square')
                for n in ('model.joblib','normalization.json','fit.json')]
    sources += [SOURCE/'native/contact_descriptor.dll',SOURCE/'build/offline_contact']
    sources += [Path(old.base.__file__),Path(old.base.r74.__file__),
        old.PARENT/'code/autonomous.py',old.V89/'code/online.py',old.V89/'code/geometry_mass.py',
        old.V90/'code/eccentric_geometry.py',
        HOME/'v016_learning/shape_family_gp_v84/vendor/body_gp.py',
        HOME/'v016_learning/shape_family_gp_v84/vendor/body_interface.py']
    for r in records():
        sources += [SOURCE/'models/circle'/f"{r['case']}_body{r['body']}.npz",prepared_path(r['case'])]
    for name in set(DYNAMIC_TRAIN+old.DEV+old.TEST+old.ANCHORS+old.ECC_TRAIN):
        sources += [physical_dir(name,120)/'trajectory.npz',physical_dir(name,120)/'metrics.json',
            physical_dir(name,6)/'CONTACT_0000.rad',physical_dir(name,6)/'otto_gpts.dat',
            SOURCE/'geometry'/(name+'.npz')]
    for family in ('circle','square'):
        a=SOURCE/'models'/family/'model.joblib';b=FROZEN/'models'/family/'model.joblib'
        if not b.exists() or sha(a)!=sha(b):
            raise ValueError('Frozen baseline model missing or mismatched')
    write(ROOT/'source_manifest.json',{str(p):sha(p) for p in dict.fromkeys(sources)})
    paths=list((ROOT/'code').glob('*.py'))+[ROOT/'plan.json',ROOT/'PROTOCOL.md',ROOT/'tests/preflight.json']
    write(ROOT/'run_manifest.json',{str(p):sha(p) for p in paths})
    with zipfile.ZipFile(ROOT/'backups/code_protocol.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for p in paths+[ROOT/'source_manifest.json',ROOT/'run_manifest.json']:
            archive.write(p,str(p.relative_to(ROOT)))
    verify_sources()
    status('ready',baseline='v93',maximum_updates=24,maximum_n6=200,wall_budget_s=14400)


if __name__=='__main__':main()
