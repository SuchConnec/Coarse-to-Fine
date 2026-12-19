"""Install an isolated D-drive experiment; never modify frozen v93 evidence."""
from experiment import *
import ast
import shutil
import zipfile
from threadpoolctl import threadpool_limits


def main():
    if (ROOT/'run_manifest.json').exists():
        raise RuntimeError('Bound experiment exists; code cannot be replaced')
    if shutil.disk_usage(HOME).free < 12*2**30:
        raise RuntimeError('Need 12 GiB free on D for bounded FEM evidence')
    old.verify()
    for folder in ('code','state','tests','training','models','native','build','geometry','fem','tables','comparisons','backups'):
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    stage=Path(__file__).resolve().parent
    for p in stage.glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'))
        shutil.copy2(p,ROOT/'code'/p.name)
    shutil.copy2(stage/'PROTOCOL.md',ROOT/'PROTOCOL.md')
    for p in (SOURCE/'geometry').glob('*.npz'):
        shutil.copy2(p,ROOT/'geometry'/p.name)
    for p in ('native/contact_descriptor.dll','build/offline_contact'):
        shutil.copy2(SOURCE/p,ROOT/p)
    write(ROOT/'plan.json',dict(protocol='v100-real-FEM-window-objective-1',date='2026-10-22',
        baseline='v93',frozen_baseline=str(FROZEN),source_data=str(DATA),
        original_circle_training_rows=13167,force_TRAIN=list(old.TRAIN),
        dynamic_TRAIN=list(DYNAMIC_TRAIN),DEV=list(old.DEV),reused_heldout=list(old.TEST),
        fresh_independent_tests=0,arms=list(TAGS),coefficient_directions=DIM,
        finite_difference_step=FD_STEP,coefficient_bound=BOUND,trust_step=TRUST,
        maximum_iterations=MAX_ITERATIONS,maximum_training_native_runs=MAX_TRAIN_RUNS,
        maximum_native_runs_including_parity_validation=106,host_budget_s=HOST_BUDGET_S,
        scales=dict(force_relative=FORCE_SCALE,position_m=Q_SCALE,velocity_m_s=V_SCALE),
        loss_weights=dict(force=1.,position=1.,velocity=1.),horizons_us=[6,24,48],
        no_target_state_resets=True,no_friction_or_contact_changes=True,
        original_acceptance_unchanged=True,baseline_replaced=False))
    module('v100_installed_checks',ROOT/'code/checks.py').main()
    sources=list((SOURCE/'code').glob('*.py'))
    sources += [PHASE/'code'/n for n in ('driver.py','modal_input.py','modal_learning.py')]
    sources += [PREVIOUS/'code'/n for n in ('driver.py','diagnose.py','regularization.py')]
    sources += [old.base.ENGINE,SOURCE/'native/contact_descriptor.dll',
        HOME/'v016_learning/CURRENT_BASELINE.json']
    for family in ('circle','square'):
        sources += [SOURCE/'models'/family/n for n in ('model.joblib','normalization.json','fit.json')]
    for r in records():
        sources.append(SOURCE/'models/circle'/f"{r['case']}_body{r['body']}.npz")
    for name in set(DYNAMIC_TRAIN+old.DEV+old.TEST+old.ANCHORS+old.ECC_TRAIN):
        sources += [physical_dir(name,120)/'trajectory.npz',physical_dir(name,120)/'metrics.json',
            physical_dir(name,6)/'CONTACT_0000.rad',physical_dir(name,6)/'otto_gpts.dat',
            SOURCE/'geometry'/(name+'.npz')]
    sources += [prepared_path(n) for n in old.DEV+('T010',)]
    write(ROOT/'source_manifest.json',{str(p):sha(p) for p in dict.fromkeys(sources)})
    paths=list((ROOT/'code').glob('*.py'))
    paths += [ROOT/p for p in ('plan.json','PROTOCOL.md','tests/preflight.json')]
    write(ROOT/'run_manifest.json',{str(p):sha(p) for p in paths})
    with zipfile.ZipFile(ROOT/'backups/code_protocol.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for p in paths+[ROOT/'source_manifest.json',ROOT/'run_manifest.json']:
            archive.write(p,str(p.relative_to(ROOT)))
    verify_sources();status('ready',baseline='v93',host_budget_s=HOST_BUDGET_S)
    print('V100_INSTALLED',flush=True)


if __name__=='__main__':
    with threadpool_limits(4):main()
