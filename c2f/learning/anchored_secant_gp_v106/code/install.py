"""Install isolated v106; source models and accepted physical data are read-only."""
from experiment import *
import ast
import shutil
import zipfile
import platform
from threadpoolctl import threadpool_limits


def main():
    if (ROOT/'run_manifest.json').exists():raise RuntimeError('Existing v106 must not be overwritten')
    if shutil.disk_usage(HOME).free<8*2**30:raise RuntimeError('Need 8 GiB free on D')
    old.verify()
    for name in ('code','state','tests','training','models','native','build','geometry','fem','tables','comparisons','backups'):
        (ROOT/name).mkdir(parents=True,exist_ok=True)
    stage=Path(__file__).resolve().parent
    for p in stage.glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'));shutil.copy2(p,ROOT/'code'/p.name)
    shutil.copy2(stage/'PROTOCOL.md',ROOT/'PROTOCOL.md')
    for p in (SOURCE/'geometry').glob('*.npz'):shutil.copy2(p,ROOT/'geometry'/p.name)
    for name in NEW:shutil.copy2(PERTURB/'geometry'/(name+'.npz'),ROOT/'geometry'/(name+'.npz'))
    for p in ('native/contact_descriptor.dll','build/offline_contact'):shutil.copy2(SOURCE/p,ROOT/p)
    write(ROOT/'plan.json',dict(version='v106',baseline='v93',date='2026-10-23',
        candidates=[dict(name=t,difference_noise=n) for t,n in CANDIDATES],
        method='Frozen mean, nominally anchored finite-difference GP conditioning',
        dynamic_train=list(DYNAMIC_TRAIN),dev=list(old.DEV),regression_tests=list(old.TEST),
        new_physical_data=False,perturbation_source=str(PERTURB),
        limits=dict(candidate_fits=MAX_FITS,n6_calls=MAX_N6,execution_wall_s=WALL_S),
        selection='TRAIN dynamics only; soft nominal anchors measured, not exact',
        baseline_replaced=False,independent_tests_started=False,
        literature='https://papers.nips.cc/paper_files/paper/2002/file/5b8e4fd39d9786228649a8a8bec4e008-Paper.pdf'))
    with threadpool_limits(4):module('v106_preflight',ROOT/'code/checks.py').preflight()
    sources=read(MATRICES/'source_manifest.json')
    for p in (MATRICES/'training/x.npy',MATRICES/'training/y.npy',MATRICES/'training/data.json'):
        sources[str(p)]=sha(p)
    for name in NEW:
        paths=[prepared_path(name),PERTURB/'data_receipts'/(name+'.json'),PERTURB/'geometry'/(name+'.npz')]
        for n in (6,120):
            paths += [physical_dir(name,n)/p for p in ('CONTACT_0000.rad','trajectory.npz','metrics.json')]
        paths += [physical_dir(name,6)/'otto_gpts.dat']
        for p in paths:sources[str(p)]=sha(p)
    write(ROOT/'source_manifest.json',sources)
    paths=list((ROOT/'code').glob('*.py'))+list((ROOT/'geometry').glob('*.npz'))+[
        ROOT/'PROTOCOL.md',ROOT/'plan.json',ROOT/'tests/preflight.json',
        ROOT/'native/contact_descriptor.dll',ROOT/'build/offline_contact']
    write(ROOT/'run_manifest.json',{str(p):sha(p) for p in paths})
    write(ROOT/'environment.json',dict(python=sys.executable,version=sys.version,platform=platform.platform(),threads=4))
    with zipfile.ZipFile(ROOT/'backups/code_protocol.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in paths+[ROOT/'source_manifest.json',ROOT/'run_manifest.json']:
            z.write(p,str(p.relative_to(ROOT)))
    verify_sources();status('ready',baseline='v93',candidates=2,n6_limit=MAX_N6,execution_wall_s=WALL_S)


if __name__=='__main__':main()
