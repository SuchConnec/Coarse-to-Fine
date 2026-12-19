"""Server preflight: rebuild/verify six-family inputs and compare, without FEM.

    report = run_preflight(dataset_root / 'preflight/geometry')
    if not report['passed']: ...

The manager owns policy and invocation. This module does not launch processes.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import platform
import sys
import tarfile
import time

# Limit only this process's future numerical imports. No environment is launched.
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '1'

import numpy as np
import scipy

if __package__:
    from .parameterized_inputs import prepare_case, INPUT_FILES, _generator_binding, _validated_record
    from .geometry_comparison import compare_inputs
    from ._parameterized_core.mesh_adapter144 import sha
else:
    from parameterized_inputs import prepare_case, INPUT_FILES, _generator_binding, _validated_record
    from geometry_comparison import compare_inputs
    from _parameterized_core.mesh_adapter144 import sha

REFERENCE_ROOT = Path(__file__).resolve().parents[1]/'validation/geometry_reference'


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _save(path, report):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    temp.replace(path)


def _bound_references():
    manifest_path=REFERENCE_ROOT/'manifest.json'
    manifest=_read(manifest_path)
    if manifest.get('archive')!='inputs.tar.gz' or tuple(manifest.get('input_files',[]))!=INPUT_FILES:
        raise ValueError('Unsupported reference manifest')
    archive=REFERENCE_ROOT/'inputs.tar.gz'
    if sha(archive)!=manifest['archive_sha256']:
        raise ValueError('Reference archive checksum changed')
    entries=manifest['entries']
    if len(entries)!=12 or {(r['family'],r['n']) for r in entries}!={(f,n) for f in ('CC','EC','EE','CQ','EQ','QQ') for n in (6,120)}:
        raise ValueError('Expected exactly six families at n6/n120')
    for row in entries:
        _validated_record(row['record'],row['n'])
        if row['case']!=row['record']['id'] or row['case'] in ('.','..') or set(row['files'])!=set(INPUT_FILES):
            raise ValueError('Invalid reference record or file manifest')
    if manifest['atol']!=1e-12 or manifest['rtol']!=1e-10:
        raise ValueError('Reference tolerances changed')
    here=Path(__file__).resolve().parent
    signature=dict(version='geometry-preflight-v03-1',reference_manifest_sha256=sha(manifest_path),
        reference_archive_sha256=sha(archive),generator_files=_generator_binding(),
        checker_files={name:sha(here/name) for name in ('geometry_preflight.py','geometry_comparison.py')},
        environment=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                         platform=platform.platform(),machine=platform.machine(),
                         threads={key:os.environ.get(key) for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}))
    return manifest,archive,signature


def _run_key(signature):
    return hashlib.sha256(json.dumps(signature,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _existing_cache(output, report, signature, expected_paths):
    if not report.get('passed') or report.get('signature')!=signature:
        return False
    if set(report.get('output_files',{}))!=expected_paths:
        return False
    # Names are derived from the current trusted reference manifest, never from a cached path.
    return all((output/name).is_file() and sha(output/name)==report['output_files'][name] for name in expected_paths)


def run_preflight(output_dir) -> dict:
    """Write output_dir/report.json and return a report with a boolean passed.

    Fresh servers rebuild all 12 input sets under output_dir/runs/<binding>/rebuilt.
    Valid matching prepared folders and completed preflights may be reused.
    A binding includes references, code, Python, NumPy, SciPy and platform.
    A changed binding gets a separate run directory. Corrupted bound inputs fail
    rather than being silently overwritten. Exceptions are saved as failed reports.
    """
    output=Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    report=dict(passed=False,reused=False,fem_executed=False,comparisons=[])
    run=None
    started=time.perf_counter()
    try:
        manifest,archive,signature=_bound_references()
        key=_run_key(signature)
        run=output/'runs'/key
        expected_paths={f'runs/{key}/rebuilt/{row["case"]}/n{row["n"]}/{name}'
                        for row in manifest['entries'] for name in INPUT_FILES+('case.json','repaired_input.json')}
        cached=run/'report.json'
        if cached.exists():
            saved=_read(cached)
            if _existing_cache(output,saved,signature,expected_paths):
                saved['reused']=True
                _save(output/'report.json',saved)
                return saved
        report.update(signature=signature,run_key=key,output_files={})
        with tarfile.open(archive,'r:gz') as tar:
            for row in manifest['entries']:
                case,n=row['case'],row['n']
                prefix=f'{case}/n{n}'
                reference=run/'reference'/prefix
                reference.mkdir(parents=True,exist_ok=True)
                for name in INPUT_FILES:
                    member=tar.getmember(prefix+'/'+name)
                    if not member.isfile():
                        raise ValueError('Reference member must be a regular file')
                    with tar.extractfile(member) as stream:
                        data=stream.read()
                    if hashlib.sha256(data).hexdigest()!=row['files'][name]:
                        raise ValueError('Reference input checksum mismatch: '+prefix+'/'+name)
                    (reference/name).write_bytes(data)
                with tar.extractfile(prefix+'/record.json') as stream:
                    if json.load(stream)!=row['record']:
                        raise ValueError('Archived record differs from reference manifest')
                destination=run/'rebuilt'/prefix
                generated_receipt=destination/'repaired_input.json'
                preparation_reused=generated_receipt.exists()
                prepare_case(row['record'],n,destination)
                files={name:compare_inputs(reference/name,destination/name) for name in INPUT_FILES}
                report['comparisons'].append(dict(case=case,n=n,family=row['family'],
                    preparation_reused=preparation_reused,passed=all(v['passed'] for v in files.values()),files=files))
                for name in INPUT_FILES+('case.json','repaired_input.json'):
                    p=destination/name
                    report['output_files'][p.relative_to(output).as_posix()]=sha(p)
                _save(run/'report.json',report)
                _save(output/'report.json',report)
        report['passed']=all(row['passed'] for row in report['comparisons']) and len(report['comparisons'])==12
        report['summary']=dict(mesh_pairs=12,files_compared=12*len(INPUT_FILES),
            families=sorted({row['family'] for row in report['comparisons']}),
            max_abs_difference=max(v['max_abs_difference'] for row in report['comparisons'] for v in row['files'].values()
                                   if v['max_abs_difference'] is not None))
    except Exception as exc:
        report.update(passed=False,error=dict(type=type(exc).__name__,message=str(exc)))
    report['wall_s']=time.perf_counter()-started
    if run is not None:
        _save(run/'report.json',report)
    _save(output/'report.json',report)
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True,type=Path)
    result=run_preflight(parser.parse_args().output_dir)
    print(json.dumps({key:result[key] for key in ('passed','reused','fem_executed')}))
    raise SystemExit(0 if result['passed'] else 1)
