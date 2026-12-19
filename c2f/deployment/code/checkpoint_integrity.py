"""Durable, dependency-bound checkpoints; no numerical or native dependencies."""
from pathlib import Path
import hashlib
import json
import os


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sync_directory(path):
    if os.name != 'nt':
        fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_directory(path.parent)


def contained(root, relative):
    root = Path(root).resolve()
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts:
        raise RuntimeError('Unsafe checkpoint path: ' + str(relative))
    # Resolve existing ancestors explicitly: older Windows Python versions can
    # truncate the nonexistent tail in Path.resolve(strict=False).
    cursor = root / rel
    tail = []
    while not cursor.exists():
        if cursor.is_symlink():
            cursor.resolve(strict=True)
        tail.append(cursor.name)
        if cursor == cursor.parent:
            raise RuntimeError('No existing checkpoint ancestor')
        cursor = cursor.parent
    path = cursor.resolve(strict=True).joinpath(*reversed(tail))
    try:
        path.relative_to(root)
    except ValueError:
        raise RuntimeError('Checkpoint path escaped root: ' + str(relative))
    return path


def hashes(root, paths):
    root = Path(root).resolve()
    result = {}
    for path in paths:
        path = Path(path).resolve()
        rel = path.relative_to(root).as_posix()
        result[rel] = sha(contained(root, rel))
    return result


def verify_files(root, files):
    if not isinstance(files, dict) or not files:
        raise RuntimeError('Empty checkpoint file binding')
    for rel, expected in files.items():
        if sha(contained(root, rel)) != expected:
            raise RuntimeError('Checkpoint artifact changed: ' + str(rel))


class Checkpoints:
    def __init__(self, folder, binding):
        self.folder = Path(folder).resolve()
        self.binding = binding
        self.directory = self.folder / 'state/checkpoints'

    def path(self, name):
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in name):
            raise ValueError('Invalid checkpoint name')
        return self.directory / (name + '.json')

    def verify(self, name, inputs=None, outputs=None):
        path = self.path(name)
        if not path.exists():
            raise RuntimeError('Unbound cached stage requires review: ' + name)
        record = read(path)
        if record.get('schema') != 1 or record.get('stage') != name or record.get('binding') != self.binding:
            raise RuntimeError('Checkpoint binding mismatch: ' + name)
        for key, paths in (('inputs', inputs), ('outputs', outputs)):
            verify_files(self.folder, record[key])
            if paths is not None and hashes(self.folder, paths) != record[key]:
                raise RuntimeError('Checkpoint dependency set changed: ' + name)
        return record

    def verify_all(self):
        for path in self.directory.glob('*.json'):
            self.verify(path.stem)

    def seal(self, name, inputs, outputs, expected_inputs=None, provenance=None):
        current = hashes(self.folder, inputs)
        if expected_inputs is not None and current != expected_inputs:
            raise RuntimeError('Stage inputs changed during execution: ' + name)
        record = dict(schema=1, stage=name, binding=self.binding, inputs=current,
                      outputs=hashes(self.folder, outputs))
        if not record['inputs'] or not record['outputs']:
            raise RuntimeError('Stage requires inputs and outputs: ' + name)
        if provenance is not None:
            record['provenance'] = provenance
        if self.path(name).exists():
            return self.verify(name, inputs, outputs)
        write(self.path(name), record)
        return record

    def run(self, name, inputs, outputs, marker, action):
        inputs, outputs = list(inputs), list(outputs)
        if self.path(name).exists() or Path(marker).exists():
            self.verify(name, inputs, outputs)
            return action()
        before = hashes(self.folder, inputs)
        result = action()
        self.seal(name, inputs, outputs, expected_inputs=before)
        return result


def _self_test():
    """Finite infrastructure tests; every native launch is replaced by a stub."""
    import contextlib
    import gzip
    import importlib
    import sys
    import tempfile
    import types
    import unittest
    from unittest import mock

    # Keep tests in this allowed file; also run on hosts without NumPy or POSIX modules.
    stubs = {name: types.ModuleType(name) for name in
             ('fcntl', 'resource', 'numpy', 'threadpoolctl', 'io_utils', 'label_core',
              'label_pipeline', 'acceptance', 'mesh_adapter144')}
    stubs['fcntl'].flock = lambda *a: None
    stubs['fcntl'].LOCK_EX, stubs['fcntl'].LOCK_NB = 1, 2
    stubs['resource'].RUSAGE_CHILDREN = 0
    stubs['resource'].getrusage = lambda *a: types.SimpleNamespace(ru_maxrss=0)
    stubs['threadpoolctl'].threadpool_limits = lambda *a: contextlib.nullcontext()
    stubs['io_utils'].read, stubs['io_utils'].write, stubs['io_utils'].sha = read, write, sha
    stubs['mesh_adapter144'].validate = lambda *a: None
    stubs['label_pipeline'].r74 = stubs['label_core']
    stubs['label_pipeline'].offline_contact = lambda *a: None
    stubs['acceptance'].replay = lambda *a: None
    with mock.patch.dict(sys.modules, stubs):
        storage = importlib.import_module('compact_storage')
        runner_module = importlib.import_module('runner_base')
        worker_module = importlib.import_module('case_worker')

        class InfrastructureTests(unittest.TestCase):
            def setUp(self):
                self.temp = tempfile.TemporaryDirectory(prefix='batch-integrity-test-')
                self.addCleanup(self.temp.cleanup)
                self.root = Path(self.temp.name).resolve()
                self.folder = self.root/'cases/A'
                self.folder.mkdir(parents=True)
                self.package = self.root/'package'
                (self.package/'runtime/bin').mkdir(parents=True)
                (self.package/'runtime/bin/engine').write_bytes(b'engine fixture')
                for module in (worker_module, runner_module):
                    patch = mock.patch.object(module, 'PACKAGE', self.package)
                    patch.start(); self.addCleanup(patch.stop)

            def archive_fixture(self):
                core = self.folder/'core.npz';core.write_bytes(b'accepted')
                raw = self.folder/'mass_project_history.txt';raw.write_bytes(b'abc12345'*131072)
                receipt = dict(case='A',passed=True,files=hashes(self.root,[core]))
                write(self.root/'receipts/A.json',receipt)
                return raw,receipt

            def native_fixture(self):
                runner = worker_module.BatchRunner(self.folder,self.package/'runtime',self.root)
                native = self.folder/'native';native.mkdir()
                (native/'input').write_bytes(b'input')
                return runner,native,self.package/'runtime/bin/engine'

            def test_stop_after_starter_finishes_engine_and_reuses(self):
                runner,native,engine=self.native_fixture();calls=[]
                def launch(command,**kw):
                    program='engine' if str(engine) in command else 'starter'
                    calls.append(program)
                    if program=='starter':
                        (self.root/'STOP_REQUESTED').touch()
                        (self.folder/'STOP_REQUESTED').touch()
                        runner.deadline=0
                    else:kw['stdout'].write(b'NORMAL TERMINATION\n')
                    return types.SimpleNamespace(returncode=0)
                with mock.patch.object(runner_module.subprocess,'run',side_effect=launch):
                    result=runner.solver(native,engine,['input'])
                    self.assertTrue(result['normal_termination'])
                    self.assertEqual(calls,['starter','engine'])
                    with self.assertRaises(worker_module.PauseAtBoundary):runner.status('next')
                    self.assertEqual(runner.solver(native,engine,['input']),result)
                    self.assertEqual(calls,['starter','engine'])
                self.assertFalse(runner._solve_in_progress)
                (native/'engine.log').write_bytes(b'changed')
                with self.assertRaises(RuntimeError):runner.solver(native,engine,['input'])

            def test_stop_before_solver_creates_no_started_record(self):
                runner,native,engine=self.native_fixture()
                (self.root/'STOP_REQUESTED').touch()
                with mock.patch.object(runner_module.subprocess,'run',side_effect=AssertionError('native launched')):
                    with self.assertRaises(worker_module.PauseAtBoundary):runner.solver(native,engine,['input'])
                self.assertFalse((native/'started.json').exists())

            def test_native_failure_retains_started_and_blocks_retry(self):
                runner,native,engine=self.native_fixture()
                with mock.patch.object(runner_module.subprocess,'run',return_value=types.SimpleNamespace(returncode=2)):
                    with self.assertRaises(worker_module.NativeFailure):runner.solver(native,engine,['input'])
                self.assertTrue((native/'started.json').exists())
                self.assertFalse((native/'run_complete.json').exists())
                self.assertFalse(runner._solve_in_progress)
                with self.assertRaisesRegex(RuntimeError,'Incomplete prior'):runner.solver(native,engine,['input'])

            def test_stage_inputs_outputs_and_unbound_cache(self):
                a=self.folder/'input';b=self.folder/'output'
                a.write_bytes(b'a');cp=Checkpoints(self.folder,{'case':'A'})
                cp.run('physical',[a],[b],b,lambda:b.write_bytes(b'passed'))
                cp.verify('physical',[a],[b])
                a.write_bytes(b'changed')
                with self.assertRaises(RuntimeError):cp.verify('physical',[a],[b])
                a.write_bytes(b'a');b.write_bytes(b'changed')
                with self.assertRaises(RuntimeError):cp.verify_all()
                with self.assertRaisesRegex(RuntimeError,'Unbound cached'):
                    cp.run('unbound',[a],[b],b,lambda:self.fail('unbound cache used'))

            def test_physical_mapping_probe_seed_import_and_tamper(self):
                runner,_,_=self.native_fixture();runner.configure()
                seed=self.package/'seeds/A';files={}
                def seeded(rel,content):
                    p=seed/rel;p.parent.mkdir(parents=True,exist_ok=True)
                    if isinstance(content,dict):write(p,content)
                    else:p.write_bytes(content)
                    files[rel]=sha(p)
                for n in (6,120):
                    prefix='data/physical/A/n'+str(n)+'/'
                    for name in worker_module.base.INPUTS:seeded(prefix+name,b'input')
                    source=dict(manifest=dict(engine_sha=sha(self.package/'runtime/bin/engine'),
                        inputs={name:files[prefix+name] for name in worker_module.base.INPUTS}),normal_termination=True)
                    seeded(prefix+'source_run_complete.json',source)
                    seeded(prefix+'metrics_r03.json',dict(case='A',n=n,passed=True,checks={'physical':True}))
                    seeded(prefix+'trajectory.npz',b'certified seed trajectory')
                    seeded(prefix+'engine.log',b'NORMAL TERMINATION')
                seeded('data/labels/A/mapping/mapping.json',{'internal_ids':[1]})
                seeded('data/labels/A/probe/probe.npz',b'certified probe')
                seeded('data/labels/A/probe/audit.json',{'probe_cap_s':1e-7})
                write(seed/'seed_manifest.json',dict(case='A',files=files))
                integrity=worker_module.StageIntegrity(self.folder,'A',runner,{'case':'A'})
                with mock.patch.object(runner_module.subprocess,'run',side_effect=AssertionError('seed reran FEM')):
                    worker_module.import_seed('A',self.folder,runner,integrity)
                    integrity.verify_existing()
                    worker_module.import_seed('A',self.folder,runner,integrity)
                (self.folder/'data/labels/A/probe/probe.npz').write_bytes(b'tampered')
                with self.assertRaises(RuntimeError):integrity.verify_existing()

            def test_physical_pause_after_collect_resumes_without_new_solve(self):
                runner,_,_=self.native_fixture();runner.configure()
                base=worker_module.base;integrity=worker_module.StageIntegrity(self.folder,'A',runner,{'case':'A'})
                d=base.physical_dir('A',6);d.mkdir(parents=True)
                for name in base.INPUTS:(d/name).write_bytes(b'input')
                solves=[];pause=[True]
                def collect(folder):
                    if not (folder/'trajectory.npz').exists():(folder/'trajectory.npz').write_bytes(b'trajectory')
                def physical(job):
                    if not (d/'run_complete.json').exists():
                        solves.append('native')
                        write(d/'run_complete.json',{'normal_termination':True})
                        for name in ('mass_project_matrix.txt','mass_project_history.txt','engine.log'):
                            (d/name).write_bytes(b'native output')
                    base.collect(d)
                    if pause[0]:raise worker_module.PauseAtBoundary()
                    result={'case':'A','n':6,'passed':True};write(d/'metrics_r03.json',result)
                    return result
                with contextlib.ExitStack() as stack:
                    for module,name,value in ((base,'collect',collect),(base,'probe',lambda *a:None),
                            (base.r74,'mapping',lambda *a:None),(base.r74,'labels',lambda *a:None),
                            (worker_module.gate,'physics',physical),(base,'replay',lambda *a:None)):
                        stack.enter_context(mock.patch.object(module,name,value,create=True))
                    integrity.install()
                    with self.assertRaises(worker_module.PauseAtBoundary):integrity.run_physical(6)
                    integrity.checkpoints.verify_all()
                    pause[0]=False
                    integrity.run_physical(6)
                    self.assertEqual(solves,['native'])
                    integrity.checkpoints.verify('physical_6',*integrity.physical(6)[:2])
                    (d/'trajectory.npz').write_bytes(b'tampered')
                    with self.assertRaises(RuntimeError):integrity.run_physical(6)

            def test_unbound_quality_and_legacy_physics_are_rejected(self):
                runner,_,_=self.native_fixture();runner.configure()
                integrity=worker_module.StageIntegrity(self.folder,'A',runner,{'case':'A'})
                write(integrity.label/'quality_r03.json',{'passed':True})
                with self.assertRaisesRegex(RuntimeError,'Unbound cached'):integrity.verify_existing()
                write(worker_module.base.physical_dir('A',6)/'metrics.json',{'passed':True})
                with self.assertRaisesRegex(RuntimeError,'Unbound legacy'):integrity.run_physical(6)

            def test_archive_complete_idempotent_and_readonly(self):
                raw,receipt=self.archive_fixture()
                storage.compact(self.folder,self.root,receipt)
                self.assertFalse(raw.exists())
                marker=self.folder/'finalization.json';before=marker.stat().st_mtime_ns
                self.assertTrue(storage.verify_finalization(self.folder,self.root,receipt)['archive_complete'])
                storage.compact(self.folder,self.root,receipt)
                self.assertEqual(before,marker.stat().st_mtime_ns)

            def test_archive_rename_manifest_crash_recovery(self):
                raw,receipt=self.archive_fixture();original=storage.write
                def fail_manifest(path,value):
                    if Path(path).name=='lossless_archive.json':raise OSError('simulated manifest failure')
                    return original(path,value)
                with mock.patch.object(storage,'write',side_effect=fail_manifest):
                    with self.assertRaises(OSError):storage.compact(self.folder,self.root,receipt)
                self.assertTrue(raw.exists());self.assertTrue(raw.with_name(raw.name+'.gz').exists())
                storage.compact(self.folder,self.root,receipt)
                storage.verify_finalization(self.folder,self.root,receipt)

            def test_archive_manifest_unlink_crash_recovery(self):
                raw,receipt=self.archive_fixture()
                with mock.patch.object(Path,'unlink',side_effect=OSError('simulated unlink failure')):
                    with self.assertRaises(OSError):storage.compact(self.folder,self.root,receipt)
                self.assertTrue((self.folder/'lossless_archive.json').exists());self.assertTrue(raw.exists())
                storage.compact(self.folder,self.root,receipt)
                storage.verify_finalization(self.folder,self.root,receipt)

            def test_wrong_unbound_gzip_retains_original(self):
                raw,receipt=self.archive_fixture()
                with gzip.open(raw.with_name(raw.name+'.gz'),'wb') as f:f.write(b'wrong')
                with self.assertRaises(RuntimeError):storage.compact(self.folder,self.root,receipt)
                self.assertTrue(raw.exists())

            def test_missing_and_corrupted_archives_fail_even_without_source(self):
                raw,receipt=self.archive_fixture();storage.compact(self.folder,self.root,receipt)
                archive=raw.with_name(raw.name+'.gz');saved=archive.read_bytes()
                archive.write_bytes(b'corrupt')
                with self.assertRaises(RuntimeError):storage.verify_finalization(self.folder,self.root,receipt)
                archive.write_bytes(saved);archive.unlink()
                with self.assertRaises(OSError):storage.compact(self.folder,self.root,receipt)
                self.assertFalse(raw.exists())

            def test_receipt_change_invalidates_finalization(self):
                _,receipt=self.archive_fixture();storage.compact(self.folder,self.root,receipt)
                receipt['changed']=True;write(self.root/'receipts/A.json',receipt)
                with self.assertRaises(RuntimeError):storage.verify_finalization(self.folder,self.root,receipt)

            def test_solver_inputs_are_never_compacted(self):
                _,receipt=self.archive_fixture()
                protected=self.folder/'contact_input.bin';protected.write_bytes(b'x'*2**20)
                write(self.folder/'run_complete.json',{'manifest':{'inputs':{'contact_input.bin':sha(protected)}}})
                storage.compact(self.folder,self.root,receipt)
                self.assertTrue(protected.exists())

        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(InfrastructureTests))
        return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    import sys
    if sys.argv[1:] != ['--self-test']:
        raise SystemExit('Usage: checkpoint_integrity.py --self-test')
    sys.modules['checkpoint_integrity'] = sys.modules[__name__]
    raise SystemExit(_self_test())
