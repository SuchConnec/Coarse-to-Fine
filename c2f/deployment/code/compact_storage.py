"""Verified, recoverable in-place gzip archives and read-only finalization checks."""
from pathlib import Path
import gzip
import hashlib
import os
from checkpoint_integrity import contained, read, write, sha, sync_directory, verify_files

ALLOW={"nodal_trajectory.txt","coarse_total_force.txt","contact_input.bin","contact_output.bin",
       "mass_project_history.txt","local_quadrature_trace.csv","boundary_history.bin"}


def unpack_hash(p):
    h=hashlib.sha256();size=0
    with gzip.open(p,"rb") as f:
        for b in iter(lambda:f.read(4*2**20),b""):h.update(b);size+=len(b)
    return h.hexdigest(),size


def same_bytes(source, archive):
    with Path(source).open('rb') as a, gzip.open(archive, 'rb') as b:
        while True:
            left, right = a.read(4*2**20), b.read(4*2**20)
            if left != right:return False
            if not left:return True


def _context(folder, root, receipt):
    folder, root = Path(folder).resolve(), Path(root).resolve()
    cid = receipt.get('case')
    if not isinstance(cid,str) or Path(cid).name != cid or cid in ('.','..'):
        raise RuntimeError('Invalid archive case')
    if folder != contained(root, 'cases/'+cid) or receipt.get('passed') is not True:
        raise RuntimeError('Unaccepted/out-of-root archive')
    receipt_path = contained(root, 'receipts/'+cid+'.json')
    if read(receipt_path) != receipt:raise RuntimeError('Archive receipt differs from disk')
    verify_files(root,receipt['files'])
    return folder, root, receipt_path


def _eligible(p):
    return p.name in ALLOW or p.suffix=='.rst' or (p.name.startswith('time_') and p.name.endswith('_state.csv'))


def _verify_manifest(folder, state):
    if state.get('codec') != 'gzip-1' or not isinstance(state.get('files'),dict):
        raise RuntimeError('Invalid archive manifest')
    for rel, item in state['files'].items():
        source = contained(folder, rel)
        archive = contained(folder, item['archive'])
        if not _eligible(source) or archive != source.with_name(source.name+'.gz'):
            raise RuntimeError('Invalid archive member: '+rel)
        if (archive.stat().st_size != item['compressed_bytes'] or sha(archive) != item['compressed_sha256']
                or unpack_hash(archive) != (item['original_sha256'], item['original_bytes'])):
            raise RuntimeError('Archive verification failed: '+rel)
        if source.exists() and (source.stat().st_size != item['original_bytes'] or sha(source) != item['original_sha256']):
            raise RuntimeError('Archived original changed: '+rel)


def verify_finalization(folder, root, receipt):
    """Read-only. Return the marker, or raise on any receipt/archive discrepancy."""
    folder, root, receipt_path = _context(folder,root,receipt)
    marker=read(folder/'finalization.json');manifest=folder/'lossless_archive.json'
    if (marker.get('schema') != 1 or marker.get('archive_complete') is not True
            or marker.get('case') != receipt['case']
            or marker.get('receipt_sha256') != sha(receipt_path)
            or marker.get('manifest_sha256') != sha(manifest)):
        raise RuntimeError('Finalization binding mismatch')
    state=read(manifest);_verify_manifest(folder,state)
    if any(contained(folder,rel).exists() for rel in state['files']):
        raise RuntimeError('Archive finalization still has pending originals')
    return marker


def compact(folder, root, receipt):
    """Resume incomplete compaction; publish finalization only after full verification."""
    folder,root,receipt_path=_context(folder,root,receipt)
    finalization=folder/'finalization.json'
    if finalization.exists():
        verify_finalization(folder,root,receipt)
        return read(folder/'lossless_archive.json')
    protected={(root/p).resolve() for p in receipt['files']}
    for r in folder.rglob('run_complete.json'):
        protected.update(contained(r.parent,n) for n in read(r).get('manifest',{}).get('inputs',{}))
    manifest=folder/'lossless_archive.json'
    state=read(manifest) if manifest.exists() else dict(codec='gzip-1',files={})
    _verify_manifest(folder,state)
    if any(contained(folder,rel) in protected for rel in state['files']):
        raise RuntimeError('Archive overlaps protected inputs/artifacts')
    for z in folder.rglob('*.gz'):
        source=z.with_name(z.name[:-3])
        if _eligible(source) and not source.exists() and source.relative_to(folder).as_posix() not in state['files']:
            raise RuntimeError('Orphan unbound archive: '+str(z))
    for p in sorted(folder.rglob('*')):
        if not p.is_file() or p.resolve() in protected or not _eligible(p):continue
        if p.stat().st_size<2**20:continue
        key=p.relative_to(folder).as_posix();p=contained(folder,key)
        z=contained(folder,key+'.gz');original=sha(p);size=p.stat().st_size
        if key not in state['files']:
            if z.exists():
                if not same_bytes(p,z):raise RuntimeError('Unbound archive differs from original: '+str(z))
            else:
                tmp=contained(folder,key+'.gz.partial')
                with p.open('rb') as src,gzip.open(tmp,'wb',compresslevel=1) as dst:
                    for b in iter(lambda:src.read(4*2**20),b''):dst.write(b)
                if not same_bytes(p,tmp):raise RuntimeError('Lossless verification failed')
                with tmp.open('r+b') as f:os.fsync(f.fileno())
                os.replace(tmp,z);sync_directory(z.parent)
            if sha(p)!=original or unpack_hash(z)!=(original,size):raise RuntimeError('Original changed during compression')
            with z.open('r+b') as f:os.fsync(f.fileno())
            sync_directory(z.parent)
            state['files'][key]=dict(archive=z.relative_to(folder).as_posix(),original_sha256=original,
                original_bytes=size,compressed_sha256=sha(z),compressed_bytes=z.stat().st_size,verified_decompression=True)
            write(manifest,state)
        if sha(p)!=state['files'][key]['original_sha256']:raise RuntimeError('Original changed before removal')
        p.unlink();sync_directory(p.parent)
    state['saved_bytes']=sum(x['original_bytes']-x['compressed_bytes'] for x in state['files'].values())
    write(manifest,state);_verify_manifest(folder,state)
    write(finalization,dict(schema=1,case=receipt['case'],archive_complete=True,
        manifest_sha256=sha(manifest),receipt_sha256=sha(receipt_path)))
    verify_finalization(folder,root,receipt)
    return state
