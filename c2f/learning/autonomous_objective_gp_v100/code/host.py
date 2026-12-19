"""Independent hidden host, identity checks, two-hour budget and no auto retry."""
from experiment import *
import argparse
import msvcrt
import psutil
import subprocess


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--launch',action='store_true')
    args=parser.parse_args()
    receipt=ROOT/'state/host.json'
    if args.launch:
        verify_sources()
        if (ROOT/'failure.json').exists() or (ROOT/'outcome.json').exists():
            raise RuntimeError('Completed/failed evidence must be reviewed before restart')
        if receipt.exists():
            saved=read(receipt)
            try:
                if abs(psutil.Process(saved['pid']).create_time()-saved['create_time']) < 1:
                    raise RuntimeError('Host already active')
            except psutil.NoSuchProcess:
                pass
        startup=subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow=0
        with (ROOT/'host.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'code/host.py')],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,startupinfo=startup,
                creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        value=dict(pid=child.pid,create_time=psutil.Process(child.pid).create_time(),root=str(ROOT))
        write(receipt,value); print(json.dumps(value),flush=True)
        return
    with (ROOT/'host.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        began=time.time()
        with (ROOT/'pipeline.log').open('a') as log:
            worker=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'code/driver.py')],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            write(ROOT/'state/worker.json',dict(pid=worker.pid,create_time=psutil.Process(worker.pid).create_time()))
            try:
                code=worker.wait(timeout=HOST_BUDGET_S)
            except subprocess.TimeoutExpired:
                process=psutil.Process(worker.pid)
                descendants=process.children(recursive=True)
                for p in reversed(descendants):
                    try:p.terminate()
                    except psutil.NoSuchProcess:pass
                process.terminate()
                psutil.wait_procs(descendants+[process],timeout=15)
                code=124
                write(ROOT/'failure.json',dict(reason='Two-hour host budget exhausted',baseline_replaced=False,
                    auto_retries=0,native_solver_timeout_s=1800))
                write(ROOT/'state/status.json',dict(stage='budget_exhausted',updated=time.time()))
        write(ROOT/'state/host_exit.json',dict(returncode=code,elapsed_s=time.time()-began))


if __name__=='__main__':
    main()
