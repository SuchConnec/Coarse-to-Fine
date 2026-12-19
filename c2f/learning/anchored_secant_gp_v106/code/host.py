"""Independent hidden host, single worker, hard deadline, no automatic retry."""
import argparse
import json
import msvcrt
import subprocess
import traceback
import psutil
from experiment import *


def alive(path):
    if not path.exists():
        return False
    try:
        row=read(path);p=psutil.Process(row['pid'])
        return abs(p.create_time()-row['create_time'])<.1
    except (psutil.NoSuchProcess,KeyError):
        return False


def stop_owned_worker(proc):
    try:
        p=psutil.Process(proc.pid)
    except psutil.NoSuchProcess:
        return
    owned=p.children(recursive=True)
    for child in reversed(owned):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    p.kill()
    psutil.wait_procs(owned+[p],timeout=5)


def work():
    with (ROOT/'host.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        write(ROOT/'state/host.json',dict(pid=os.getpid(),create_time=psutil.Process().create_time()))
        verify_sources()
        if not (ROOT/'state/budget.json').exists():
            now=time.time()
            write(ROOT/'state/budget.json',dict(started=now,deadline=now+WALL_S,
                fits=0,n6_calls=0,calls=[],limits=dict(fits=MAX_FITS,n6=MAX_N6,wall_s=WALL_S)))
        remaining=budget()['deadline']-time.time()
        if remaining<=0:
            raise BudgetStop('Existing deadline exhausted; no budget reset')
        with (ROOT/'pipeline.log').open('a',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'code/driver.py')],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            write(ROOT/'state/worker.json',dict(pid=proc.pid,create_time=psutil.Process(proc.pid).create_time()))
            try:
                code=proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                stop_owned_worker(proc)
                raise BudgetStop('Hard two-hour deadline')
        write(ROOT/'state/host_exit.json',dict(returncode=code,at=time.time(),elapsed_s=time.time()-budget()['started']))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--launch',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.launch:
        verify_sources()
        if any(alive(ROOT/'state'/n) for n in ('host.json','worker.json')):
            print(json.dumps(dict(already_running=True,root=str(ROOT))));return
        if (ROOT/'failure.json').exists() or (ROOT/'outcome.json').exists():
            raise RuntimeError('Terminal outcome requires review; no retry')
        if (ROOT/'state/budget.json').exists() and not args.resume:
            raise RuntimeError('Interrupted run requires --resume; same budget retained')
        startup=subprocess.STARTUPINFO()
        startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow=0
        with (ROOT/'host.log').open('a',encoding='utf-8') as log:
            p=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'code/host.py')],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,startupinfo=startup,
                creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        value=dict(pid=p.pid,create_time=psutil.Process(p.pid).create_time(),root=str(ROOT))
        write(ROOT/'state/launch_receipt.json',value)
        print(json.dumps(value),flush=True)
        return
    try:
        work()
    except BudgetStop as exc:
        write(ROOT/'outcome.json',dict(completed=False,stopped='budget_or_user',reason=str(exc),baseline_replaced=False))
        status('hard_stop',reason=str(exc))
        from driver import report
        report()
    except Exception:
        write(ROOT/'host_failure.json',dict(error=traceback.format_exc(),automatic_retries=0,baseline_replaced=False))
        raise


if __name__=='__main__':
    main()
