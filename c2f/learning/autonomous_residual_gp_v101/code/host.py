"""Detached hidden host with a four-hour deadline and no automatic retry."""
from experiment import *
import argparse
import msvcrt
import psutil
import subprocess


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--launch',action='store_true')
    args=parser.parse_args()
    if args.launch:
        verify_sources()
        for f in ('failure.json','outcome.json','state/budget.json'):
            if (ROOT/f).exists():
                raise RuntimeError('Existing run must be reviewed; no automatic fresh budget: '+f)
        startup=subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow=0
        with (ROOT/'host.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'code/host.py')],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,startupinfo=startup,
                creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        receipt=dict(pid=child.pid,create_time=psutil.Process(child.pid).create_time(),root=str(ROOT))
        write(ROOT/'state/host.json',receipt)
        print(json.dumps(receipt),flush=True)
        return
    with (ROOT/'host.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b'0');lock.flush()
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        began=time.time()
        if (ROOT/'state/budget.json').exists():
            raise RuntimeError('Existing global budget cannot be reset')
        write(ROOT/'state/budget.json',dict(started=began,deadline=began+HOST_BUDGET_S,
            updates=0,n6_calls=0,other_calls=0,calls=[],limits=dict(updates=24,n6=200,wall_s=14400)))
        with (ROOT/'pipeline.log').open('a') as log:
            worker=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'code/driver.py')],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            write(ROOT/'state/worker.json',dict(pid=worker.pid,create_time=psutil.Process(worker.pid).create_time()))
            try:
                code=worker.wait(timeout=max(1,HOST_BUDGET_S-(time.time()-began)))
            except subprocess.TimeoutExpired:
                p=psutil.Process(worker.pid)
                children=p.children(recursive=True)
                for child in reversed(children):
                    try:child.kill()
                    except psutil.NoSuchProcess:pass
                p.kill()
                psutil.wait_procs(children+[p],timeout=5)
                code=124
                write(ROOT/'outcome.json',dict(completed=False,stopped='hard_deadline',
                    baseline_replaced=False,reason='Four-hour global limit reached',budget=budget()))
                status('hard_deadline_stop')
                (ROOT/'REPORT.md').write_text('# v101 stopped at the global four-hour deadline\n\n'
                    'No baseline replacement. Partial evidence is retained. See outcome.json and state/budget.json.\n',encoding='utf-8')
        write(ROOT/'state/host_exit.json',dict(returncode=code,elapsed_s=time.time()-began))


if __name__=='__main__':
    main()
