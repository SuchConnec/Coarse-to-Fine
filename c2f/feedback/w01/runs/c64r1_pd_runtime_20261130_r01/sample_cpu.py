"""Monitor the late trials' WSL logical CPU usage and native process CPU time."""
import json
from pathlib import Path
import time

here = Path(__file__).resolve().parent
out = here/"late_cpu_samples.json"
prefix = "w01_"+here.name+"_"
rows = []
while not (here/"ram_pd_repeat.json").exists():
    cpu = {line.split()[0]:list(map(int,line.split()[1:])) for line in Path("/proc/stat").read_text().splitlines()
           if line.startswith(("cpu2 ","cpu3 "))}
    procs = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if not (proc/"comm").read_text().startswith("engine"):
                continue
            stat = (proc/"stat").read_text().split(") ")[1].split()
            scratch = (proc/"cwd").resolve()
            procs.append(dict(pid=int(proc.name),cpu=int(stat[36]),user_ticks=int(stat[11]),
                              sys_ticks=int(stat[12]),trial=scratch.name.removeprefix(prefix)))
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
    rows.append(dict(wall=time.time(),monotonic=time.monotonic(),jiffies=cpu,engines=procs))
    out.write_text(json.dumps(rows))
    time.sleep(5)
