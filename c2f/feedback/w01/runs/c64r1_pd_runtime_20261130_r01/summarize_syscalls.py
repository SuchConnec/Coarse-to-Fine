"""Count file-related syscalls in the short trace, excluding tracer timing."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

here = Path(__file__).resolve().parent
root = Path("/mnt/f/Coarse-to-Fine/W01-C2F") / here.name
result = {}
for lane in ("off","pd"):
    run = root / ("trace_" + lane)
    by_path = defaultdict(Counter)
    totals = Counter()
    for line in (run/"syscalls.log").read_text(errors="replace").splitlines():
        call = re.match(r"^\s*(?:\d+\s+)?(\w+)\((.*)\)\s+=\s+(.+)$",line)
        if not call:
            continue
        op,args,outcome = call.groups()
        totals[op] += 1
        if op in ("openat","newfstatat","access","statx","stat","open"):
            m = re.search(r'"([^"]*)"',args)
            path = m.group(1) if m else ""
        else:
            path = ""
        if not path:
            m = re.search(r"^\d+<([^>]+)>",args)
            path = m.group(1) if m else "(unattributed)"
        by_path[Path(path).name or path][op + ("_failed" if outcome.startswith("-1") else "")] += 1
    result[lane] = dict(cycles=json.loads((run/"status.json").read_text())["cycles"],
            totals=totals, by_path=dict(sorted(by_path.items(),key=lambda item:sum(item[1].values()),reverse=True)))
for output in (root,here):
    (output/"syscall_summary.json").write_text(json.dumps(result,indent=2))
for lane,row in result.items():
    print(lane, row["cycles"],list(row["by_path"].items())[:12])
