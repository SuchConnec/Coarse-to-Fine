"""Aggregate kernel wait-channel samples for our profiling processes only."""
from collections import Counter
import json
from pathlib import Path
import time

here = Path(__file__).resolve().parent
froot = Path('/mnt/f/Coarse-to-Fine/W01-C2F') / here.name
ram_prefix = 'w01_' + here.name + '_'
counts = {}
while not (here / 'f_off.json').exists():
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if not (proc/'comm').read_text().strip().startswith('engine'):
                continue
            cwd = (proc/'cwd').resolve(strict=True)
            if cwd.parent == froot:
                name = cwd.name
            elif cwd.name.startswith(ram_prefix):
                name = cwd.name[len(ram_prefix):]
            else:
                continue
            tally = Counter()
            samples = 0
            while proc.exists():
                try:
                    stat = (proc/'stat').read_text().split(') ')[1].split()
                    key = stat[0] + ' ' + (proc/'wchan').read_text().strip()
                    tally[key] += 1
                    samples += 1
                    if samples % 50 == 1:
                        counts[name] = dict(pid=proc.name,samples=samples,counts=tally,
                                            recent_io=(proc/'io').read_text().splitlines(),
                                            faults=dict(minor=int(stat[7]),major=int(stat[9])))
                        (here/'wait_channels.json').write_text(json.dumps(counts,indent=2))
                    time.sleep(.08)
                except (FileNotFoundError,ProcessLookupError):
                    break
            if name in counts:
                counts[name].update(samples=samples,counts=tally)
                (here/'wait_channels.json').write_text(json.dumps(counts,indent=2))
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
    time.sleep(.2)
