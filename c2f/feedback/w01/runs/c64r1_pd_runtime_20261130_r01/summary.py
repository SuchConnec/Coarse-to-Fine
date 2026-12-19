"""Collate archived matched W01 performance experiments and equality checks."""
import json
from pathlib import Path
import re
from compare import selected_state_counts

here = Path(__file__).resolve().parent
root = Path("/mnt/f/Coarse-to-Fine/W01-C2F") / here.name

def read(path):
    return json.loads(path.read_text())

rows = {}
for name in ("f_pd","f_off","ram_pd","ram_pd_all","ram_off","ram_nominal","ram_bare",
             "ram_pd_timed","ram_pd_90ms","ram_off_90ms","ram_pd_repeat"):
    status = read(root/name/"status.json")
    native = (root/name/"CONTACT_0001.out").read_text(errors="replace")
    match = re.search(r"TOTAL NUMBER OF CYCLES\s*:\s*(\d+)",native)
    corrected = selected_state_counts(root/name)
    if isinstance(status.get("cycles"),list) and match:
        corrected.update(last_logged_cycles=status["cycles"],cycles=int(match.group(1)))
    if any(status.get(key) != value for key,value in corrected.items()):
        status.update(corrected)
        for path in (root/name/"status.json",here/(name+".json")):
            path.write_text(json.dumps(status,indent=2)+"\n")
    rows[name] = {k:status[k] for k in ("lane","wall_s","user_s","system_s","stage_s","copy_outputs_to_f_s",
                  "normal","rc","voluntary_switches","involuntary_switches","hash_before_archive_s",
                  "setup_engine_copy_s","end_s","step_s","tmpfs","model_tmpfs","cpu","hashes",
                  "selected_state_records","selected_state_record_bytes","selected_state_trailing_bytes") if k in status}
    rows[name]["cycles"] = int(match.group(1)) if match else None
    rows[name]["applied"] = (status.get("audit") or {}).get("applied_cells")
    log = (root/name/"engine.log").read_text(errors="replace")
    updates = re.findall(r"NC=\s*(\d+).*?\n\s*ELAPSED TIME=\s*([0-9.]+)",log)
    rows[name]["engine_elapsed_by_cycle"] = {i:float(t) for i,t in updates
                    if int(i) in (1000,10000,27000,28000,40000,80000,120000,160000)}
checks = {}
for a,b in (("f_pd","ram_pd"),("f_pd","ram_pd_all"),("f_pd","ram_pd_timed"),("f_pd","ram_pd_repeat"),("ram_bare","ram_off"),
            ("f_off","ram_off")):
    checks[a+"__"+b] = {file: rows[b]["hashes"].get(file) == digest
                         for file,digest in rows[a]["hashes"].items()}
trace_prefix = {}
for name,original in (("trace_pd","f_pd"),("trace_off","f_off"),("ram_off","ram_off_90ms")):
    pair = {}
    for item in ("selected_states.bin","panel_history.csv","otto_gpts_history.csv","w01_native_applied.bin"):
        path = root/name/item
        if not path.exists():
            continue
        with path.open("rb") as short, (root/original/item).open("rb") as reference:
            equal = True
            if item == "w01_native_applied.bin":
                equal = short.read(16) == reference.read(16)
                short.seek(24)
                reference.seek(24)
            for block in iter(lambda:short.read(1<<20),b""):
                equal &= block == reference.read(len(block))
        pair[item] = equal
    trace_prefix[name] = pair
first,*remaining = read(here/"late_cpu_samples.json")
last = remaining[-1]
wsl_cpu = {}
for cpu in ("cpu2","cpu3"):
    ticks = [b-a for a,b in zip(first["jiffies"][cpu],last["jiffies"][cpu])]
    wsl_cpu[cpu] = dict(sample_seconds=last["monotonic"]-first["monotonic"],
                        busy_percent=100*(1-(ticks[3]+ticks[4])/sum(ticks[:8])))
result = dict(speed_m_s=1.925,training_donors=34,trials=rows,byte_equivalence=checks,
              full=read(here/"full_verification.json"),correct_timing=read(root/"ram_pd_timed"/"w01_correct_timing.json"),
              wait_channels=read(here/"wait_channels.json"),traced_file_syscalls=read(here/"syscall_summary.json"),
              trace_trajectory_prefix_equal=trace_prefix,
              late_windows_host=read(here/"windows_host.json"),
              repeat_windows_host=read(here/"windows_host_during_pd_repeat.json"),
              late_wsl_core_usage=wsl_cpu,
              mount_types={"/mnt/f":"9p","/dev/shm":"tmpfs"},archive=str(root))
for output in (root,here):
    (output/"native_performance_summary.json").write_text(json.dumps(result,indent=2))
print(json.dumps({k:(v["wall_s"],v["cycles"],v["normal"]) for k,v in rows.items()}))
if not all(all(items.values()) for items in checks.values()):
    raise RuntimeError("Control trajectory equivalence failed")
