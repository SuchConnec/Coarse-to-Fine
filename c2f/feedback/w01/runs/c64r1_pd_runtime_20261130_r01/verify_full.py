"""Verify the durable F-drive copy against the archived 90 ms validation."""
import hashlib
import json
from pathlib import Path
import time

here = Path(__file__).resolve().parent
root = Path("/mnt/f/Coarse-to-Fine/W01-C2F")
archive = root / ("c64r1_compact_training_v01/validation/initial34/rollouts/"
                  "speed_1p925/attempts/1796035086908526300/explicit_reference")
trial = root / here.name / "ram_pd_90ms"

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2<<20),b""):
            h.update(b)
    return h.hexdigest()

started = time.perf_counter()
fields = {}
before_archive = json.loads((trial/"status.json").read_text())["hashes"]
for name in ("panel_history.csv", "selected_states.bin", "otto_gpts_history.csv", "w01_native_applied.bin",
             "w01_native_force_audit.json","CONTACT_0001.rad","node_mapping.csv"):
    old,new = digest(archive/name),digest(trial/name)
    fields[name] = dict(size=(trial/name).stat().st_size,archive_sha256=old,trial_sha256=new,
                        equal=old==new and before_archive.get(name,new)==new)
check = dict(archive=str(archive),trial=str(trial),files=fields,
             full_disk_verification_s=time.perf_counter()-started)
for output in (here,trial):
    (output/"full_verification.json").write_text(json.dumps(check,indent=2))
print(json.dumps(check))
if not all(x["equal"] for x in fields.values()):
    raise RuntimeError("Full verification failed")
