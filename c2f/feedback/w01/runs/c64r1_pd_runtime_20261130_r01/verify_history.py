"""Compare short-run trajectories to the prefix of the archived 34-donor rollout."""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = Path("/mnt/f/Coarse-to-Fine/W01-C2F")
archive = root / ("c64r1_compact_training_v01/validation/initial34/rollouts/"
                  "speed_1p925/attempts/1796035086908526300/explicit_reference")
short = root / here.name / "f_pd"
result = {}
for name in ("panel_history.csv", "selected_states.bin", "otto_gpts_history.csv", "w01_native_applied.bin"):
    offset = 24 if name == 'w01_native_applied.bin' else 0
    matches = True
    checked = 0
    with (archive/name).open("rb") as full, (short/name).open("rb") as trial:
        if offset:
            matches = trial.read(16) == full.read(16)
            trial.seek(offset)
            full.seek(offset)
            checked = 16
        for chunk in iter(lambda: trial.read(1 << 20), b''):
            matches &= full.read(len(chunk)) == chunk
            checked += len(chunk)
    result[name] = dict(bytes_compared=checked, matched=matches)
print(json.dumps(result))
receipt = {"archive":str(archive),"short_run":str(short),"compared":result,
           "excluded_only_force_header_bytes":[16,24]}
(here/"archive_prefix.json").write_text(json.dumps(receipt,indent=2))
if not all(v["matched"] for v in result.values()):
    raise RuntimeError("Historical prefix differs")
