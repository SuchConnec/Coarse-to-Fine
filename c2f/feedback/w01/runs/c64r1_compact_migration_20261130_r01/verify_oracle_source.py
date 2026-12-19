"""Compare the 1.95 m/s R1 oracle scoring input to its retained R2 source sequentially."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from fit_w01_grid_conditional_force_gp import TARGET_HEADER
from run_contact_stability_bound import HEAD, NODE
from run_reference_feedback import write_status
from score_w01_radial_grid import observer_slots, outer_ids, read_metadata


def scoring_digest(path, geometry):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        magic, total, moving, records, captures = TARGET_HEADER.unpack(stream.read(TARGET_HEADER.size))
        if magic != b"W01NAT2\0" or records != captures + 1 or captures < 360000:
            raise ValueError(f"Unexpected native target clock or extent: {path}")
        nodes = np.fromfile(stream, dtype=NODE, count=total)
        ordered = nodes[nodes["role"] != 0]
        slots = observer_slots(ordered["id"], outer_ids(read_metadata(geometry.parent)))
        if len(ordered) != moving or len(slots) != 64 or np.any(ordered["role"][slots] != 1):
            raise ValueError(f"Unexpected common outer material node mapping: {geometry}")
        layout = np.dtype(HEAD + [("hub", "<f8", 5), ("state", "<f8", (moving, 6))])
        for first in range(0, 360000, 4096):
            count = min(4096, 360000 - first)
            block = np.fromfile(stream, dtype=layout, count=count)[::4]
            np.testing.assert_array_equal(block["cycle"], np.arange(first, first + count, 4))
            digest.update(np.ascontiguousarray(block["tt"]))
            digest.update(np.ascontiguousarray(block["state"][:, slots, :4]))
    return digest.hexdigest()


if __name__ == "__main__":
    pilot = Path("F:/Coarse-to-Fine/W01-C2F/direct_intercept_speed_stage1_20261125_r01/cases/speed_1p95")
    audit = json.loads((pilot / "target_r1_025/target_audit.json").read_bytes())
    source = audit["source_target"]
    original = pilot / "target_r1_025/w01_target.bin"
    old_hash = scoring_digest(original, pilot / "coarse_r1/geometry.json")
    source_hash = scoring_digest(Path(source["path"]), Path(audit["source_geometry"]["path"]))
    passed = old_hash == source_hash
    write_status(HERE / "legacy_oracle_reference.json", dict(
        passed=passed, frames=90000, speed_m_s=1.95, original=str(original), original_target_sha256=audit["sha256"],
        retained_source=source, source_geometry=audit["source_geometry"],
        clock_outer_xy_and_native_velocity_sha256=dict(original=old_hash, retained=source_hash)))
    print(f"R1 and retained R2 oracle scoring rows equal: {passed}", flush=True)
    raise SystemExit(0 if passed else 1)
