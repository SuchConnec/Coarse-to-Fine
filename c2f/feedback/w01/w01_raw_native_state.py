"""W01 true free-coarse native state format, admission and readback. Uses only the standard library."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile

from run_reference_feedback import sha256


NAME = "w01_raw_c64r1_state.bin"
CONFIG = "w01_raw_c64r1_state.cfg"
STEP = 2.5e-7
WIDTH = 129
PREFIX = struct.Struct("<8sIId")
AXIS = struct.Struct("<iid")
TIME = struct.Struct("<qd")
STRIDE = TIME.size + 16 * WIDTH
BASE = Path("F:/Coarse-to-Fine/W01-C2F" if os.name == "nt" else "/mnt/f/Coarse-to-Fine/W01-C2F")
F_DRIVE = Path("F:/" if os.name == "nt" else "/mnt/f")
POLICY = "native_state_policy.json"
PROVEN = BASE / "c64r1_native_state_sidecar_20261130_r01"
EXPANSION = BASE / "c64r1_speed_extension_20261127_r01"
WIDE_EXPANSION = BASE / "c64r1_wide_speed_20261202_r01"
BUILD = PROVEN / "build_buffered_v2"
EXECUTABLE = BUILD / "engine_w01_raw_state"
RECEIPT = PROVEN / "validation_summary.json"


def read(path):
    return json.loads(path.read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def axes(geometry):
    wheel = geometry["wheel_nodes"]
    check(geometry["level"] == "C64R1" and geometry["nodes"] == 339 and geometry["dt_cap_s"] == STEP and
          geometry["angular_elements"] == 64 and geometry["radial_elements"] == 1 and
          wheel == list(range(1, 129)) and geometry["selected_nodes"] == wheel + [129]
          and geometry["hub_id"] == 129, "Not the frozen W01 C64R1 topology")
    return [(node, axis) for node in wheel[64:] for axis in (0,1)] + [(geometry["hub_id"], 1)]


def write_config(folder):
    xy = axes(read(folder / "geometry.json"))
    with (folder / CONFIG).open("x", encoding="ascii") as stream:
        stream.write(f"W01_RAW_C64R1_STATE_V1 339 {WIDTH} {STEP:.17g}\n")
        for node, axis in xy:
            stream.write(f"{node} {axis}\n")


def path_on_f(path):
    try:
        return Path(path).resolve().relative_to(F_DRIVE.resolve()).as_posix().casefold()
    except ValueError:
        return None


def expected_policy(root, manifest):
    relative = path_on_f(root)
    if relative is None or manifest.get("grid") != "C64R1":
        return None
    policy = dict(schema="w01-free-coarse-native-state-policy-v1", grid="C64R1",
                  dataset_path_on_f=relative, asset="coarse_r1", role="train",
                  native_state_schema="w01-free-coarse-native-state-v1",
                  instrument_validation_on_f=path_on_f(RECEIPT))
    if manifest.get("schema") == "w01-wide-speed-cohort-v1" and relative == path_on_f(WIDE_EXPANSION):
        speeds = manifest["representative_native_speeds_m_s"]
        check(len(speeds) == len(set(speeds)) and set(speeds) <= set(manifest["candidate_training_speeds_m_s"]),
              f"Invalid representative training speeds for wide W01 archive: {root}")
        return dict(policy, manifest_sha256=sha256(root / "manifest.json"), representative_speeds_m_s=speeds)
    if manifest.get("schema") == "w01-extended-speed-cohort-v1":
        return dict(policy, manifest_sha256=sha256(root / "manifest.json"), selected_training_only=True,
                    exclude_preexisting_batches=["batch_001"] if relative == path_on_f(EXPANSION) else [])
    return None


def publish_policy(root):
    """Enroll a staged F-drive W01 C64R1 cohort without changing its frozen manifest."""
    root = Path(root).resolve()
    if path_on_f(root) is None:
        return None
    policy = expected_policy(root, read(root / "manifest.json"))
    if policy is None:
        return None
    dest = root / POLICY
    if not dest.exists():
        with NamedTemporaryFile(dir=root, prefix=".native-state-policy-", delete=False) as out:
            temp = Path(out.name)
            try:
                out.write((json.dumps(policy, ensure_ascii=True, indent=2)+"\n").encode("utf8"))
                out.flush()
                os.fsync(out.fileno())
            except BaseException:
                out.close()
                temp.unlink(missing_ok=True)
                raise
        try:
            try:
                os.link(temp, dest)
            except FileExistsError:
                pass
        finally:
            temp.unlink()
    check(read(dest) == policy, f"Native state policy conflicts with the staged W01 manifest: {dest}")
    return dest


def eligible(root, job):
    root = Path(root).resolve()
    if job.asset != "coarse_r1" or job.role != "train" or path_on_f(root) is None:
        return False
    if not (root / POLICY).is_file():
        if (root / ".w01_extended_stage.json").is_file() and (root / "manifest.json").is_file():
            check(expected_policy(root, read(root / "manifest.json")) is None,
                  f"Staged W01 cohort requires its native state policy: {root}")
        return False
    manifest = read(root / "manifest.json")
    policy = expected_policy(root, manifest)
    check(policy is not None and read(root / POLICY) == policy, f"Native state policy and W01 manifest disagree: {root}")
    if "representative_speeds_m_s" in policy:
        return job.speed in policy["representative_speeds_m_s"]
    protected = set(manifest["inherited_training_speeds_m_s"] + manifest["development_speeds_m_s"] +
                    manifest["expansion_test_speeds_m_s"])
    protected.update(manifest.get("test_speeds_m_s", []))
    protected.update(manifest.get("inherited_reserved_speeds_m_s", []))
    selections = root / "selections"
    for batch in policy["exclude_preexisting_batches"]:
        prior = read(selections / (batch + ".json"))
        protected.update(row["speed_m_s"] for row in prior["selected"])
    if not (selections / "adaptive_policy.json").is_file():
        return False
    adaptive = read(selections / "adaptive_policy.json")
    development = adaptive["validation_plan"]["development_speeds_m_s"]
    protected.update(development)
    if job.speed in protected or job.speed not in manifest["candidate_training_speeds_m_s"]:
        return False
    for path in sorted(selections.glob("batch_[0-9][0-9][0-9].json")):
        choice = read(path)
        if choice.get("schema") == "w01-extended-reference-acquisition-v1" and any(
                s["speed_m_s"] == job.speed for s in choice["selected"]):
            return True
    return False


def approved_profile(base_engine):
    receipt, build = read(RECEIPT), read(BUILD / "build.json")
    check(receipt["schema"] == "w01-free-coarse-native-state-validation-v1" and receipt["passed"] is True
          and receipt["new_state"]["native_cycles"] > 51624 and receipt["active_contact_cycles"] > 0
          and receipt["historical_raw_observer_prefix_bitwise_equal"] is True
          and set(receipt["legacy_outputs"]) == {"selected_states.bin", "otto_gpts_history.csv", "panel_history.csv",
                                                "node_mapping.csv", "CONTACTT01"}
          and receipt["new_state"]["every_fourth_q_v_bitwise_equal"] is True
          and receipt["new_state"]["original_observer_sha256"] == receipt["legacy_outputs"]["selected_states.bin"]["original"]
          and all(row["identical"] is True for row in receipt["legacy_outputs"].values())
          and receipt["baseline_sha256"] == build["baseline_sha256"] == sha256(base_engine)
          and receipt["state_engine_sha256"] == build["engine_sha256"] == sha256(EXECUTABLE),
          "Native raw observer has not passed the same-source Engine and contact comparison")
    return dict(schema="w01-free-coarse-native-state-v1", validation=str(RECEIPT),
                validation_sha256=sha256(RECEIPT), engine_sha256=build["engine_sha256"])


def observer_header(stream):
    raw = stream.read(PREFIX.size)
    check(len(raw) == PREFIX.size and PREFIX.unpack(raw) == (b"W01RAW1\0", 1, WIDTH, STEP), "Unknown W01 raw-state header")
    table = stream.read(WIDTH*AXIS.size)
    check(len(table) == WIDTH*AXIS.size, "Truncated W01 axis mapping")
    return list(AXIS.iter_unpack(table)), raw + table


def open_native_state(path, *, expected_sha256=None):
    """Memory-map absolute q and old-half-step v. A displacement slice is rows['q'][slice]-q0."""
    import numpy as np

    path = Path(path)
    if expected_sha256 is not None:
        check(sha256(path) == expected_sha256, "The native state bytes differ from the raw-attempt receipt")
    with path.open("rb") as stream:
        table, header = observer_header(stream)
    rows, tail = divmod(path.stat().st_size-len(header), STRIDE)
    check(rows > 0 and tail == 0, "Incomplete native state file")
    dtype = np.dtype([("cycle", "<i8"), ("t", "<f8"), ("q", "<f8", WIDTH), ("vminus", "<f8", WIDTH)])
    records = np.memmap(path, mode="r", offset=len(header), dtype=dtype, shape=(rows,))
    return dict(records=records, external_node=np.array([r[0] for r in table], dtype="<i4"),
                axis=np.array([r[1] for r in table], dtype="<i4"), q0=np.array([r[2] for r in table]))


def verify(folder, native_cycles):
    """Validate all native rows, every original observer timestamp and each corresponding axis value."""
    check(sys.byteorder == "little", "The native state reader requires little-endian words")
    geom = read(folder / "geometry.json")
    expected = axes(geom)
    with (folder / "node_mapping.csv").open(newline="", encoding="ascii") as f:
        mapping = {int(row["external_id"]): (float(row["x"]), float(row["y"])) for row in csv.DictReader(f)}
    selected = {node:i for i,node in enumerate(geom["selected_nodes"])}
    obs_index = [1 + 4*selected[node]+axis for node,axis in expected]
    obs_size = 8*(1+4*len(selected))
    old = folder / "selected_states.bin"
    native = folder / NAME
    digest = hashlib.sha256()
    observed_digest = hashlib.sha256()
    seen = 0
    with native.open("rb", buffering=1 << 20) as stream, old.open("rb", buffering=1 << 20) as original:
        table, header = observer_header(stream)
        check([(n,k) for n,k,_ in table] == expected and all(math.isfinite(q) and
              abs(mapping[n][k]-q) <= 1e-12 for n,k,q in table), "Native axis or reference coordinates disagree")
        digest.update(header)
        for start in range(0, native_cycles, 512):
            count = min(512, native_cycles-start)
            block = stream.read(count*STRIDE)
            check(len(block) == count*STRIDE, "Truncated native raw-state history")
            digest.update(block)
            for j in range(count):
                cycle = start+j
                offset = j*STRIDE
                i,t = TIME.unpack_from(block, offset)
                check(i == cycle and math.isfinite(t) and abs(t-cycle*STEP) < 4e-12, f"Native cycle/time mismatch: {cycle}")
                if cycle % 4 == 0:
                    raw = original.read(obs_size)
                    check(len(raw) == obs_size and raw[:8] == block[offset+8:offset+16], f"Original clock mismatch: {cycle}")
                    observed_digest.update(raw)
                    obs = memoryview(raw).cast("Q")
                    new = memoryview(block)[offset+16:offset+STRIDE].cast("Q")
                    check(all(new[k] == obs[col] and new[WIDTH+k] == obs[col+2] for k,col in enumerate(obs_index)),
                          f"Original native position/old-half-step velocity differs: {cycle}")
                    seen += 1
        check(not stream.read(1) and not original.read(1), "Different archived native and observer extents")
    return dict(schema="w01-free-coarse-native-state-v1", file=NAME, sha256=digest.hexdigest(),
                grid=geom["level"], speed_m_s=geom["drive_speed_mps"],
                geometry_sha256=sha256(folder/"geometry.json"), mapping_sha256=sha256(folder/"node_mapping.csv"),
                original_observer_sha256=observed_digest.hexdigest(),
                size_bytes=native.stat().st_size, native_cycles=native_cycles, original_observer_frames_checked=seen,
                native_step_s=STEP, force_axes=WIDTH, native_record_bytes=STRIDE, first_native_cycle=0,
                last_native_cycle=native_cycles-1, axis_order="external node ID then zero-based XY axis; outer 64 XY, hub Y",
                kinematics="q is absolute position, u=q-q0 (axis header), v is the uncorrected native old-half-step velocity",
                native_source="Independent free C64R1 raw Engine solve", every_fourth_q_v_bitwise_equal=True)
