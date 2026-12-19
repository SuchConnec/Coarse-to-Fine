"""Recover an entire W01 R1 native target from the surviving R2 plus compact layout."""
from argparse import ArgumentParser
import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np

from w01_inventory import BASE, CANON, HERE, TARGET, digest, exact_local, file_path, r2_survivor, read, require, stamp

sys.path.insert(0, str(HERE.parents[1]))
from compact_w01_donor import _manifest
from run_contact_stability_bound import NODE

PREFIX = struct.Struct("<8siiqq")
MAGIC = b"W01NAT2\0"


def frames(moving):
    return np.dtype([("clock_and_hub", "V68"), ("state", "V48", (moving,))])


def recover(package, speed, output=None):
    """Hash all original R2 bytes and all reconstructed R1 bytes; optionally write a new file."""
    package = exact_local(package)
    pack = _manifest(package, speed)
    target = read(package / "target_audit.json")
    source, _, _ = r2_survivor(package.parent.name, target)
    require(target["operation"].startswith("Bitwise restriction of R2 inner/outer rings and hub")
            and target["active_dofs"] == 129 and target["sha256"] == pack["source_artifacts"]["target"]["sha256"],
            "Expected audited R2-to-R1 projection")
    before = stamp(source)
    require(before["size"] == target["source_target"]["bytes"], "R2 source size differs")
    with np.load(package / "native_layout.npz", allow_pickle=False) as layout:
        nodes = layout["nodes"]
    moving = nodes[nodes["role"] != 0]
    require(nodes.dtype == NODE and len(nodes) == 339 and len(moving) == 129
            and moving["id"].tolist() == target["coarse_moving_external_ids"],
            "Native R1 node table differs from audited order")
    count = target["capture_cells"]
    prefix = PREFIX.pack(MAGIC, len(nodes), len(moving), count+1, count) + nodes.tobytes()
    result = hashlib.sha256()
    total = 0

    def emit(data):
        nonlocal total
        result.update(data)
        total += len(data)
        if output is not None:
            output.write(data)

    with source.open("rb") as stream:
        head = stream.read(PREFIX.size)
        tag, nsource, moving_source, records, captures = PREFIX.unpack(head)
        require(tag == MAGIC and nsource == 403 and moving_source == 193 and
                records == captures+1 and captures >= count, "Unexpected surviving R2 layout")
        table = stream.read(nsource * NODE.itemsize)
        sha = hashlib.sha256(head + table)
        source_nodes = np.frombuffer(table, dtype=NODE)
        source_moving = source_nodes[source_nodes["role"] != 0]
        lookup = {int(node): i for i, node in enumerate(source_moving["id"])}
        slots = [lookup[node] for node in target["source_moving_external_ids"]]
        require(len(slots) == len(set(slots)) == 129 and np.array_equal(source_moving["role"][slots], moving["role"]),
                "Unexpected source-to-destination restriction map")
        input_type, output_type = frames(moving_source), frames(len(moving))
        emit(prefix)
        for start in range(0, records, 256):
            chunk_rows = min(256, records-start)
            data = stream.read(chunk_rows * input_type.itemsize)
            require(len(data) == chunk_rows * input_type.itemsize, "Truncated surviving R2 target")
            sha.update(data)
            take = min(chunk_rows, count+1-start)
            if take > 0:
                original = np.frombuffer(data, count=take, dtype=input_type)
                projected = np.empty(take, dtype=output_type)
                projected["clock_and_hub"] = original["clock_and_hub"]
                projected["state"] = original["state"][:, slots]
                emit(memoryview(projected).cast("B"))
        require(not stream.read(1), "Unexpected suffix after native R2 frames")
    require(stamp(source) == before and sha.hexdigest() == target["source_target"]["sha256"],
            "Surviving full R2 bytes or file identity changed")
    require(result.hexdigest() == target["sha256"] and total == target["bytes"], "Reconstructed R1 differs from native target")
    return dict(r1_sha256=result.hexdigest(), r1_bytes=total, r2_sha256=sha.hexdigest(),
                r2_file=str(source), r2_file_id=before["id"])


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("--case", required=True)
    args.add_argument("--output", type=Path, help="A vacant original R1 path or w01_target.bin under F W01/c64r1_recovery_*/; omit for SHA-only.")
    args = args.parse_args()
    catalog = read(HERE / "cleanup_inventory.json")
    row = catalog["accepted_cases"][args.case]
    folder = CANON / "cases" / args.case / "compact_r1"
    if args.output is None:
        print(recover(folder, row["speed_m_s"]))
        return
    destination = exact_local(args.output.absolute())
    original_names = {file_path(Path(r), args.case, TARGET) for r in row["legacy_roots"]}
    recovery_root = destination.relative_to(BASE).parts[0].startswith("c64r1_recovery_")
    require(destination.name == "w01_target.bin" and destination.parent.is_dir() and not destination.exists()
            and (destination in original_names or recovery_root),
            "Choose a vacant original R1 path or an existing F W01/c64r1_recovery_* directory")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".recover_r1_", suffix=".tmp", dir=destination.parent, delete=False) as output:
            temporary = Path(output.name)
            receipt = recover(folder, row["speed_m_s"], output)
            output.flush()
            os.fsync(output.fileno())
        require(digest(temporary) == receipt["r1_sha256"], "Recovered bytes failed independent file readback")
        os.link(temporary, destination)  # Atomic, cannot clobber an existing file.
        print(destination, receipt)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
