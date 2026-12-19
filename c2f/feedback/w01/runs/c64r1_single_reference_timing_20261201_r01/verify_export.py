"""Compare a fresh explicit-only export with the archived two-branch 1.925 run."""

import hashlib
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import prepare_w01_single_reference as single
from prepare_w01_single_reference import fit, np


DATA = Path("F:/Coarse-to-Fine/W01-C2F")
ROOT = DATA / HERE.name
OLD = DATA / "c64r1_compact_training_v01/validation/initial34/models/speed_1p925/models"
NEW = ROOT / "compatibility_1p925"


def read_nominal(path):
    with path.open("rb") as stream:
        magic, total, width, bins = fit.carrier_gp.HEADER.unpack(stream.read(fit.carrier_gp.HEADER.size))
        if (magic, total, width, bins) != (fit.carrier_gp.MODEL_MAGIC, 339, 129, 45000):
            raise ValueError("Unexpected nominal layout")
        mapping = np.fromfile(stream, dtype=fit.DOF, count=width)
        interval, pieces = struct.unpack("<dq", stream.read(16))
        if interval != fit.BIN:
            raise ValueError("Unexpected nominal bin")
        force = np.empty((bins, width))
        next_row = 0
        for _ in range(pieces):
            start, stop, first, stride, n = fit.carrier_gp.SEGMENT_HEADER.unpack(stream.read(fit.carrier_gp.SEGMENT_HEADER.size))
            if start != next_row or not start < stop <= bins:
                raise ValueError("Unexpected nominal segment")
            centers = first + stride * np.arange(n)
            alpha = np.fromfile(stream, dtype="<f8", count=n*width).reshape(n, width)
            segment = fit.carrier_gp.Segment(start, stop, stride, centers, alpha)
            force[start:stop] = fit.evaluate_nominal(segment, np.arange(start, stop))
            next_row = stop
        if next_row != bins or stream.read(1):
            raise ValueError("Bad nominal extent")
    return force, mapping


def affine(folder):
    source = folder / "explicit_reference.bin"
    with source.open("rb") as f:
        header = fit.GP_HEADER.unpack(f.read(fit.GP_HEADER.size))
    if header[:4] != (b"W01GPA1\0", 339, 128, 90000):
        raise ValueError("Unexpected reference layout")
    return header, np.memmap(source, mode="r", offset=fit.GP_HEADER.size, shape=(90000, 385), dtype="<f8")


def main():
    if not NEW.exists():
        from time import perf_counter
        t = perf_counter()
        model = single.load_frozen(ROOT / "shared_explicit_gp")
        loaded = perf_counter() - t
        metrics = single.predict_explicit(model, 1.925, NEW)
        fit.write_status(NEW / "prediction_timing.json", dict(first_load_s=loaded, **metrics))
        del model
    old_receipt, new_receipt = (fit.read_json(folder / "fit_receipt.json") for folder in (OLD,NEW))
    if set(new_receipt["members"]) != {"explicit_reference"} or (NEW/"direct_intercept.bin").exists():
        raise ValueError("Unexpected second export")
    files = {}
    for name in ("w01_nominal_gp.bin", "explicit_reference.bin"):
        old_sha, new_sha = (fit.sha256(folder / name) for folder in (OLD,NEW))
        for entry, digest in ((old_receipt,old_sha),(new_receipt,new_sha)):
            member = entry["nominal_model"] if name.startswith("w01") else entry["members"]["explicit_reference"]
            if member["sha256"] != digest:
                raise ValueError(f"Frozen file digest differs: {name}")
        files[name] = dict(archived_sha256=old_sha,new_sha256=new_sha,byte_identical=old_sha==new_sha)
    previous, previous_map = read_nominal(OLD / "w01_nominal_gp.bin")
    fresh, fresh_map = read_nominal(NEW / "w01_nominal_gp.bin")
    if not np.array_equal(previous_map, fresh_map):
        raise ValueError("DOF mapping changed")
    old_header, old = affine(OLD)
    new_header, new = affine(NEW)
    if old_header != new_header:
        raise ValueError("Clock or gains changed")
    beta_q, beta_v = old_header[-2:]
    bounds = dict(nominal_bin_n=1e-7, coordinate_m=5e-15, velocity_m_s=5e-9, same_state_force_upper_bound_n=1e-5)
    peaks = dict(nominal_bin_n=float(np.max(np.abs(fresh-previous))), coordinate_m=0., velocity_m_s=0.,
                 held_force_difference_n=0.)
    mass = previous_map["mass"][previous_map["role"] == 1]
    for begin in range(0,len(new),2048):
        delta = new[begin:begin+2048]-old[begin:begin+2048]
        if np.any(delta[:,0] != 0):
            raise ValueError("Model row clock changed")
        q,v,a = np.split(delta[:,1:],3,axis=1)
        for field, value in (("coordinate_m",q),("velocity_m_s",v),("held_force_difference_n",mass*(a-beta_q*q-beta_v*v))):
            peaks[field] = max(peaks[field],float(np.max(np.abs(value))))
    peaks["same_state_force_upper_bound_n"] = peaks["nominal_bin_n"] + peaks["held_force_difference_n"]
    passed = all(np.isfinite(peaks[key]) and peaks[key] <= limit for key,limit in bounds.items())
    report = dict(speed_m_s=1.925, archive=str(OLD), new_export=str(NEW), nominal_bins=45000,
                  explicit_rows=90000, separate_direct_intercept_written=False, files=files,
                  peak_differences=peaks, limits=bounds, passed=passed)
    for folder in (ROOT, HERE):
        fit.write_status(folder/"compatibility.json", report)
    print(json.dumps(report,indent=2),flush=True)
    if not passed:
        raise ValueError("Explicit-only branch differs from archived model")


if __name__ == "__main__":
    main()
