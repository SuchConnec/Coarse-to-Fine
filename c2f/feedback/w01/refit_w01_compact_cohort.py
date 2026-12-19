"""Rebuild both frozen W01 branches using only the compact training cases on F."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

# Reproduce the standalone production fit's single-thread BLAS before importing NumPy.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
from fit_w01_grid_conditional_force_gp import fit, read_json, sha256, write_status
from compact_w01_donor import compact_case_dir
from threadpoolctl import threadpool_info


def refit(frozen_path, compact, output, *, cache_training_rows=False):
    frozen = read_json(frozen_path)
    speeds = frozen["training_speeds_m_s"]
    queries = frozen["heldout_speeds_m_s"]
    if frozen["grid"] != "C64R1" or frozen["heldout_data_opened"] is not False or set(speeds) & set(queries):
        raise ValueError("Expected a frozen C64R1 whole-speed holdout cohort")
    compact, output = compact.resolve(), output.resolve()
    if not output.is_relative_to(compact / "validation"):
        raise ValueError("Put validation and working files inside the compact archive's validation directory")
    packages = [compact_case_dir(compact, speed) for speed in speeds]
    for package in packages:
        if not (package / "manifest.json").is_file():
            raise FileNotFoundError(package / "manifest.json")
    gains = Path(frozen["gain_source"]["path"])
    if sha256(gains) != frozen["gain_source"]["sha256"]:
        raise ValueError("Frozen feedback gains have changed")
    case_receipt = Path(next(iter(frozen["cases"].values()))["nominal_model"]["path"]).with_name("fit_receipt.json")
    horizon = read_json(case_receipt)["end_s"]
    permitted = [*packages, output]

    def restrict_archive_opens(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0]))
        if path.drive.casefold() != compact.drive.casefold():
            return
        path = path.resolve()
        if not any(path.is_relative_to(base) for base in permitted):
            raise PermissionError(f"Unexpected archive file opened during compact refit: {path}")

    sys.addaudithook(restrict_archive_opens)
    threads = [{"library": lib["prefix"], "threads": lib["num_threads"]} for lib in threadpool_info()
               if lib["user_api"] == "blas"]
    if not threads or any(lib["threads"] != 1 for lib in threads):
        raise RuntimeError(f"Frozen W01 fitting requires single-thread BLAS: {threads}")
    receipt = fit(compact, output, "C64R1", Path("."), speeds, queries,
                  frozen["canonical_phase_speed_m_s"], horizon, gains, streamed=len(speeds) > 8,
                  cache_training_rows=cache_training_rows)
    write_status(output / "compact_fit_isolation.json", dict(
        shared_fit=str(receipt), sha256=sha256(receipt), frozen_inputs=str(frozen_path),
        training_speeds_m_s=speeds, query_speeds_m_s=queries, physical_horizon_s=horizon,
        permitted_archive_directories=[str(path) for path in permitted],
        archive_python_file_open_guard=True, blas=threads))
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--compact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-training-rows", action="store_true")
    args = parser.parse_args()
    refit(args.frozen, args.compact_root, args.output, cache_training_rows=args.cache_training_rows)
