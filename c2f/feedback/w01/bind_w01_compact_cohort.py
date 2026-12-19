"""Attach the verified compact packages to the training speeds of a legacy W01 cohort."""

from argparse import ArgumentParser
from pathlib import Path

from compact_w01_donor import compact_case_dir
from fit_w01_grid_conditional_force_gp import read_json, sha256, speed_case, write_status
from stage_w01_extended_speed import attach_compact, refresh_compact_catalog, register_compact_split


def bind(dataset, compact):
    dataset, compact = dataset.resolve(), compact.resolve()
    source_manifest = dataset / "manifest.json"
    cohort = read_json(source_manifest)
    training = cohort["training_speeds_m_s"]
    heldout = set(cohort["development_speeds_m_s"]) | set(cohort["test_speeds_m_s"])
    if (not training or heldout.intersection(training) or dataset == compact
            or dataset.parent != compact.parent or len(set(training)) != len(training)):
        raise ValueError("Expected a separate sibling W01 cohort with disjoint training and holdout speeds")
    bound = {}
    for speed in training:
        name = speed_case(speed)
        case = dataset / "cases" / name
        bins = read_json(case / "force_bins_r1/labels.json")["avg2us"]
        inverse = read_json(case / "labels_r1/independent_audit.json")
        target = read_json(case / "target_r1_025/target_audit.json")
        if (not inverse["passed"] or not target["passed"] or target["speed_m_s"] != speed
                or inverse["speed_m_s"] != speed or bins["target_sha256"] != target["sha256"]
                or bins["source_sha256"] != inverse["labels"]["sha256"]):
            raise ValueError(f"Inconsistent source training receipts at {case}")
        expected = dict(target_sha256=target["sha256"], labels_sha256=bins["source_sha256"],
                        bins_sha256=bins["interval_table"]["sha256"],
                        geometry_sha256=sha256(case / "coarse_r1/geometry.json"),
                        deck_sha256=sha256(case / "coarse_r1/CONTACT_0000.rad"))
        path = attach_compact(case, compact, speed, expected=expected)
        bound[name] = dict(alias=str(path), canonical=str(compact_case_dir(compact, speed) / "manifest.json"),
                           manifest_sha256=sha256(path))
    refresh_compact_catalog(compact)
    register_compact_split(compact, dataset)
    return dict(dataset=str(dataset), cohort_manifest_sha256=sha256(source_manifest), training=bound)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--compact-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    receipts = [bind(root, args.compact_root) for root in args.dataset]
    write_status(args.receipt, dict(datasets=receipts))
    print(args.receipt, flush=True)
