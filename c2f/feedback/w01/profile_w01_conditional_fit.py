"""Time the production compact GP fit and check its exports against a frozen run."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import fit_w01_grid_conditional_force_gp as gp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    prior = gp.read_json(args.frozen)
    times = defaultdict(float)
    calls = defaultdict(int)

    def timed(function):
        @wraps(function)
        def measured(*a, **kw):
            start = perf_counter()
            try:
                return function(*a, **kw)
            finally:
                times[function.__name__] += perf_counter() - start
                calls[function.__name__] += 1
        return measured

    if args.output.exists() or args.receipt.exists():
        raise FileExistsError("Select new destinations for this timing repeat")
    with ExitStack() as stack:
        phases = ("read_donor", "cached_training", "fit_phase_gp_streamed",
                  "predict_holdouts_streamed", "export_case")
        nested_export = ("export_nominal", "export_affine")
        for name in (*phases, *nested_export):
            stack.enter_context(patch.object(gp, name, timed(getattr(gp, name))))
        start = perf_counter()
        result = gp.fit(args.dataset, args.output, prior["grid"], Path("."),
                        prior["training_speeds_m_s"], prior["heldout_speeds_m_s"],
                        prior["canonical_phase_speed_m_s"], 0.09, Path(prior["gain_source"]["path"]),
                        streamed=True, cache_training_rows=True)
        outer_elapsed = perf_counter() - start
    current = gp.read_json(result)
    checks = {}
    for case, artifacts in current["cases"].items():
        original = prior["cases"][case]
        for lane, member in {"nominal_model": artifacts["nominal_model"], **artifacts["members"]}.items():
            frozen = original["nominal_model"] if lane == "nominal_model" else original["members"][lane]
            checks[f"{case}/{lane}"] = {
                "sha256": member["sha256"], "matches_frozen": member["sha256"] == frozen["sha256"]}
    receipt = dict(frozen=str(args.frozen), output=str(result),
                   donors=len(prior["training_speeds_m_s"]), queries=prior["heldout_speeds_m_s"],
                   fit_and_export_wall_s=current["fit_and_export_wall_s"],
                   call_including_teardown_wall_s=outer_elapsed,
                   stages_wall_s={k: times[k] for k in phases},
                   export_substages_wall_s={k: times[k] for k in nested_export},
                   calls=calls, cache=current["training_row_cache"], model_hashes=checks)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    gp.write_status(args.receipt, receipt)
    if not all(item["matches_frozen"] for item in checks.values()):
        raise ValueError(f"Frozen-model digest mismatch. See {args.receipt}")


if __name__ == "__main__":
    main()
