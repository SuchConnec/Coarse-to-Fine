"""Stage a 41-speed W01 campaign from one native template per mesh."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import run_w01_speed_references as raw
from prepare_w01_speed_target import drive_cards
from stage_w01_intercept_speed import DATA as PILOT, LABEL_END_S, NATIVE_STOP_S, case_id


DATA = PILOT.with_name("direct_intercept_speed_cohort_20261125_r02")
SPEEDS = tuple(value / 1000 for value in range(1850, 2051, 5))
DEVELOPMENT = (1.925, 1.975)
TEST = (1.865, 1.875, 1.915, 1.985, 2.025, 2.035)
TRAIN = tuple(speed for speed in SPEEDS if speed not in (*DEVELOPMENT, *TEST))
PILOT_TRAIN = (1.85, 1.90, 1.95, 2.00, 2.05)
REUSED = (*PILOT_TRAIN, *DEVELOPMENT, 1.875, 2.025)
GRIDS = {"coarse_r1": "C64R1", "coarse_r2": "C64R2", "fine_f2": "F2"}


def acquisition_order():
    """Order the frozen training pool by total predicted speed-variance decrease."""
    locations = np.asarray(TRAIN)
    d = np.sqrt(3.) * abs(locations[:, None] - locations[None, :]) / .05
    posterior = (1. + d) * np.exp(-d)
    remaining = list(range(len(locations)))
    chosen = []
    for seed in PILOT_TRAIN:
        index = TRAIN.index(seed)
        posterior -= np.outer(posterior[:, index], posterior[index]) / (posterior[index, index] + 1e-10)
        remaining.remove(index)
    while remaining:
        current = posterior[np.ix_(remaining, remaining)]
        decrease = np.sum(current**2, axis=0) / (np.diag(current) + 1e-10)
        index = remaining.pop(int(np.argmax(decrease)))
        chosen.append((TRAIN[index], float(np.max(decrease))))
        posterior -= np.outer(posterior[:, index], posterior[index]) / (posterior[index, index] + 1e-10)
    return chosen


def stage(root):
    if not root.is_dir() or any(root.iterdir()):
        raise ValueError(f"Expected an empty cohort directory: {root}")
    raw.add_import_paths(raw.REPO)
    from geometry_c64r2 import g, write_decks

    selected = acquisition_order()
    queue = [speed for speed, _ in selected] + [speed for speed in TEST if speed not in REUSED]
    cases = {case_id(speed): {
        "speed_m_s": speed,
        "role": "train" if speed in TRAIN else ("test" if speed in TEST else "development"),
        "decks": {},
    } for speed in SPEEDS}
    reusable = {}
    for speed in REUSED:
        name = case_id(speed)
        reusable[name] = {
            "source": str(PILOT / "cases" / name),
            "scope": ("existing C64R1 inverse and F2" if speed in (1.90, 1.95, 2.00) else
                      "existing development validation" if speed in DEVELOPMENT else "completed pilot raw trajectories"),
        }

    with TemporaryDirectory(prefix="w01-cohort-deck-") as temporary:
        for folder_name, grid in GRIDS.items():
            template = Path(temporary) / grid
            metadata = write_decks(template, grid, end=NATIVE_STOP_S, dt_cap=raw.DT)
            if grid == "F2":
                metadata["comparison_node_sets"] = {"C64R2": metadata["selected_nodes"]}
            deck_text = (template / "CONTACT_0000.rad").read_text(encoding="ascii").splitlines()
            velocity_cards = [deck_text.index(f"/IMPVEL/{i}") + 3 for i in (1, 2)]
            static_inputs = {name: (template / name).read_bytes() for name in raw.CORE
                             if name not in ("CONTACT_0000.rad", "geometry.json")}
            for speed in queue:
                name = case_id(speed)
                info = cases[name]
                destination = root / "cases" / name / folder_name
                destination.mkdir(parents=True, exist_ok=False)
                starter = destination / "CONTACT_0000.rad"
                rows = deck_text.copy()
                for index, value in zip(velocity_cards, (speed, -speed/g.RADIUS)):
                    rows[index] = g.numbers(1., value, 0., 1.)
                starter.write_text("\n".join(rows)+"\n", encoding="ascii", newline="\n")
                _, scales = drive_cards(starter)
                if abs(scales[0]-speed) > 1e-13 or abs(scales[1]+speed/g.RADIUS) > 1e-11:
                    raise ValueError(f"The native drive cards do not match {speed:g}: {starter}")
                for key, data in static_inputs.items():
                    (destination / key).write_bytes(data)
                raw.write_status(destination / "geometry.json", metadata | {
                    "score_end_s": .09, "drive_speed_mps": speed,
                    "prescribed_spin_rad_s": -speed/g.RADIUS, "campaign_role": info["role"],
                })
                info["decks"][folder_name] = {
                    "path": destination.relative_to(root).as_posix(), "grid": grid,
                    "nodes": metadata["nodes"], "observer_nodes": len(metadata["selected_nodes"]),
                    "sha256": {item: raw.sha256(destination / item) for item in raw.CORE},
                }
    for name in reusable:
        (root / "cases" / name).mkdir(parents=True, exist_ok=True)
    raw.write_status(root / "manifest.json", {
        "schema": "w01-intercept-speed-cohort-v2", "phase": "decks_staged", "grid": "C64R1",
        "training_speeds_m_s": TRAIN, "development_speeds_m_s": DEVELOPMENT,
        "test_speeds_m_s": TEST, "speed_grid_m_s": SPEEDS, "spacing_m_s": .005,
        "label_end_s": LABEL_END_S, "native_stop_s": NATIVE_STOP_S, "native_step_s": raw.DT,
        "score_end_s": .09, "score_obstacle_window_s": [.076, .088],
        "vary": "Prescribed driving speed and its coupled rolling angular scale.",
        "raw_case_order": [case_id(speed) for speed in queue], "reused_sources": reusable,
        "training_acquisition_order": [{"case": case_id(speed), "integrated_variance_reduction": variance}
                                       for speed, variance in selected],
        "acquisition_kernel": {"speed": "Matern 3/2", "length_scale_m_s": .05, "nugget_variance": 1e-10},
        "cases": cases,
    })
    print(root / "manifest.json", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    args.data.mkdir(parents=False, exist_ok=False)
    stage(args.data.resolve())


if __name__ == "__main__":
    main()
