"""Stage the first speed-only W01 data campaign with fixed physical decks."""

from argparse import ArgumentParser
from pathlib import Path

import run_w01_speed_references as raw
from prepare_w01_speed_target import drive_cards


DATA = Path("F:/Coarse-to-Fine/W01-C2F/direct_intercept_speed_stage1_20261125_r01")
TRAIN = (1.85, 1.90, 1.95, 2.00, 2.05)
DEVELOPMENT = (1.925, 1.975)
TEST = (1.875, 2.025)
NEW_FINE = (1.85, 1.875, 2.025, 2.05)
LABEL_END_S = .096
NATIVE_STOP_S = LABEL_END_S + 6e-6


def case_id(speed):
    whole, fraction = f"{speed:.3f}".split(".")
    return f"speed_{whole}p{fraction.rstrip('0').ljust(2, '0')}"


def stage(root):
    if not root.is_dir() or any(root.iterdir()):
        raise ValueError(f"Expected the new, empty campaign root: {root}")
    raw.add_import_paths(raw.REPO)
    from geometry_c64r2 import g, mesh, v03, write_decks

    cases = {}
    for role, speeds in (("train", TRAIN), ("development", DEVELOPMENT), ("test", TEST)):
        for speed in speeds:
            name = case_id(speed)
            cases[name] = {"speed_m_s": speed, "role": role, "decks": {}}
            levels = {"coarse_r1": "C64R1"}
            if speed in NEW_FINE:
                levels.update(coarse_r2="C64R2", fine_f2="F2")
            for run_name, level in levels.items():
                folder = root / "cases" / name / run_name
                with raw.case_speed(speed):
                    meta = write_decks(folder, level, end=NATIVE_STOP_S, dt_cap=raw.DT)
                meta.update(score_end_s=.09, drive_speed_mps=speed,
                            prescribed_spin_rad_s=-speed/g.RADIUS, campaign_role=role)
                if level == "F2":
                    meta["comparison_node_sets"] = {"C64R2": meta["selected_nodes"]}
                raw.write_status(folder / "geometry.json", meta)
                deck = folder / "CONTACT_0000.rad"
                clock, speed_scales = drive_cards(deck)
                if abs(speed_scales[0]-speed) > 1e-13 or abs(speed_scales[1]+speed/g.RADIUS) > 1e-11:
                    raise ValueError(f"Incorrect W01 drive scales in {deck}")
                lines = deck.read_text(encoding="ascii").splitlines()
                frozen = v03.starter(mesh(level), level).splitlines()
                samples = [lines.index(f"/IMPVEL/{i}") + 3 for i in (1, 2)]
                if len(clock) < 3 or len(lines) != len(frozen) or any(
                    a != b and i not in samples for i, (a, b) in enumerate(zip(lines, frozen))
                ):
                    raise ValueError(f"Only drive scale may vary across speeds: {deck}")
                cases[name]["decks"][run_name] = {
                    "path": str(folder), "grid": level, "nodes": meta["nodes"],
                    "observer_nodes": len(meta["selected_nodes"]),
                    "sha256": {item: raw.sha256(folder / item) for item in raw.CORE},
                }

    raw.write_status(root / "manifest.json", {
        "schema": "w01-intercept-speed-stage1-v1", "phase": "decks_staged",
        "label_end_s": LABEL_END_S, "native_stop_s": NATIVE_STOP_S, "native_step_s": raw.DT,
        "score_end_s": .09, "score_obstacle_window_s": [.076, .088],
        "vary": "Prescribed driving speed and the corresponding pure rolling angular scale.",
        "training_speeds_m_s": TRAIN, "development_speeds_m_s": DEVELOPMENT, "test_speeds_m_s": TEST,
        "cases": cases,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    stage(parser.parse_args().data.resolve())


if __name__ == "__main__":
    main()
