"""Offline comparison of training-speed spacing on W01's two development trajectories."""
from pathlib import Path
import json
import sys

import numpy as np

project = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(project / "w01_feedback_v01"))
import check_w01_c64r1_speed_acquisition as backtest
from fit_w01_grid_conditional_force_gp import speed_case

cohort = backtest.COHORT.parent
manifest = json.loads(backtest.COHORT.read_bytes())
backtest.PILOT = cohort  # All 33 audited training targets use the same case layout.
train = manifest["training_speeds_m_s"]
dev = manifest["development_speeds_m_s"]
designs = {
    "0.020": [s for s in train if (round(1000*s)-1850) % 20 == 0],
    "0.010": [s for s in train if (round(1000*s)-1850) % 10 == 0],
    "0.005_candidate": train,
}
assert [len(v) for v in designs.values()] == [11,21,33]
assert set(dev).isdisjoint(train) and set(manifest["test_speeds_m_s"]).isdisjoint(train)
t = np.arange(76000, 88000, 2) * 1e-6
paired = np.column_stack((t-backtest.STEP, t)).ravel()
clock = backtest.ProgressClock(*backtest.read_drive_curve(cohort / "cases/speed_1p85/coarse_r1/CONTACT_0000.rad"))
truth, rest, weights, errors = {}, {}, {}, {}
for speed in dev:
    ref, rest[speed], _ = backtest.reference(speed, development=True)
    truth[speed] = backtest.sample_positions(ref, paired)
    errors[speed] = {k: np.zeros_like(truth[speed]) for k in designs}
    weights[speed] = {k: dict(zip(speeds, backtest.speed_gp(speeds).weights(np.array([speed]))[:,0]))
                      for k, speeds in designs.items()}
for s in train:
    ref, anchor, _ = backtest.reference(s)
    for speed in dev:
        np.testing.assert_allclose(anchor,rest[speed],rtol=0,atol=1e-12)
        delta = backtest.sample_positions(ref,clock.map(paired,speed,s)) - truth[speed]
        for k in designs:
            if s in weights[speed][k]:
                errors[speed][k] += weights[speed][k][s]*delta
out = dict(scope="Reference-only GP interpolation at matched prescribed travel; native FEM and fixed PD excluded.",
           kernel="Affine mean, Matern 3/2 speed length 0.05 m/s; nugget=1e-10",
           obstacle_window_ms=[76,88], sample_step_us=2, scored_frames=len(t), velocity_difference_us=0.5,
           reference_data=str(cohort), development_data=str(backtest.DEVELOPMENT), designs=designs, scores={})
for speed in dev:
    row = {}
    for k in designs:
        row[k] = backtest.motion_metrics(errors[speed][k],t)["obstacle_76_88_ms"]
    out["scores"][str(speed)] = row
print(json.dumps(out["scores"],indent=2))
Path(__file__).with_name("result.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")

