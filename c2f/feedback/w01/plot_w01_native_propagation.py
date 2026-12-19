"""Plot time-resolved W01 tracking and signed disturbance response."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from score_w01_intercept_stage1 import reference
from score_w01_radial_grid import BLOCK, CORRECTED_STEP_S, OBSERVER_S, compare_samples, read_observer
from w01_native_propagation_score import (
    ALPHA1, F2, NO_PD, NO_PD_EIGHTH, ORACLE, ORIGINAL, PD_EIGHTH,
    _central_response, _energy, _linear_combination,
)


def response_rms(source):
    count, read = source
    rms = np.empty((count, 2))
    for start in range(0, count, BLOCK):
        stop = min(start + BLOCK, count)
        rms[start:stop] = np.sqrt(_energy(read(start, stop)))
    return rms


def plot(output):
    folders = {ORIGINAL: ALPHA1, **{
        lane: output / "rollouts" / lane / "explicit_reference"
        for lane in (ORACLE, NO_PD, *PD_EIGHTH, *NO_PD_EIGHTH)
    }}
    observers = {lane: read_observer(path, "C64R1", CORRECTED_STEP_S) for lane, path in folders.items()}
    frames, read_f2 = reference(F2, F2.parent.with_name("coarse_r2"), CORRECTED_STEP_S)
    tracking = {lane: np.sqrt(compare_samples(observers[lane], frames, read_f2)[0])
                for lane in (NO_PD, ORIGINAL, ORACLE)}
    with_pd = response_rms(_central_response(observers, PD_EIGHTH, 0.125))
    without_pd = response_rms(_central_response(observers, NO_PD_EIGHTH, 0.125))
    measured = response_rms(_linear_combination(observers, {ORIGINAL: 1., ORACLE: -1.}))

    fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True, constrained_layout=True)
    fig.suptitle("W01 C64R1 at 1.865 m/s", fontsize=16)
    panels = (
        ("Tracking error against F2", [("GP force only", tracking[NO_PD], "#ae4c31", "-"),
                                       ("GP + PD, predicted reference", tracking[ORIGINAL], "#236496", "-"),
                                       ("GP + PD, F2 reference", tracking[ORACLE], "#19806b", "-")]),
        ("Response per unit of the same disturbance", [("Without PD", without_pd, "#ae4c31", "-"),
                                                        ("With PD", with_pd, "#236496", "-")]),
        ("Full reference error: local prediction vs measured response", [
            ("Measured", measured, "#222222", "-"), ("Predicted from ±12.5%", with_pd, "#308dbb", "--")]),
    )
    domains = ((1e6, 1e-3, "Position RMS (µm)"), (1e3, 1e-2, "Velocity RMS (mm/s)"))
    for row, (title, series) in enumerate(panels):
        for col, (factor, minimum, unit) in enumerate(domains):
            panel = axes[row, col]
            panel.axvspan(76., 88., color="#d6dbe0", alpha=.55, zorder=0)
            panel.set_title(title, fontsize=11, loc="left")
            panel.set_ylabel(unit)
            for label, values, color, style in series:
                time = 1e3 * OBSERVER_S * np.arange(len(values))
                actual = factor * values[:, col]
                panel.plot(time, np.ma.masked_less_equal(actual, 0.), color=color,
                           linestyle=style, linewidth=1.1, label=label)
            panel.set(yscale="log", xlim=(0., 90.))
            panel.set_ylim(bottom=minimum)
            panel.grid(axis="y", alpha=.18)
            if row == 0 or col == 0:
                panel.legend(loc="upper left", frameon=False, fontsize=8)
            if row == 2:
                panel.set_xlabel("Time (ms)")
    destination = output / "propagation.png"
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    return destination


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(plot(parser.parse_args().output))


if __name__ == "__main__":
    main()
