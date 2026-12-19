"""Render four separate, synchronized W01 GIFs from accepted observer records."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from PIL import Image

from plot_w01_showcase_snapshot import contact_model, read_json


ROUTES = {
    "uncorrected_c64r1": "raw",
    "nominal_exact": "gp",
    "explicit_reference": "gp_pd",
    "fine_f2": "f2",
}
FRAME_US = 200
FRAME_MS = 40


def sample_wheel(folder, metadata, speed, indices, observer_step_s):
    geometry = read_json(folder / "geometry.json")
    if geometry["level"] != metadata["level"] or geometry["drive_speed_mps"] != speed:
        raise ValueError(f"Observer geometry does not match the score receipt at {folder}")
    exit_code = int((folder / "exit_code.txt").read_text(encoding="ascii"))
    if exit_code != metadata["returncode"]:
        raise ValueError(f"Observer exit differs from the accepted score at {folder}")
    slots = {node: index for index, node in enumerate(geometry["selected_nodes"])}
    tread = list(dict.fromkeys(node for node in geometry["slave_nodes"] if node in slots))
    inner = [node for node in geometry["hub_secondary_nodes"] if node in slots]
    hub = geometry["hub_id"]
    if len(tread) != 64 or len(inner) != 64 or hub not in slots:
        raise ValueError(f"Missing shared wheel outline nodes or hub at {folder}")
    observed = [hub, *tread, *inner]
    columns = 1 + 4 * np.array([slots[node] for node in observed])[:, None] + np.arange(2)
    binary = folder / "selected_states.bin"
    width = 1 + 4 * len(geometry["selected_nodes"])
    rows, remainder = divmod(binary.stat().st_size, 8 * width)
    if remainder or indices[0] < 0 or indices[-1] >= rows or rows != metadata["observer_rows"]:
        raise ValueError(f"Observer record cannot cover all requested frames at {binary}")
    states = np.memmap(binary, mode="r", dtype="<f8", shape=(rows, width))
    deviation = np.max(np.abs(states[indices, 0] - indices * observer_step_s))
    positions = states[indices[:, None, None], columns[None, :, :]] * 1000
    if deviation > 1e-10 or not np.isfinite(positions).all():
        raise ValueError(f"Invalid source time or position at {binary}")
    return positions, contact_model(folder / "otto_gpts.dat").spline, float(deviation)


def draw_wheel(path, times_us, points, road, xlim, ylim):
    fig, axis = plt.subplots(figsize=(10, 8), dpi=100)
    fig.subplots_adjust(left=.103, right=.968, top=.921, bottom=.092)
    axis.fill_between(road[:, 0], ylim[0], road[:, 1], color="#e4e9ed")
    axis.plot(*road.T, color="#55616c", lw=1.45)
    axis.set(xlim=xlim, ylim=ylim, aspect="equal", xlabel="x (mm)", ylabel="y (mm)")
    axis.set_xticks(np.arange(20 * np.ceil(xlim[0] / 20), xlim[1] + 1, 20))
    axis.set_yticks(np.arange(20 * np.ceil(ylim[0] / 20), ylim[1] + 1, 20))
    axis.tick_params(labelsize=12, colors="#454e58", length=4)
    axis.xaxis.label.set(color="#454e58", size=13)
    axis.yaxis.label.set(color="#454e58", size=13)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#c8d1d9")
    blue = "#1f6585"
    outer = Polygon(points[0, 1:65], closed=True, facecolor="#bddde9", edgecolor=blue, linewidth=1.8)
    inner = Polygon(points[0, 65:], closed=True, facecolor="white", edgecolor=blue, linewidth=1.6)
    axis.add_patch(outer)
    axis.add_patch(inner)
    spoke, = axis.plot([], [], color=blue, lw=1.35)
    center, = axis.plot([], [], marker="o", color=blue, markersize=4)
    clock = axis.text(1, 1.028, "", transform=axis.transAxes, ha="right", va="bottom", color="#243340", fontsize=15)
    frames = []
    for time_us, position in zip(times_us, points, strict=True):
        hub, tread, rim = position[0], position[1:65], position[65:]
        outer.set_xy(tread)
        inner.set_xy(rim)
        spoke.set_data([hub[0], rim[0, 0]], [hub[1], rim[0, 1]])
        center.set_data([hub[0]], [hub[1]])
        clock.set_text(f"t = {time_us / 1000:.1f} ms")
        fig.canvas.draw()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        palette = frames[0] if frames else None
        frames.append(image.quantize(colors=128, palette=palette, dither=Image.Dither.NONE))
    plt.close(fig)
    with path.open("xb") as handle:
        frames[0].save(handle, format="GIF", save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0)
    with Image.open(path) as gif:
        if gif.n_frames != len(times_us):
            raise ValueError(f"Unexpected encoded GIF frame count at {path}")
        for index in range(gif.n_frames):
            gif.seek(index)
            if gif.info["duration"] != FRAME_MS:
                raise ValueError(f"Unexpected GIF delay at {path}, frame {index}")
        return list(gif.size)


def render(score_path, output, start_us, end_us):
    case = read_json(score_path)
    score = case["score"]
    speed = score["speed_m_s"]
    observer_step_s = score["observer_step_s"]
    if observer_step_s != 1e-6 or end_us <= start_us or (end_us - start_us) % FRAME_US:
        raise ValueError("Expected a nonempty inclusive 200 us frame grid on the 1 us native observer clock")
    times = np.arange(start_us, end_us + 1, FRAME_US)
    samples = {}
    for lane, suffix in ROUTES.items():
        metadata = score["lanes"][lane]["native"]
        folder = Path(metadata["path"])
        samples[suffix] = (folder, *sample_wheel(folder, metadata, speed, times, observer_step_s))
    spline = samples["raw"][2]
    for _, _, other, _ in samples.values():
        np.testing.assert_array_equal(other.t, spline.t)
        np.testing.assert_array_equal(other.c, spline.c)
    road = spline(np.linspace(spline.t[spline.k], spline.t[-1 - spline.k], 2601)) * 1000
    road = road[np.argsort(road[:, 0])]
    all_positions = np.concatenate([item[1].reshape(-1, 2) for item in samples.values()])
    lower = 5 * np.floor((all_positions.min(axis=0) - 6) / 5)
    upper = 5 * np.ceil((all_positions.max(axis=0) + 6) / 5)
    xlim, ylim = list(zip(lower.tolist(), upper.tolist()))
    output.mkdir(parents=True, exist_ok=True)
    prefix = "w01_" + score["case"].removeprefix("speed_")
    artifacts = {}
    for suffix, (folder, positions, _, clock_delta) in samples.items():
        path = output / f"{prefix}_{suffix}.gif"
        dimensions = draw_wheel(path, times, positions, road, xlim, ylim)
        artifacts[path.name] = dict(observer=str(folder / "selected_states.bin"), dimensions_px=dimensions,
                                    max_native_clock_delta_s=clock_delta,
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(path, flush=True)
    receipt = dict(score=str(score_path), speed_m_s=speed, first_us=int(times[0]), last_us=int(times[-1]),
                   frames=len(times), physical_frame_interval_us=FRAME_US, gif_frame_delay_ms=FRAME_MS,
                   xlim_mm=xlim, ylim_mm=ylim, displacement_scale=1.0, equal_axis_scale=True,
                   tread_points=64, inner_points=64, road_control_points_identical=True, artifacts=artifacts)
    (output / "gif_verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--score", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start-us", required=True, type=int)
    parser.add_argument("--end-us", required=True, type=int)
    args = parser.parse_args()
    render(args.score, args.output, args.start_us, args.end_us)
