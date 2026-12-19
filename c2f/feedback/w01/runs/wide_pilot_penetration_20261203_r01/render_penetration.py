"""Render the rejected W01 target trajectories at their most penetrating Q8 points."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
WHEEL = WORK.parent / "FEM/v016_learning/wheel_obstacle_w01/reference_v03"
sys.path[:0] = [str(WORK), str(WHEEL)]
from run_gp_feedback_pilot import reference_file
from audit_projected_contact import contact_model, fixed_road, ordered_tread_slots


CAMPAIGN = Path("F:/Coarse-to-Fine/W01-C2F/c64r1_wide_speed_20261202_r01/cases")
STEP = 2.5e-7
OUT = HERE / "W01_penetration_0p50_1p00.gif"
FONT = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
INK = "#183043"
BLUE = "#08798d"
ROAD = "#5d6574"
RED = "#d93545"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def chord_q8(tread, weights, graph):
    w = weights[None, None, :, None]
    q = (1 - w) * tread[:, :, None, :] + w * np.roll(tread, -1, axis=1)[:, :, None, :]
    y_road = np.interp(q[..., 0], graph[:, 0], graph[:, 1])
    return q, y_road - q[..., 1]


def locate_peak(frames, tread, fine, coarse, cp, graph, w):
    # Find short candidate windows from independent archived F2 observations,
    # then select the peak on the original native-step projected target.
    _, selected, nested, _ = ordered_tread_slots(fine, coarse, contact_model(fine / "otto_gpts.dat"), cp)
    observed = np.memmap(fine / "selected_states.bin", mode="r", dtype="<f8")
    observed = observed.reshape(-1, 1 + 4 * len(selected))
    columns = 1 + 4 * nested[:, None] + np.arange(2)
    stride = 12
    clock = np.arange(0, min(len(observed), (len(frames) + 3) // 4), stride)
    maximum = np.empty(len(clock))
    for begin in range(0, len(clock), 1024):
        limit = slice(begin, begin + 1024)
        _, gap = chord_q8(observed[clock[limit, None, None], columns], w, graph)
        maximum[limit] = gap.max(axis=(1, 2))
    strongest = clock[maximum >= maximum.max() - 0.6e-6]
    centers = 4 * strongest
    indices = np.unique(np.clip(centers[:, None] + np.arange(-4 * stride, 4 * stride + 1),
                                0, len(frames) - 1))
    winner, depth = 0, -np.inf
    for begin in range(0, len(indices), 1024):
        idx = indices[begin:begin + 1024]
        section = frames[idx]["state"][:, tread, :2]
        _, gap = chord_q8(section, w, graph)
        row = np.unravel_index(np.argmax(gap), gap.shape)[0]
        if gap[row].max() > depth:
            winner, depth = int(idx[row]), float(gap[row].max())
    return winner, depth


def open_case(name):
    folder = CAMPAIGN / name
    receipt = read(folder / "projection_skip.json")
    evidence = receipt["evidence"]
    coarse = folder / "coarse_r2"
    fine = Path(receipt["fine_source"])
    path = folder / "target_projected_025/w01_target.bin.part"
    if path.stat().st_size != evidence["projected_bytes"]:
        raise ValueError(f"Invalid projected extent: {path}")
    nodes, frames = reference_file(path)
    cp = contact_model(coarse / "otto_gpts.dat")
    meta = read(coarse / "geometry.json")
    graph, _, _, _, _ = fixed_road(cp.spline)
    slots = {int(n): i for i, n in enumerate(nodes["id"])}
    tread = [slots[int(n)] for n in cp.slave_ids[:-1]]
    inner = [slots[n] for n in meta["wheel_nodes"][:meta["angular_elements"]]]
    np.testing.assert_array_equal(meta["slave_nodes"], cp.slave_ids)
    w = (1 + cp.gauss) / 2
    index, depth = locate_peak(frames, tread, fine, coarse, cp, graph, w)
    difference = evidence["bound_m"] - depth
    if not -1e-11 <= difference <= 0.1e-6:
        raise ValueError(f"Peak scan does not agree with projection bounds: {name}, margin {difference} m")
    print(f"{name}: t={frames[index]['tt']*1e3:.5f} ms, sampled depth={depth*1e6:.6f} um", flush=True)
    return dict(speed=receipt["speed_m_s"], bound=evidence["bound_m"], guard=evidence["limit_m"],
                frames=frames, tread=tread, inner=inner, graph=graph, w=w, peak=index, depth=depth, path=path)


def close_ring(p):
    return np.vstack((p, p[0]))


def init_panel(overview, closeup, case):
    road = 1e3 * case["graph"]
    overview.fill_between(road[:, 0], -8, road[:, 1], color="#e2e7ee", zorder=0)
    overview.plot(*road.T, color=ROAD, lw=1.15)
    outer, = overview.plot([], [], color=BLUE, lw=1.55)
    inner, = overview.plot([], [], color=BLUE, lw=0.8, alpha=0.62)
    spot, = overview.plot([], [], "o", color=RED, ms=5, zorder=6)
    box = Rectangle((0, 0), 9, 9, color=RED, alpha=0.70, fill=False, lw=0.9, zorder=5)
    overview.add_patch(box)
    overview.set_xlim(-100, 94)
    overview.set_ylim(-8, 105)
    overview.set_title(f"{case['speed']:.2f} m/s · 审计上界 {case['bound'] * 1e6:.3f} μm",
                       loc="left", fontproperties=FONT, fontsize=15, weight="bold", color=INK, pad=9)

    road_edge, = closeup.plot([], [], color=ROAD, lw=1.55, label="路面样条")
    tire_edge, = closeup.plot([], [], color=BLUE, lw=1.85, label="投影轮缘")
    arrow, = closeup.plot([], [], color=RED, lw=2.25, zorder=6)
    marker, = closeup.plot([], [], "o", color=RED, ms=5, zorder=7)
    number = closeup.text(.97, .91, "", transform=closeup.transAxes, va="top", ha="right",
                          color=RED, fontproperties=FONT, fontsize=11, weight="bold",
                          bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=8)
    closeup.set_xlim(-1.65, 1.65)
    closeup.set_ylim(-.55, .68)
    closeup.set_xlabel("相对积分点横坐标（mm）", fontproperties=FONT, labelpad=4)
    closeup.set_ylabel("相对路面高度（mm）", fontproperties=FONT, labelpad=5)
    legend_font = FONT.copy()
    legend_font.set_size(8)
    closeup.legend(loc="upper left", frameon=False, prop=legend_font)
    for axis in (overview, closeup):
        axis.set_aspect("equal", adjustable="box")
        axis.tick_params(colors=ROAD, labelsize=8, length=3)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#aab6c3")
    return dict(overview=overview, closeup=closeup, outer=outer, inner=inner, spot=spot, box=box,
                road=road_edge, tire=tire_edge, arrow=arrow, marker=marker, number=number, fill=None)


def update(panel, case, delta):
    idx = int(np.clip(case["peak"] + round(delta / STEP), 0, len(case["frames"]) - 2))
    row = case["frames"][idx]
    tread = row["state"][case["tread"], :2]
    sample, gap = chord_q8(tread[None], case["w"], case["graph"])
    _, edge, q8 = np.unravel_index(np.argmax(gap), gap.shape)
    x, y = sample[0, edge, q8]
    depth = max(0., float(gap[0, edge, q8]))
    gx, gy = case["graph"].T
    road_y = np.interp(x, gx, gy)
    origin = np.array((x, road_y))
    relative = 1e3 * (close_ring(tread) - origin)
    x_zoom = x + np.linspace(-1.65e-3, 1.65e-3, 320)
    panel["outer"].set_data(*(1e3 * close_ring(tread)).T)
    panel["inner"].set_data(*(1e3 * close_ring(row["state"][case["inner"], :2])).T)
    panel["spot"].set_data([1e3*x], [1e3*y])
    panel["box"].set_xy((1e3*x - 4.5, 1e3*y - 4.5))
    panel["tire"].set_data(*relative.T)
    panel["road"].set_data((x_zoom-x)*1e3, (np.interp(x_zoom, gx, gy)-road_y)*1e3)
    panel["arrow"].set_data([0, 0], [-depth*1e3, 0])
    panel["marker"].set_data([0], [(y-road_y)*1e3])
    panel["number"].set_text(f"竖向穿入 {depth*1e6:.1f} μm\n物理时刻 {float(row['tt'])*1e3:.2f} ms")
    if panel["fill"] is not None:
        panel["fill"].remove()
    segment = tread[[edge, (edge + 1) % len(tread)]]
    line = segment[0] + np.linspace(0, 1, 150)[:, None] * (segment[1] - segment[0])
    y_surface = np.interp(line[:, 0], gx, gy)
    panel["fill"] = panel["closeup"].fill_between(
        (line[:, 0]-x)*1e3, (line[:, 1]-road_y)*1e3, (y_surface-road_y)*1e3,
        where=y_surface > line[:, 1], color=RED, alpha=.27, interpolate=True, zorder=3)


def main():
    cases = [open_case(name) for name in ("speed_0p50", "speed_1p00")]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.6), dpi=112,
                             gridspec_kw={"height_ratios": (1.25, .9)})
    fig.subplots_adjust(left=.075, right=.965, bottom=.13, top=.80, wspace=.29, hspace=.41)
    fig.patch.set_facecolor("#fcfdff")
    fig.text(.060, .956, "W01  低速工况的投影穿入", fontproperties=FONT, fontsize=21,
             color=INK, weight="bold", va="top")
    fig.text(.061, .889, "红色标记为轮缘积分点向路面的竖向重叠  ·  下图按相同的 1∶1 坐标比例放大",
             fontproperties=FONT, fontsize=10, color=ROAD, va="top")
    time_label = fig.text(.061, .036, "", fontproperties=FONT, fontsize=10, color=INK, va="bottom")
    panels = [init_panel(axes[0, i], axes[1, i], case) for i, case in enumerate(cases)]
    images, durations = [], []
    for step in np.arange(-36, 37):
        delta = step * .0003
        for panel, case in zip(panels, cases):
            update(panel, case, delta)
        time_label.set_text(f"相对各自峰值  {delta*1e3:+.1f} ms    |    投影审计门槛  160.000 μm")
        fig.canvas.draw()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        if not step:
            image.save(OUT.with_suffix(".png"))
        images.append(image.quantize(colors=160))
        durations.append(1150 if not step else 70)
    images[0].save(OUT, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)
    result = [dict(speed_m_s=case["speed"], file=str(case["path"]), sampled_q8_depth_um=case["depth"]*1e6,
                   bound_um=case["bound"]*1e6, guard_um=case["guard"]*1e6,
                   peak_time_ms=float(case["frames"][case["peak"]]["tt"])*1e3) for case in cases]
    OUT.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
