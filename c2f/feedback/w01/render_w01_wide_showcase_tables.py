"""Render the W01 27-speed validation tables and matching GIF captions."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle


RAW = "uncorrected_c64r1"
GP = "nominal_exact"
PD = "explicit_reference"
FINE = "fine_f2"
LANES = (RAW, GP, PD, FINE)
LABELS = ("原粗 C64R1", "仅 GP 名义力", "GP＋PD", "细参考 F2")
INK = "#172d3b"
MUTED = "#475e6c"
ACCENT = "#08675e"
FONT_ROOT = Path("C:/Windows/Fonts")


def font(size, bold=False):
    return font_manager.FontProperties(fname=FONT_ROOT / ("msyhbd.ttc" if bold else "msyh.ttc"), size=size)


def value(number):
    return f"{number:,.1f}"


def measured(number, factor=1):
    return "—" if number is None else value(number * factor)


def change(number):
    return "—" if number is None else f"{'↓' if number >= 0 else '↑'}{value(abs(number))}%"


def table(path, title, context, headers, rows, widths, notes, accent_columns=()):
    figure = plt.figure(figsize=(12.8, 7.2), dpi=150, facecolor="white")
    axis = figure.add_axes((0, 0, 1, 1))
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_axis_off()
    axis.text(.048, .907, title, fontproperties=font(36, True), color=INK, va="center")
    axis.text(.05, .817, context, fontproperties=font(19), color=MUTED, va="center")
    left, width, top = .045, .91, .745
    header_height, row_height = .10, .111
    axis.add_patch(Rectangle((left, top - header_height), width, header_height, facecolor=INK, lw=0))
    positions = [left + width * (sum(widths[:i]) + share / 2) for i, share in enumerate(widths)]
    for column, heading in enumerate(headers):
        axis.text(positions[column], top - header_height / 2, heading, color="white",
                  ha="center", va="center", fontproperties=font(18, True), linespacing=1.1)
    for index, row in enumerate(rows):
        edge = top - header_height - index * row_height
        bg = "#edf4f6" if index % 2 == 0 else "#f8faf9"
        axis.add_patch(Rectangle((left, edge - row_height), width, row_height, facecolor=bg, lw=0))
        for column, content in enumerate(row):
            color = ACCENT if column in accent_columns else INK
            axis.text(positions[column], edge - row_height / 2, content, color=color, ha="center", va="center",
                      fontproperties=font(18, column == 0 or column in accent_columns), linespacing=1.04)
    for index, line in enumerate(notes):
        axis.text(.049, .143 - index * .045, line, fontproperties=font(15), color=MUTED, va="center")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def error_table(output, case, title, filename, metrics):
    data = case["score"]
    rows = []
    for window, window_label in (("full", "全程"), ("obstacle", "越障")):
        for key, metric, factor in metrics:
            row = [f"{window_label} · {metric}"]
            for lane in LANES[:-1]:
                estimate = data["lanes"][lane]["windows"][window]
                cell = measured(estimate[key], factor)
                if lane != RAW:
                    star = "*" if not estimate["covers_requested_window"] else ""
                    cell += f"{star}\n{change(data['reductions_vs_uncorrected'][lane][window][key])}"
                row.append(cell)
            rows.append([*row, "0.0"])
    table(output / filename, title, "1.35 m/s 独立留出　　全程 0.0–137.8 ms　　越障 83.1–100.4 ms",
          ("评分时窗与指标", *LABELS), rows, (.28, .16, .19, .19, .18),
          ("↓／↑ 表示相对原粗误差下降／上升。F2 为评分基准。",
           "* 仅 GP 在 107.1 ms 退出，全程栏的指标和降幅取共同前缀。"), (3,))


def timing_table(output, case):
    timing = case["timing"]
    rows = []
    for lane, label in zip(LANES, LABELS):
        current = timing[lane]
        row = (label, measured(current.get("prediction_wall_s", 0)),
               measured(current["pure_native_wall_s"]), measured(current.get("pure_total_s")))
        if lane == GP:
            extra = measured(current["process_wall_s"]) + "（至退出）"
        elif lane == FINE:
            row = (*row[:2], "待测", "待测")
            extra = measured(current["engine_process_wall_s"]) + "（F 盘）"
        else:
            extra = "—"
        rows.append([*row, extra])
    overhead = (timing[PD]["pure_total_s"] / timing[RAW]["pure_total_s"] - 1) * 100
    table(output / "w01_1p35_time.png", "推理与原生积分耗时",
          f"1.35 m/s 独立留出　　耗时单位为秒　　GP＋PD 纯计算较原粗增加 {value(overhead)}%",
          ("方法", "常驻预测", "纯积分", "纯计算合计", "Engine 归档墙钟"), rows, (.19, .17, .18, .20, .26),
          ("三条粗路线在 WSL ext4 单线程绑核，各测一次，步长 0.5 μs。",
           "仅 GP 在 107.1 ms 退出。F2 归档含密集观测，步长 250.0 ns。"), (3,))


def all_speeds_table(output, cases):
    rows = []
    for case in cases.values():
        score = case["score"]
        pd = score["lanes"][PD]["windows"]
        reductions = score["reductions_vs_uncorrected"][PD]
        end = score["lanes"][GP]["native"]["actual_end_s"]
        cells = [f"{case['speed_m_s']:.2f}", f"{value(1e3 * score['windows_s']['full'][1])}", value(1e3 * end)]
        for time in ("full", "obstacle"):
            for key, factor in (("position_rms_um", 1), ("velocity_rms_m_s", 1e3)):
                cells.append(f"{measured(pd[time][key], factor)}\n{change(reductions[time][key])}")
        rows.append(cells)
    table(output / "w01_holdouts.png", "四个留出速度的回放与误差",
          "27 档训练　　原粗、GP＋PD 和 F2 均跑满　　仅 GP 名义力四档均退出",
          ("速度\n(m/s)", "全程\n(ms)", "仅 GP 退出\n(ms)", "全程位移\n(μm)",
           "全程速度\n(mm/s)", "越障位移\n(μm)", "越障速度\n(mm/s)"), rows,
          (.12, .12, .16, .15, .15, .15, .15),
          ("误差列为 GP＋PD 相对同工况 F2 的 RMS，箭头为相对原粗降幅。",), (3, 4, 5, 6))


def captions(output):
    content = """# W01 弹性轮越障汇报素材

四个 GIF 来自同一 1.35 m/s 独立留出工况。播放片段为 77.0–103.0 ms，每 0.2 ms 取一帧，以 25 帧/秒匀速播放。四路共用固定视窗和 1× 位移倍率。正式越障评分窗为 83.1–100.4 ms。原粗及 F2 的积分步长为 250.0 ns，两条 GP 路线为 0.5 μs，PD 每 1.0 μs 更新。评分按 64 个共有材料点每 1.0 μs 对齐计算。

| 文件名 | 图题 | 可复制说明 |
|---|---|---|
| `w01_1p35_raw.gif` | 弹性轮越障 · 原粗 C64R1 | 原粗有限元覆盖 137.8 ms 全程。越障位移 RMS 为 305.9 μm，速度 RMS 为 130.6 mm/s。 |
| `w01_1p35_gp.gif` | 弹性轮越障 · 仅 GP 名义力 | 仅施加冻结 GP 的名义修正力。整段越障窗的位移 RMS 为 4,091.1 μm，速度 RMS 为 2,645.8 mm/s。回放在 107.1 ms 触发施力时钟检查并退出。 |
| `w01_1p35_gp_pd.gif` | 弹性轮越障 · GP 名义力＋PD | 沿用同一名义修正力，以预测参考和粗网格的当前状态计算 PD 反馈。回放覆盖 137.8 ms。越障位移、速度 RMS 为 65.3 μm、70.4 mm/s，较原粗下降 78.6%、46.1%。 |
| `w01_1p35_f2.gif` | 弹性轮越障 · 细网格 F2 | 同工况细网格求解覆盖 137.8 ms，作为离线运动评分基准。展示轮廓取自共有内外圈材料点。 |
| `w01_1p35_rms.png` | 弹性轮越障 · 位移与速度 RMS | 对照 1.35 m/s 工况的全程和越障窗 RMS。所有完整曲线在各自统一窗内和 F2 比较。仅 GP 的全程误差按共同前缀列示。 |
| `w01_1p35_peaks.png` | 弹性轮越障 · 位移与速度峰值 | 峰值为评分窗内逐帧节点向量 RMS 的最大值。F2 为同工况参考。 |
| `w01_1p35_time.png` | 弹性轮越障 · 推理与积分耗时 | GP＋PD 纯计算 271.2 秒，较原粗的 254.1 秒增加 6.7%。F2 带观测归档 Engine 用时 13,917.8 秒，同口径纯积分待测。 |
| `w01_holdouts.png` | 弹性轮越障 · 四档留出对照 | 用 0.50–3.00 m/s 的 27 档训练数据重新拟合。四档留出中，原粗、GP＋PD 和 F2 均覆盖全程，仅 GP 名义力均提前退出。 |

[四路完整评分与耗时](F:/Coarse-to-Fine/W01-C2F/c64r1_wide_validation27_20261215_r01/summary.md) · [原始数值](F:/Coarse-to-Fine/W01-C2F/c64r1_wide_validation27_20261215_r01/summary.json)
"""
    (output / "w01_captions.md").write_text(content, encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    if summary["phase"] != "complete" or len(summary["training_speeds_m_s"]) != 27 or len(summary["cases"]) != 4:
        raise ValueError("Expected the completed 27-training-speed, four-holdout W01 results")
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    case = summary["cases"]["speed_1p35"]
    error_table(output, case, "位移与速度 RMS 误差", "w01_1p35_rms.png",
                (("position_rms_um", "位移 RMS (μm)", 1),
                 ("velocity_rms_m_s", "速度 RMS (mm/s)", 1e3)))
    error_table(output, case, "位移与速度峰值误差", "w01_1p35_peaks.png",
                (("peak_frame_position_rms_um", "位移峰值 (μm)", 1),
                 ("peak_frame_velocity_rms_m_s", "速度峰值 (mm/s)", 1e3)))
    timing_table(output, case)
    all_speeds_table(output, summary["cases"])
    captions(output)


if __name__ == "__main__":
    main()
