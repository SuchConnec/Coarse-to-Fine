"""Render the observed native wheel at 86 ms for the four W01 showcase routes."""

from argparse import ArgumentParser
from bisect import bisect_left
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
import numpy as np

REFERENCE = Path(__file__).resolve().parents[1]/'FEM/v016_learning/wheel_obstacle_w01/reference_v03'
sys.path.insert(0, str(REFERENCE))
from audit_projected_contact import contact_model


DATA = Path('F:/Coarse-to-Fine/W01-C2F')
PD_SCORE = DATA/'c64r1_wide_gp_pilot20_20261206_r01/rollouts/speed_1p865/score.json'
ONLY_SCORE = DATA/'c64r1_native_error_propagation_1p865_20261207_r01/score.json'
TIME_S = 0.086
WINDOW = 'obstacle_76_88_ms'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def observed_wheel(folder, level):
    geometry = read_json(folder/'geometry.json')
    if geometry['level'] != level or (folder/'exit_code.txt').read_text().strip() != '0':
        raise ValueError(f'Unexpected run geometry or failed native execution: {folder}')
    selected = geometry['selected_nodes']
    slots = {node: i for i, node in enumerate(selected)}
    tread = list(dict.fromkeys(node for node in geometry['slave_nodes'] if node in slots))
    inner = [node for node in geometry['hub_secondary_nodes'] if node in slots]
    hub = geometry['hub_id']
    if len(tread) != 64 or len(inner) != 64 or hub not in slots:
        raise ValueError(f'Expected 64 observed points per outline and the hub: {folder}')
    observed = [hub, *tread, *inner]
    columns = 1+4*np.array([slots[node] for node in observed])[:, None]+np.arange(2)
    binary = folder/'selected_states.bin'
    width = 1+4*len(selected)
    rows, remainder = divmod(binary.stat().st_size, 8*width)
    if remainder or rows < 2:
        raise ValueError(f'Incomplete native observer record: {binary}')
    states = np.memmap(binary, mode='r', dtype='<f8', shape=(rows, width))
    times = states[:, 0]
    index = bisect_left(times, TIME_S)
    if not 0 < index < rows or not times[index-1] < TIME_S <= times[index]:
        raise ValueError(f'Native archive does not bracket {TIME_S} s: {binary}')
    fraction = (TIME_S-times[index-1])/(times[index]-times[index-1])
    snapshot = (states[index-1, columns]*(1-fraction)+states[index, columns]*fraction)*1e3
    if not np.isfinite(snapshot).all():
        raise ValueError(f'Nonfinite sampled positions: {binary}')
    return snapshot[0], snapshot[1:65], snapshot[65:], contact_model(folder/'otto_gpts.dat').spline


def render(output):
    pd = read_json(PD_SCORE)
    only = read_json(ONLY_SCORE)
    if pd['speed_m_s'] != 1.865 or only['speed_m_s'] != 1.865 or pd['target'] != only['f2_target']:
        raise ValueError('The score receipts do not bind the same held-out speed and fine target')
    nominal = only['lanes_to_f2']['gp_only']
    routes = (
        ('原粗 FEM', Path(pd['raw_source']), 'C64R1', '#405d70', pd['common_windows'][WINDOW]['uncorrected_c64r1']),
        ('仅 GP 名义力', Path(nominal['native']['path']), 'C64R1', '#b45327', only['common_f2_windows']['gp_only'][WINDOW]),
        ('GP 名义力＋PD', Path(pd['lanes']['explicit_reference']['native']['path']), 'C64R1', '#087a75',
         pd['common_windows'][WINDOW]['explicit_reference']),
        ('细网格参考', Path(pd['raw_f2_source']), 'F2', '#405d70', None),
    )
    render_data = [observed_wheel(folder, level) for _, folder, level, _, _ in routes]
    spline = render_data[0][-1]
    for _, _, _, other in render_data[1:]:
        np.testing.assert_array_equal(other.t, spline.t)
        np.testing.assert_array_equal(other.c, spline.c)
    road = spline(np.linspace(spline.t[spline.k], spline.t[-1-spline.k], 1801))*1e3
    road = road[np.argsort(road[:, 0])]

    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(),
                         'axes.unicode_minus': False, 'axes.labelcolor': '#364b58'})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.94, top=.81, bottom=.13, hspace=.37, wspace=.22)
    fig.text(.09, .948, '弹性轮越障', fontsize=24, weight='bold', color='#172d3b')
    fig.text(.09, .903, '整工况留出 1.865 m/s   ·   86 ms 原比例快照', fontsize=12, color='#435866')
    for index, ((label, _, _, color, score), (hub, tread, inner, _)) in enumerate(zip(routes, render_data)):
        axis = axes.flat[index]
        axis.set_title(label, fontsize=13, weight='bold', loc='left', color=color, pad=21)
        metric = ('F2 评分基准' if score is None else
                  f'{score["position_rms_um"]:,.1f} µm 位移  /  {1e3*score["velocity_rms_m_s"]:,.1f} mm/s 速度')
        axis.text(0, 1.015, metric, color='#435866', fontsize=9, transform=axis.transAxes)
        axis.fill_between(road[:, 0], -5, road[:, 1], color='#e7edf0', zorder=0)
        axis.plot(*road.T, color='#687983', lw=.95, zorder=2)
        axis.fill(*tread.T, color=color, alpha=.15, zorder=3)
        axis.fill(*inner.T, color='white', zorder=4)
        for outline in (tread, inner):
            closed = np.vstack([outline, outline[:1]])
            axis.plot(*closed.T, color=color, lw=1.25, zorder=5)
        axis.plot([hub[0], inner[0, 0]], [hub[1], inner[0, 1]], color=color, lw=1., zorder=5)
        axis.scatter(*hub, s=10, color=color, zorder=6)
        axis.set(xlim=(-71, 43), ylim=(-3.5, 104), aspect='equal')
        axis.grid(axis='y', color='#dce5e9', linewidth=.55)
        axis.tick_params(colors='#435866', labelsize=8, length=3)
        axis.spines[['top', 'right']].set_visible(False)
        if index % 2 == 0:
            axis.set_ylabel('y (mm)')
        if index >= 2:
            axis.set_xlabel('x (mm)')
    fig.text(.09, .061, '各栏数字为 76–88 ms 越障窗相对 F2 的 RMS 误差。', color='#435866', fontsize=10)
    fig.text(.09, .033, '轮廓取自原生记录的内外圈材料点，路面取自同工况接触样条。', color='#435866', fontsize=9)
    output = output.resolve()
    if not output.is_relative_to(DATA.resolve()) or output.suffix.lower() != '.png':
        raise ValueError('Output must be a new PNG in the W01 F: archive')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as handle:
        fig.savefig(handle, format='png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    render(parser.parse_args().out)
