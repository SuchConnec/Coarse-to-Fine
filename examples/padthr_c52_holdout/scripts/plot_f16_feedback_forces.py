"""Compare native and applied support in the 18-degree F16 feedback replay."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

import threshold_replay as replay


DT, END = 4e-7, .074
WINDOWS = {'front_touch': (59.5, 60.4), 'shared_support': (66.8, 69.7)}
PAIR = replay.RUNS / 'threshold_pd_tilt18_F16_pair01'
SOURCES = {
    'raw': replay.RUNS / 'threshold_replay_tilt18_C_dt040_74ms_01',
    'nominal': PAIR / 'nominal_kick',
    'pd': PAIR / 'pd_kick',
    'fine': replay.RUNS / 'threshold_cert_tilt18_F16_r16_dt040_74ms_01',
}
LABELS = {'raw': '原粗 104', 'nominal': '仅名义力 104',
          'pd': '名义力 + PD 104', 'fine': '细解 26,624'}
COLORS = {'raw': '#69757d', 'nominal': '#bb641a', 'pd': '#007d70', 'fine': '#223b77'}
LINE = {'raw': ':', 'nominal': '-', 'pd': '--', 'fine': '-'}
NOMINAL_ALL, NOMINAL_FRONT, DEFICIT, PD_ALL = '#7045a0', '#bc4e8a', '#223b77', '#007d70'
OUT = replay.ROOT / 'figures/tilt18_F16_feedback/force_balance'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def window_mask(edges_ms, bounds):
    low, high = bounds
    return (edges_ms[:-1] >= low - 1e-8) & (edges_ms[1:] <= high + 1e-8)


def read_contact(folder, elements):
    model = replay.source_model(folder)
    if len(model['quad']) != elements or float(model['tilt_deg']) != 18.:
        raise ValueError(f'Unexpected model in {folder}')
    time, glob, groups = replay.BASE.history(folder / f'{replay.CASE}T01', preload=True)
    if elements == 104:
        steps = np.rint(time / DT).astype(int)
        np.testing.assert_array_equal(steps, np.arange(len(steps)))
        np.testing.assert_allclose(glob[:, 6], DT, rtol=1e-5, atol=0.)
        time = steps * DT
    if not np.all(np.diff(time) > 0.) or time[-1] < END:
        raise ValueError(f'Incomplete native history in {folder}')
    _, edges, force = replay.force_packets(time, groups)
    return model, time, groups[4], edges, force[..., 1]


def applied_forces(edges):
    """Return actual nominal and callback loads, keeping the kick separate."""
    config = {key: read_json((PAIR / branch) / 'receipt.json')['callback_config']
              for key, branch in [('nominal', 'nominal_kick'), ('pd', 'pd_kick')]}
    if (config['nominal']['nominal_f64_loads_sha256'] != config['pd']['nominal_f64_loads_sha256']
            or config['nominal']['kick_cycle'] != config['pd']['kick_cycle']):
        raise ValueError('Replay branches did not use the same nominal load and pulse clock')
    kick = config['pd']['kick_cycle']
    steps = replay.STEPS
    clock = np.arange(steps + 1) * DT
    trace = {key: np.memmap(SOURCES[key] / 'pd_applied.f64', mode='r', dtype='<f8',
                           shape=(steps - kick + 1, 6 + 2 * len(replay.FREE)))
             for key in ('nominal', 'pd')}
    for values in trace.values():
        np.testing.assert_array_equal(values[:, 0], np.arange(kick, steps + 1))
        np.testing.assert_allclose(values[:, 1], clock[kick:], rtol=0., atol=5e-12)
    np.testing.assert_array_equal(trace['nominal'][0, 6:], trace['pd'][0, 6:])
    if np.any(trace['nominal'][1:, 6:]):
        raise ValueError('The nominal-only callback contains additional loads after the pulse')

    with np.load(SOURCES['nominal'] / 'applied_load.npz', allow_pickle=False) as load:
        np.testing.assert_array_equal(load['time_s'], clock)
        vertical = load['dof'] == 'Y'
        ids = load['node_ids'][vertical] - 1
        np.testing.assert_array_equal(ids, replay.INDEPENDENT)
        nominal = load['loads'][:-1, vertical].copy()
    kick_vertical = trace['nominal'][0, 7::2]
    nominal[kick, :len(replay.FREE)] -= kick_vertical
    pd = trace['pd'][1:-1, 7::2]  # First row is the pulse. Last is the end guard.

    dt = np.full(steps, DT)
    dt[0] *= .5  # Same native first-step contribution as the momentum audit.

    def packet(force):
        cumulative = np.r_[0., np.cumsum(force * dt)]
        return np.diff(np.interp(edges, clock, cumulative)) / np.diff(edges)

    series = {'nominal_total': packet(nominal.sum(axis=1))}
    model = replay.SMALL
    parts = {'heel': model['grid'][0], 'forefoot': model['grid'][1], 'plate': [replay.MASTER]}
    for group, group_ids in parts.items():
        where = np.isin(ids, group_ids)
        series[f'nominal_{group}'] = packet(nominal[:, where].sum(axis=1))
        feedback = np.zeros(steps)
        feedback[kick+1:] = pd[:, where[:len(replay.FREE)]].sum(axis=1)
        series[f'pd_{group}'] = packet(feedback)
    series['pd_total'] = sum(series[f'pd_{group}'] for group in parts)
    pulse = np.zeros(steps)
    pulse[kick] = kick_vertical.sum()
    series['kick'] = packet(pulse)
    np.testing.assert_allclose(series['nominal_total'],
                               sum(series[f'nominal_{group}'] for group in parts), rtol=0., atol=1e-9)
    for key in ('nominal', 'pd'):
        force = series['nominal_total'] + series['kick']
        if key == 'pd':
            force = force + series['pd_total']
        expected = read_json(SOURCES[key] / 'audit.json')['applied_xy_impulse_Ns'][1]
        np.testing.assert_allclose(np.diff(edges) @ force, expected, rtol=0., atol=1e-10)
    return series, float(clock[kick] * 1e3)


def min_gaps(native, requested_ms):
    model, time, state = native[:3]
    stamp = int(np.argmin(abs(time - requested_ms * 1e-3)))
    ids = np.union1d(model['fore_contact_nodes'], model['grid'][1, -1, [0, -1]])
    dofs = replay.BASE.channels({**state, 'data': state['data'][stamp:stamp+1]},
                                 [1, 2], (ids + 1).tolist())[0]
    pos = model['initial_m'].copy()
    pos[ids] += dofs
    node, edge = replay.exposed_polyline_gap(pos[None, ...], model)
    return dict(frame_ms=float(time[stamp] * 1e3), node_clearance_um=node*1e6,
                continuous_edge_clearance_um=edge*1e6)


def compute():
    replay.configure_case(18., END, DT)
    native = {key: read_contact(path, 26624 if key == 'fine' else 104)
              for key, path in SOURCES.items()}
    edges = native['fine'][3]
    series, kick_ms = applied_forces(edges)
    for name, (model, _, _, local_edges, force) in native.items():
        np.testing.assert_array_equal(local_edges, edges)
        np.testing.assert_array_equal(model['ground_profile_m'], native['fine'][0]['ground_profile_m'])
        series[f'{name}_heel_native'], series[f'{name}_forefoot_native'] = force.T
        series[f'{name}_native_support'] = force.sum(axis=1)
    for name in ('nominal', 'pd'):
        for pad in ('forefoot', 'heel'):
            series[f'{name}_{pad}_deficit'] = series[f'fine_{pad}_native'] - series[f'{name}_{pad}_native']
        series[f'{name}_native_deficit'] = series['fine_native_support'] - series[f'{name}_native_support']
        series[f'{name}_with_load'] = series[f'{name}_native_support'] + series['nominal_total'] + series['kick']
        if name == 'pd':
            series[f'{name}_with_load'] += series['pd_total']
        series[f'{name}_support_residual'] = series[f'{name}_with_load'] - series['fine_native_support']

    report = dict(sources={key: str(path) for key, path in SOURCES.items()},
                  force_packet_us=replay.BASE.FORCE_DT * 1e6, sign='positive upward in global Y',
                  kick_ms=kick_ms, whole_impulse_Ns={key: float(np.diff(edges) @ values)
                                                     for key, values in series.items()}, windows={})
    for name, bounds in WINDOWS.items():
        used = window_mask(edges * 1e3, bounds)
        duration = np.diff(edges)[used]
        stats = {}
        for key, values in series.items():
            v = values[used]
            impulse = float(duration @ v)
            stats[key] = dict(mean_N=impulse/duration.sum(), impulse_Ns=impulse,
                              min_N=float(v.min()), max_N=float(v.max()),
                              rms_N=float(np.sqrt(np.average(v**2, weights=duration))))
        peak = np.flatnonzero(used)[np.argmax(series['fine_forefoot_native'][used])]
        center_ms = float((edges[peak] + edges[peak+1]) * 500)
        report['windows'][name] = dict(interval_ms=bounds, series=stats,
            fine_forefoot_peak=dict(interval_ms=(edges[peak:peak+2]*1e3).tolist(),
                values_N={key: float(value[peak]) for key, value in series.items()},
                geometry={key: min_gaps(value, center_ms) for key, value in native.items()}))
    report['forefoot_contact_node_count'] = {key: len(value[0]['fore_contact_nodes'])
                                             for key, value in native.items()}
    return edges * 1e3, series, report


def line(ax, edges, values, limits, **style):
    bins = np.flatnonzero((edges[:-1] < limits[1]) & (edges[1:] > limits[0]))
    ax.stairs(values[bins], edges[bins[0]:bins[-1]+2], baseline=None, **style)


def format_axes(ax, limits, title=None):
    ax.set_xlim(limits)
    ax.grid(axis='y', color='#dce5e8', lw=.65)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#abbac1')
    ax.tick_params(labelsize=9, length=3, color='#899da7')
    if title:
        ax.set_title(title, loc='left', color='#263a48', fontsize=11, weight='semibold')


def reactions(ax, edges, series, limits, pad):
    for case in ('raw', 'fine', 'nominal', 'pd'):
        line(ax, edges, series[f'{case}_{pad}_native'], limits, color=COLORS[case],
             ls=LINE[case], lw=2.25 if case == 'nominal' else 1.45)


def nominal_load(ax, edges, series, limits):
    for key, label, color, style in (
        ('nominal_total', '名义力合力', NOMINAL_ALL, '-'),
        ('nominal_forefoot', '施于前掌的名义力', NOMINAL_FRONT, '--'),
        ('pd_forefoot_deficit', '细解与加 PD 的前掌反力差', DEFICIT, ':'),
    ):
        line(ax, edges, series[key], limits, label=label, color=color, ls=style, lw=1.65)
    ax.axhline(0, color='#85959c', lw=.7, zorder=0)


def feedback(ax, edges, series, limits):
    line(ax, edges, series['pd_total'], limits, color=PD_ALL, lw=1.55)
    ax.axhline(0, color='#85959c', lw=.7, zorder=0)


def case_legend(fig):
    handles = [Line2D([], [], color=COLORS[key], ls=LINE[key], lw=2, label=LABELS[key])
               for key in ('raw', 'nominal', 'pd', 'fine')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, .939),
               ncols=4, frameon=False, fontsize=10)


def draw(edges, series):
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
                         'axes.unicode_minus': False, 'text.color': '#263a48'})
    fig, axes = plt.subplots(4, 2, figsize=(12.1, 9.5), sharex='col')
    fig.subplots_adjust(left=.089, right=.978, top=.862, bottom=.09, hspace=.35, wspace=.19)
    fig.suptitle('18° 足垫落地 · 前掌初触与共同承载', y=.982, size=18, weight='semibold')
    case_legend(fig)
    for col, (bounds, limits, title) in enumerate(zip(WINDOWS.values(), ((59.3, 60.6), (66.45, 70.05)),
                    ('前掌初触', '前后垫共同承载'))):
        axs = axes[:, col]
        fig.text(.293 if col == 0 else .779, .876, f'{title}   {bounds[0]:g}–{bounds[1]:g} ms',
                 ha='center', color='#223b77', size=12, weight='semibold')
        for row, (ax, subtitle) in enumerate(zip(axs, ('后跟原生反力', '前掌原生反力', '名义力竖向分量', 'PD 竖向合力'))):
            ax.axvspan(*bounds, color='#edf3f7', zorder=0)
            if col == 0:
                ax.axvline(59.6, color='#8a9da5', ls=':', lw=.85, zorder=1)
                ax.set_ylabel('竖向力 (N)', fontsize=10)
            format_axes(ax, limits, subtitle)
        reactions(axs[0], edges, series, limits, 'heel')
        reactions(axs[1], edges, series, limits, 'forefoot')
        nominal_load(axs[2], edges, series, limits)
        feedback(axs[3], edges, series, limits)
        axs[-1].set_xlabel('时间 (ms)')
    axes[2, 0].legend(loc='upper left', bbox_to_anchor=(-.01, 1.01), frameon=True,
                      framealpha=.9, labelspacing=.2, borderpad=.26, facecolor='white', fontsize=8)
    fig.text(.089, .027, '正值向上 · 每 100 μs 冲量平均 · 底色为统计窗 · 左列竖虚线为 59.60 ms 脉冲', size=9)
    fig.savefig(OUT / 'contact_force_zoom.png', dpi=175)
    plt.close(fig)

    limits = (0., 74.)
    fig, axes = plt.subplots(2, 2, figsize=(12.1, 6.5), sharex=True)
    fig.subplots_adjust(left=.089, right=.978, top=.831, bottom=.129, hspace=.32, wspace=.19)
    fig.suptitle('18° 足垫落地 · 0–74 ms 全程竖向力', y=.984, size=18, weight='semibold')
    case_legend(fig)
    for ax, title in zip(axes.flat, ('后跟原生反力', '前掌原生反力', '名义力竖向合力', 'PD 竖向合力')):
        for bounds in WINDOWS.values():
            ax.axvspan(*bounds, color='#dce8f0', zorder=0)
        format_axes(ax, limits, title)
    reactions(axes[0, 0], edges, series, limits, 'heel')
    reactions(axes[0, 1], edges, series, limits, 'forefoot')
    line(axes[1, 0], edges, series['nominal_total'], limits, color=NOMINAL_ALL, lw=1.55)
    feedback(axes[1, 1], edges, series, limits)
    for ax in axes[1]:
        ax.set_xlabel('时间 (ms)')
    for ax in axes[:, 0]:
        ax.set_ylabel('竖向力 (N)')
    fig.text(.089, .032, '正值向上 · 每 100 μs 冲量平均 · 底色为初触和共同承载统计窗', size=9)
    fig.savefig(OUT / 'contact_force_full.png', dpi=175)
    plt.close(fig)


def main():
    edges, series, report = compute()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'forces_100us.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['left_ms', 'right_ms', *(f'{name}_N' for name in series)])
        writer.writerows(zip(edges[:-1], edges[1:], *series.values()))
    replay.BASE.write_json(OUT / 'force_balance.json', report)
    draw(edges, series)


if __name__ == '__main__':
    main()
