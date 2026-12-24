"""Score 18-degree footpad replays with GP-predicted nominal force."""

import argparse
import json
from pathlib import Path

import numpy as np

from certify_threshold import rms_metrics
from threshold_gp_score import (
    EVENTS, FIELDS, FINE, PAIR, RUNS, font_manager, format_axis, plt, report_scores,
)


PREVIOUS = RUNS / 'threshold_gp_tilt18_F16_01'
AUTONOMOUS = RUNS / 'threshold_autonomous_gp_tilt18_F16_01'
EVENT_LABELS = ('前掌初触', '前后垫共同承载')
PLOT_SERIES = {
    'nominal_gp': ('预测名义力', dict(color='#b75d22', lw=1.7)),
    'direct_pd': ('真名义力 + 直接参考 PD', dict(color='#1e538a', lw=2.1)),
    'nominal_gp_feedback': ('预测名义力 + 粗状态 GP',
                            dict(color='#077e71', ls='none', marker='o', ms=4.,
                                 mfc='white', mew=1., markevery=2)),
}
COMPARISONS = (
    ('nominal_gp', 'direct_pd'),
    ('nominal_gp_feedback', 'direct_pd'),
    ('nominal_gp_feedback', 'nominal_gp'),
    ('nominal_gp_feedback', 'true_nominal_feedback'),
)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def window_mask(clock, bounds):
    start, end = bounds
    return (clock >= start - 1e-12) & (clock <= end + 1e-12)


def score(cases, clock, windows, baseline, previous):
    summary, loaded = report_scores(cases, clock, windows, baseline)
    free = loaded['F16']['free']
    for window, bounds in windows.items():
        take = window_mask(clock, bounds)
        values = summary['scores'][window]
        comparisons = summary['comparisons'][window]
        for field in FIELDS:
            np.testing.assert_allclose(values['true_nominal_feedback'][field]['rms_error'],
                                       previous['scores'][window]['gp'][field]['rms_error'],
                                       rtol=1e-10, atol=1e-15)
        for candidate, control in COMPARISONS:
            if candidate not in values or control not in values:
                continue
            result = {}
            for field in FIELDS:
                current = values[candidate][field]['rms_error']
                old = values[control][field]['rms_error']
                difference = rms_metrics(loaded[candidate][field][take][:, free],
                                         loaded[control][field][take][:, free], clock[take])
                result[field] = dict(trajectory_rms_difference=difference['rms_error'],
                                     difference_in_rms_error_to_F16=current - old,
                                     error_ratio_to_F16=current / old if old else None,
                                     reduction_in_rms_error_to_F16_percent=100. * (1. - current / old) if old else None)
            comparisons[f'{candidate}_vs_{control}'] = result
    summary['true_nominal_gp_baseline_rms_verified'] = True
    summary['experiment'] = 'Same-condition 18 degree nominal GP replay with held-out forefoot impulse'
    return summary, loaded


def plot(clock, windows, loaded, output):
    font = 'C:/Windows/Fonts/msyh.ttc'
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(),
                         'axes.unicode_minus': False, 'text.color': '#263a48'})
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2), sharex='col')
    fig.subplots_adjust(left=.10, right=.98, top=.793, bottom=.114, hspace=.23, wspace=.23)
    fig.suptitle('18° 双足垫 · 名义力改用 GP 预测后的局部误差', y=.976,
                 fontsize=16, weight='semibold')
    fine = loaded['F16']
    free = fine['free']
    components = (('local_q', 1e6, '位移 RMS (μm)'), ('local_v', 1e3, '速度 RMS (mm/s)'))
    for col, (window, title) in enumerate(zip(EVENTS, EVENT_LABELS)):
        bounds = windows[window]
        take = window_mask(clock, bounds)
        start, end = bounds
        for row, (field, scale, ylabel) in enumerate(components):
            ax = axes[row, col]
            target = fine[field][take][:, free]
            for name, (label, style) in PLOT_SERIES.items():
                delta = loaded[name][field][take][:, free] - target
                error = np.sqrt(np.mean(np.sum(delta**2, axis=-1), axis=1)) * scale
                ax.plot(clock[take] * 1e3, np.maximum(error, 1e-10), label=label, **style)
            format_axis(ax, start, end, ylabel if col == 0 else None)
            if row == 0:
                ax.set_title(f'{title}   {start * 1e3:g}–{end * 1e3:g} ms', loc='left',
                             fontsize=11, weight='semibold', pad=8)
            else:
                ax.set_xlabel('时间 (ms)', fontsize=10, labelpad=4)
            if start < .0596 < end:
                ax.axvline(59.60, color='#94a4af', lw=.85, ls=':', zorder=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, frameon=False, loc='upper center',
               bbox_to_anchor=(.54, .908), fontsize=10, columnspacing=1.65)
    fig.text(.1, .03, '相对 26,624 单元解 · 每 20 μs 统计 112 个共点自由橡胶节点 · 对数纵轴',
             fontsize=9)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-root', type=Path, default=AUTONOMOUS)
    parser.add_argument('--baseline-only', action='store_true', help='Recheck completed prior baselines')
    args = parser.parse_args()
    baseline = read_json(PAIR / 'independent_F16_score.json')
    previous = read_json(PREVIOUS / 'four_way_F16_score.json')
    windows = baseline['window_intervals_s']
    dt = baseline['clock_s']
    clock = np.arange(round(windows['whole'][1] / dt) + 1) * dt
    cases = {'F16': FINE, 'direct_pd': PAIR / 'pd_kick', 'true_nominal_feedback': PREVIOUS / 'gp_kick'}
    if not args.baseline_only:
        cases.update(nominal_gp=args.new_root / 'nominal_gp',
                     nominal_gp_feedback=args.new_root / 'nominal_gp_feedback')
    summary, loaded = score(cases, clock, windows, baseline, previous)
    if not args.baseline_only:
        plot(clock, windows, loaded, args.new_root / 'autonomous_gp_F16_errors.png')
        (args.new_root / 'autonomous_gp_F16_score.json').write_text(json.dumps(summary, indent=2) + '\n',
                                                                   encoding='utf-8')
    display = {window: {name: [case['local_q']['rms_error'] * 1e6, case['local_v']['rms_error'] * 1e3]
                        for name, case in summary['scores'][window].items()}
               for window in EVENTS}
    print(json.dumps(dict(local_q_um_and_local_v_mm_per_s=display), indent=2), flush=True)


if __name__ == '__main__':
    main()
