"""Score four 18-degree footpad replays against the original 26,624-element history."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from certify_threshold import load_for_comparison, rms_metrics


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / 'runs'
PAIR = RUNS / 'threshold_pd_tilt18_F16_pair01'
FINE = RUNS / 'threshold_cert_tilt18_F16_r16_dt040_74ms_01'
FIELDS = ('global_q', 'global_v', 'local_q', 'local_v')
EVENTS = ('front_touch', 'shared_support')
LABELS = {'nominal': '仅名义力', 'direct_pd': '直接参考 PD',
          'gp': '粗状态 GP', 'bias_only': '仅相位偏置'}
STYLES = {'nominal': dict(color='#b75d22', ls='-', lw=1.6),
          'direct_pd': dict(color='#1e538a', ls='-', lw=2.1),
          'gp': dict(color='#077e71', ls='none', marker='o', ms=3.5, mfc='white', mew=1., markevery=3),
          'bias_only': dict(color='#8454a0', ls='--', lw=1.65)}


def load_history(path, clock, elements):
    run = load_for_comparison(path, clock, common_refinement=1)
    meta = run['metadata']
    receipt = meta['receipt']
    recorded_elements = receipt['geometry']['moving_q4'] if elements == 26624 else receipt['elements']
    if recorded_elements != elements or receipt['tilt_deg'] != 18. or not meta['native_normal_termination']:
        raise ValueError(f'{path}: expected a completed 18-degree, {elements}-element run')
    return run


def report_scores(cases, clock, windows, prior):
    loaded = {name: load_history(folder, clock, 26624 if name == 'F16' else 104)
              for name, folder in cases.items()}
    fine = loaded['F16']
    free = fine['free']
    if np.count_nonzero(free) != 112:
        raise ValueError('Expected 112 shared free rubber nodes in the scoring domain')
    candidate_names = tuple(name for name in loaded if name != 'F16')
    for name in candidate_names:
        candidate = loaded[name]
        np.testing.assert_array_equal(candidate['free'], free)
        np.testing.assert_array_equal(candidate['ground_profile_m'], fine['ground_profile_m'])
        np.testing.assert_allclose(candidate['initial'], fine['initial'], rtol=0., atol=1e-13)
    counts, errors, comparisons = {}, {}, {}
    matchups = (('gp', 'direct_pd'), ('gp', 'bias_only'), ('bias_only', 'nominal'))
    for window, (lo, hi) in windows.items():
        mask = (clock >= lo - 1e-12) & (clock <= hi + 1e-12)
        counts[window] = int(mask.sum())
        errors[window] = {name: {} for name in candidate_names}
        comparisons[window] = {}
        for field in FIELDS:
            ref_values = fine[field][mask][:, free]
            data = {name: loaded[name][field][mask][:, free] for name in candidate_names}
            for name, value in data.items():
                metrics = rms_metrics(value, ref_values, clock[mask])
                errors[window][name][field] = metrics
                if name in ('nominal', 'direct_pd'):
                    archived = prior['scores'][FINE.name][window][field]
                    archived_values = archived['raw' if name == 'nominal' else 'corrected']
                    np.testing.assert_allclose(metrics['rms_error'], archived_values['rms_error'],
                                               rtol=1e-10, atol=1e-15)
            for a, b in matchups:
                if a not in data or b not in data:
                    continue
                first = errors[window][a][field]['rms_error']
                second = errors[window][b][field]['rms_error']
                pair = comparisons[window].setdefault(f'{a}_vs_{b}', {})
                pair[field] = dict(
                    trajectory_rms_difference=rms_metrics(data[a], data[b], clock[mask])['rms_error'],
                    difference_in_rms_error_to_F16=first - second,
                    reduction_in_rms_error_to_F16_percent=100 * (1. - first / second) if second else None,
                )
    report = dict(
        reference='Original native T01 archive for the 26,624-element model',
        clock_s=prior['clock_s'], window_intervals_s=windows, window_sample_counts=counts,
        common_free_rubber_nodes=int(free.sum()), archive_baseline_rms_verified=True,
        metric_definition=('Same as independent_F16_score.json. Align displacement and native half-step velocity '
                           'separately at each physical scoring time; vector norm over x and y, equal free-node '
                           'weights, trapezoidal time mean. Local fields subtract rigid plate motion and '
                           'the initial value. Displacement is in m and velocity in m/s.'),
        sources={name: dict(folder=str(path.resolve()),
                            native_t01_sha256=loaded[name]['metadata']['raw_t01_sha256'])
                 for name, path in cases.items()},
        scores=errors, comparisons=comparisons,
    )
    return report, loaded


def plot_errors(clock, windows, loaded, summary, output):
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
                         'axes.unicode_minus': False, 'text.color': '#263a48'})
    fine = loaded['F16']
    free = fine['free']
    trace = {}
    for name in LABELS:
        trace[name] = {}
        for key in ('local_q', 'local_v'):
            delta = loaded[name][key][:, free] - fine[key][:, free]
            trace[name][key] = np.sqrt(np.mean(np.sum(delta**2, axis=-1), axis=1))

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2), sharex='col')
    fig.subplots_adjust(left=.10, right=.98, top=.793, bottom=.114, hspace=.23, wspace=.23)
    fig.suptitle('18° 双足垫 · 相对 26,624 单元解的局部运动误差', y=.976,
                 fontsize=16, weight='semibold')
    titles = ('前掌初触', '前后垫共同承载')
    field_and_scale = [('local_q', 1e6, '位移 RMS (μm)'), ('local_v', 1e3, '速度 RMS (mm/s)')]
    for col, (window, title) in enumerate(zip(EVENTS, titles)):
        lo, hi = windows[window]
        use = (clock >= lo - 1e-12) & (clock <= hi + 1e-12)
        for row, (key, scale, ylabel) in enumerate(field_and_scale):
            ax = axes[row, col]
            floor = min(summary['scores'][window][name][key]['rms_error'] * scale for name in LABELS) / 100
            for name in ('nominal', 'bias_only', 'direct_pd', 'gp'):
                error = trace[name][key][use] * scale
                ax.plot(clock[use] * 1e3, np.maximum(error, max(floor, 1e-10)),
                        **STYLES[name], label=LABELS[name])
            format_axis(ax, lo, hi, ylabel if col == 0 else None)
            if row == 0:
                ax.set_title(f'{title}   {lo * 1e3:g}–{hi * 1e3:g} ms', loc='left',
                             fontsize=11, weight='semibold', pad=8)
            else:
                ax.set_xlabel('时间 (ms)', fontsize=10, labelpad=4)
            kick = .0596
            if lo < kick < hi:
                ax.axvline(kick * 1e3, color='#94a4af', lw=.85, ls=':', zorder=0)
    legend_handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(legend_handles, legend_labels, ncol=4, frameon=False, loc='upper center',
               bbox_to_anchor=(.54, .908), fontsize=10, columnspacing=1.55)
    fig.text(.1, .03, '每 20 μs 统计 112 个共点自由橡胶节点 · 对数纵轴 · 竖虚线为 59.60 ms 脉冲', fontsize=9)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def format_axis(ax, lo, hi, ylabel):
    ax.set(xlim=(lo * 1e3, hi * 1e3), yscale='log', ylabel=ylabel)
    ax.grid(axis='y', which='major', color='#dde7ec', lw=.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#a9b9c2')
    ax.tick_params(labelsize=9, length=3, color='#899da7')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-root', type=Path, default=RUNS / 'threshold_gp_tilt18_F16_01')
    parser.add_argument('--baseline-only', action='store_true', help='Reproduce the archived pair without writing output')
    args = parser.parse_args()
    prior = json.loads((PAIR / 'independent_F16_score.json').read_text(encoding='utf-8'))
    windows = prior['window_intervals_s']
    clock = np.arange(round(windows['whole'][1] / prior['clock_s']) + 1) * prior['clock_s']
    cases = {'F16': FINE, 'nominal': PAIR / 'nominal_kick', 'direct_pd': PAIR / 'pd_kick'}
    if not args.baseline_only:
        cases.update(gp=args.new_root / 'gp_kick', bias_only=args.new_root / 'bias_kick')
    report, loaded = report_scores(cases, clock, windows, prior)
    if not args.baseline_only:
        (args.new_root / 'four_way_F16_score.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        plot_errors(clock, windows, loaded, report, args.new_root / 'four_way_F16_errors.png')
    console = {window: {name: [fields['local_q']['rms_error'] * 1e6, fields['local_v']['rms_error'] * 1e3]
                        for name, fields in report['scores'][window].items()}
               for window in EVENTS}
    print(json.dumps(dict(local_q_um_and_local_v_mm_per_s=console), indent=2), flush=True)


if __name__ == '__main__':
    main()
