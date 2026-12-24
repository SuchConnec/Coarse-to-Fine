"""Render large, four-route EJS01 tables using the archived metric precision."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
TABLES = ROOT / 'tables'
CASES = {'speed_4p125': '4.125', 'speed_5p375': '5.375'}
LANES = ('raw_c144', 'gp_only', 'gp_pd', 'f3')
HEADERS = ('误差指标', '原粗 C144', '粗网格＋GP', '粗网格＋GP＋PD', '细参考 F3')
PRIMARY = (
    ('displacement_m', '位移（μm）', 1e6),
    ('velocity_m_s', '速度（mm/s）', 1e3),
    ('rubber_displacement_m', '胶体变形位移（μm）', 1e6),
    ('rubber_speed_m_s', '胶体变形速度（mm/s）', 1e3),
    ('transmitted_torque_nm', '传递扭矩（mN·m）', 1e3),
    ('output_angle_rad', '输出轴角度（μrad）', 1e6),
    ('output_omega_rad_s', '输出轴角速度（mrad/s）', 1e3),
)
WINDOWS = {'full': '全程', 'around_flank_swap': '换边', 'reversal': '反转', 'hold': '停驱'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fmt(value):
    return f'{value:,.1f}'


def reduction(raw, value):
    if raw == 0:
        return '—'
    percent = 100 * (1 - value / raw)
    if abs(percent) < .05:
        return '0.0%'
    return ('↓' if percent >= 0 else '↑') + f'{abs(percent):.1f}%'


def error_row(label, values):
    return [label, *(fmt(x) + ('\n' + reduction(values[0], x) if i in (1, 2) and values[0] else '')
                     for i, x in enumerate(values))]


def render(name, subtitle, headers, rows, *, footer, widths=(565, 290, 305, 418, 270)):
    pad, head_top, header_h, row_h = 54, 159, 92, 112
    width = sum(widths) + 2 * pad
    end = head_top + header_h + row_h * len(rows)
    im = Image.new('RGB', (width, end + 81), 'white')
    d = ImageDraw.Draw(im)
    fonts = Path('C:/Windows/Fonts')
    regular = ImageFont.truetype(str(fonts / 'msyh.ttc'), 47)
    bold = ImageFont.truetype(str(fonts / 'msyhbd.ttc'), 45)
    header_font = ImageFont.truetype(str(fonts / 'msyhbd.ttc'), 44)
    change_font = ImageFont.truetype(str(fonts / 'msyh.ttc'), 39)
    title_font = ImageFont.truetype(str(fonts / 'msyhbd.ttc'), 56)
    note_font = ImageFont.truetype(str(fonts / 'msyh.ttc'), 28)

    def cell_text(text, x, y, column, font, fill, left=False):
        if d.textlength(text, font=font) > column - 22:
            raise ValueError(f'Text exceeds column width: {name}, {text}')
        d.text((x + 16 if left else x + column / 2, y), text, font=font, fill=fill,
               anchor='lm' if left else 'mm')

    d.text((pad, 32), subtitle, font=title_font, fill='#183748')
    d.rectangle((pad, head_top, width-pad, head_top+header_h), fill='#23485a')
    x = pad
    for i, (header, column) in enumerate(zip(headers, widths)):
        cell_text(header, x, head_top+header_h/2, column, header_font, 'white', i == 0)
        x += column
    for i, row in enumerate(rows):
        y = head_top + header_h + i * row_h
        d.rectangle((pad, y, width-pad, y+row_h), fill='#edf3f5' if i % 2 == 0 else 'white')
        d.line((pad, y+row_h, width-pad, y+row_h), fill='#d3e0e5')
        x = pad
        for j, (value, column) in enumerate(zip(row, widths)):
            lines = value.split('\n')
            if len(lines) == 1:
                cell_text(value, x, y+row_h/2, column, bold if j == 0 else regular, '#173848', j == 0)
            else:
                cell_text(lines[0], x, y+33, column, regular, '#173848')
                color = '#146046' if lines[1].startswith('↓') else '#9b4e17' if lines[1].startswith('↑') else '#526872'
                cell_text(lines[1], x, y+82, column, change_font, color)
            x += column
    d.text((pad, end+23), footer, font=note_font, fill='#526872')
    if d.textlength(footer, font=note_font) > width - pad * 2:
        raise ValueError(f'Footer does not fit: {name}')
    im.save(TABLES / name, optimize=True)


def md_table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |',
                      *['| '+' | '.join(cell.replace('\n', '（') + ('）' if '\n' in cell else '')
                                        for cell in row)+' |' for row in rows]])


def accuracy_rows(accuracy, window, metrics, statistic):
    return [error_row(label, [accuracy['metrics'][lane][window][key][statistic]*scale for lane in LANES])
            for key, label, scale in metrics]


def boundary_rows(accuracy, window, statistic):
    rows, comparison = [], []
    metric_specs = [('displacement_m', '边界位移', 'μm', 1e6), ('velocity_m_s', '边界速度', 'mm/s', 1e3)]
    for key, name, unit, scale in metric_specs:
        for method, method_label in (('q4', 'Q4提升'), ('learned', '学习重建')):
            values = [accuracy['metrics'][lane][window][key][method]['all_boundary'][statistic]*scale for lane in LANES[:3]]
            rows.append(error_row(f'{name} · {method_label}（{unit}）', [*values, 0.]))
        before = [accuracy['metrics'][lane][window][key]['q4']['all_boundary'][statistic]*scale for lane in LANES[:3]]
        after = [accuracy['metrics'][lane][window][key]['learned']['all_boundary'][statistic]*scale for lane in LANES[:3]]
        comparison.append([f'{name}（{unit}）', *(f'{fmt(a)} → {fmt(b)}\n{reduction(a,b)}' for a,b in zip(before,after))])
    return rows, comparison


def main():
    TABLES.mkdir(exist_ok=True)
    timing = load(ROOT / 'timing_provenance.json')['holdout_runs']
    impulse = load(ROOT / 'impulse.json')
    pages = ['# 星形弹性关节误差和耗时', '', '所有误差以同工况 F3 为参考，百分数为相对原粗误差的下降或上升。', '']
    for case, speed in CASES.items():
        accuracy = load(ROOT / f'accuracy_{case}.json')
        report = impulse['cases'][case]
        full = accuracy_rows(accuracy, 'full', PRIMARY, 'rms')
        # Angular impulse is the integral of the recorded transmitted torque.
        full.insert(5, error_row('传递角冲量（mN·m·s）', [1000*report['windows']['full']['metrics'][lane]['cumulative_rms_nm_s'] for lane in LANES]))
        title = f'{speed} rad/s  全程 RMS 误差'
        render(f'{case}_error.png', title, HEADERS, full,
               footer='↓误差下降，↑误差上升。角冲量为传递扭矩的累计时间积分。')
        pages.extend([f'## {speed} rad/s', '', '### 全程 RMS', '', md_table(HEADERS, full), ''])
        for window, name in WINDOWS.items():
            for stat, stat_name in (('rms', 'RMS'), ('peak','峰值')):
                if window == 'full' and stat == 'rms':
                    continue
                rows = accuracy_rows(accuracy, window, PRIMARY[:4], stat)
                render(f'{case}_{window}_{stat}.png', f'{speed} rad/s  {name}运动{stat_name}误差',
                       HEADERS, rows, footer='四路使用同一物理时钟和共有胶体材料节点。↓下降，↑上升。')
                pages.extend([f'### {name}运动{stat_name}', '', md_table(HEADERS, rows), ''])
        times = [['Starter', *(fmt(timing[case]['archived_engine_process_wall_time'][lane]['starter_seconds']) for lane in LANES)],
                 ['Engine', *(fmt(timing[case]['archived_engine_process_wall_time'][lane]['engine_seconds']) for lane in LANES)],
                 ['Starter＋Engine', *(fmt(timing[case]['archived_engine_process_wall_time'][lane]['starter_engine_seconds']) for lane in LANES)],
                 ['常驻 GP 预测', '0.0', '未分档实测', '未分档实测', '0.0'],
                 ['纯计算合计', '待测', '待测', '待测', '待测']]
        headers = ('计算阶段（s）', *HEADERS[1:])
        render(f'{case}_time.png', f'{speed} rad/s  计算耗时', headers, times,
               footer='原始归档墙钟（含历史输出）。纯计算和同口径加速比待测。')
        pages.extend(['### 时间成本', '', md_table(headers, times), ''])

        boundary = load(ROOT / 'boundary' / f'accuracy_{case}.json')
        pages.extend(['### 细边界重建', '', '同工况 F3 全部 1,152 个胶体边界材料节点，Q4 提升与冻结学习残差均作用于各自原生轨迹。', ''])
        rms, delta = boundary_rows(boundary, 'full', 'rms')
        peak, _ = boundary_rows(boundary, 'full', 'peak')
        render(f'{case}_boundary_rms.png', f'{speed} rad/s  细边界全程 RMS 误差', HEADERS, rms,
               widths=(662, 290, 305, 418, 270),
               footer='误差相对 F3。百分数相对同一提升或重建方法的原粗结果。')
        delta_headers = ('边界指标', '原粗 C144', '粗网格＋GP', '粗网格＋GP＋PD')
        render(f'{case}_boundary_change.png', f'{speed} rad/s  Q4 提升 → 学习重建', delta_headers, delta,
               widths=(540, 385, 385, 435),
               footer='箭头百分数为同一原生轨迹经学习重建后相较于 Q4 提升的 RMS 变化。')
        render(f'{case}_boundary_peak.png', f'{speed} rad/s  细边界全程峰值误差', HEADERS, peak,
               widths=(662, 290, 305, 418, 270),
               footer='误差相对 F3。百分数相对同一提升或重建方法的原粗结果。')
        pages.extend(['#### 全程 RMS', '', md_table(HEADERS, rms), '', '#### Q4 → 学习重建', '', md_table(delta_headers, delta),
                      '', '#### 全程峰值', '', md_table(HEADERS, peak), ''])
        for window, label in WINDOWS.items():
            if window == 'full':
                continue
            for stat, stat_label in (('rms','RMS'), ('peak','峰值')):
                rows, _ = boundary_rows(boundary, window, stat)
                pages.extend([f'#### {label}{stat_label}', '', md_table(HEADERS,rows), ''])
    (ROOT / 'tables.md').write_text('\n'.join(pages) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
