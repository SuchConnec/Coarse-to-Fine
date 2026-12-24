"""Summarize the in-memory predictions recorded in results.json."""
from pathlib import Path
import json

here = Path(__file__).resolve().parent
d = json.loads((here/"results.json").read_bytes())
def put(t=""):
    lines.append(t)
names = {"raw":"原粗 C52", "linear":"直接线性", "gp":"直接 GP",
         "linear_aligned":"事件对齐线性", "gp_aligned":"事件对齐 GP",
         "nominal":"仅 GP 补力推进", "reference_pd":"GP 补力＋PD 推进"}
lines = []
put("# 双足垫落地的直接预测对照")
put()
put("这次比较使用两个已完成评分的留出角和原有 10 个训练角。沿用冻结模型和训练数据，未使用新留出。")
put()
put("## 主要结果")
put()
for case in d["queries"].values():
    whole=case['scores']['whole']
    shared=case['scores']['shared_support']
    vel=lambda path: whole[path]['local_v_mm_s']
    put(f"- {case['angle_deg']:.2f}° 时，直接 GP 的全程局部速度 RMS 误差为 {vel('gp'):.1f} mm/s，接触事件对齐后降至 {vel('gp_aligned'):.1f} mm/s。用这条对齐参考做补力与反馈推进，误差为 {vel('reference_pd'):.1f} mm/s。共同承载窗内，对齐 GP、补力与反馈推进的前掌反力 RMS 误差分别为 {shared['gp_aligned']['forefoot_fy_n']:.1f} N、{shared['reference_pd']['forefoot_fy_n']:.1f} N。")
put()
put("两档的主要运动精度收益来自事件对齐。粗网格推进略微改善了全程局部速度，但在共同承载窗内，该项误差均略高于直接输出对齐 GP 参考。给定足板落地工况，只需这几条曲线时，直接预测的计算成本更低。两档都位于训练范围内，尚未检验改变外载、地形或接触顺序的情形。")
put()
put("## 评分方法")
put()
put("训练角为 "+ "、".join(f"{s['angle_deg']:.2f}°" for s in d["training"]) + "。18.25° 和 19.75° 分别作为整角度留出，19.00° 开发档未加入训练。每档时长 74.0 ms。")
put()
put("1. 直接线性在相邻两档间按倾角插值。直接 GP 沿用冻结模型的十档 Matérn 3/2 核，仿射趋势，长度尺度 0.15°，对角正则项 10⁻⁶。两者在相同物理时刻分别预测相对足板的局部运动、全局运动和两垫累计冲量。")
put("2. 事件对齐版先用相同的角度权重预测后跟接触和首次离开、前掌初触以及共同承载起止时刻，再用 PCHIP 将目标时间映到训练时间。位移沿训练曲线作三次 Hermite 插值，速度用链式法则。累计冲量在映射时刻作线性插值。线性版仅用相邻两档，GP 版用全部十档。")
put("3. 直接法预测反力需要训练细解的接触冲量历史。粗网格推进的反力取求解器原生接触积分，额外修正力和 PD 力单独计。两类方法的输出约束不同。直接法没有接受原生物理检查，且局部与全局量分别插值。")
put("4. 每档 F16 细网格有 26,624 个单元。C52 每步 0.4 μs，名义力每 2.0 μs 更新，PD 反馈间隔 0.8 μs。56 个共有自由点每 20 μs 比较一次，速度先按原生旧半步时间插值。每帧求节点二维误差均方，再做时间梯形积分、归一化和开方。前后垫竖向反力由每 100 μs 的冲量增量除以时长，表列分箱均值与 F16 之差的 RMS。评分窗仅由留出 F16 确定，训练和推理不读留出事件。表内按一位小数显示，0.0 可能含绝对值小于 0.05 的非零误差。")
put()
for case in d["queries"].values():
    put(f"## {case['angle_deg']:.2f}° 整档留出")
    put()
    for win, title in [("whole","全程"),("front_touch","前掌初触"),("shared_support","共同承载")]:
        left,right=case["windows_s"][win]
        put(f"### {title} {1000*left:.1f}–{1000*right:.1f} ms")
        put()
        put("| 方法 | 局部位移 μm | 局部速度 mm/s | 后跟反力 N | 前掌反力 N | 全局位移 μm | 全局速度 mm/s |")
        put("|---|---:|---:|---:|---:|---:|---:|")
        for key,name in names.items():
            rec=case["scores"][win][key]
            vals=[rec[m] for m in ("local_q_um","local_v_mm_s","heel_fy_n","forefoot_fy_n","global_q_um","global_v_mm_s")]
            put("| "+name+" | "+" | ".join(f"{v:.1f}" for v in vals)+" |")
        put()
    dif=case["verification"]["max_absolute_difference_SI"]
    put(f"事件对齐 GP 的局部位移、速度与原封存 GP 参考预测的最大绝对差分别为 {dif['local_q']:.2e} m 和 {dif['local_v']:.2e} m/s。")
    force=case["min_predicted_vertical_force_N"]["gp_aligned"]
    put(f"事件对齐 GP 的后跟、前掌最小预测竖向力分别为 {force[0]:.3f}、{force[1]:.3f} N。未做非负截断。")
    put()
    for key,checks in case["native_audits"].items():
        if not checks["passed"]:
            fields={"energy_residual_below_2pct":"能量残差小于 2%","fore_node_gap_above_minus_5um":"前掌节点间隙大于 −5 μm"}
            put(f"{names[key]} 未满足以下物理条件，包括" + "、".join(fields.get(t,t) for t in checks["failed_checks"]) + "。")
    put()
put("## 单次预测计时")
put()
put("单线程，已加载训练数组及样条系数，预热两次后测量 11 次，轮换运行顺序。每档输出 3,701 帧的局部和全局位移、速度、两垫累计冲量及 740 个分箱的竖向力，含权重计算和所需的事件映射，不含读取、预处理、写出和评分。表中为中位数和最小至最大值。")
put()
put("| 方法 | 18.25° 耗时 ms | 19.75° 耗时 ms |")
put("|---|---:|---:|")
for key in d["methods"]:
    row=[d["resident_prediction"][i][key] for i in ("a18p25","a19p75")]
    put("| "+names[key]+" | "+" | ".join(f"{c['median_s']*1000:.1f}（{c['min_s']*1000:.1f}–{c['max_s']*1000:.1f}）" for c in row)+" |")
put()
put("19.75° 的粗网格计时取自此前独立的单线程两轮实验，纯积分运行于 WSL ext4，共 185,000 步，不含密集历史写出。GP 常驻预测在 Windows 单线程运行。下表中位数来自同轮合计。两类方法输出内容和计时批次不同，不据此报告严格的端到端加速比。")
put()
put("| 方法 | 常驻 GP 预测 s | 纯积分 s | 合计 s |")
put("|---|---:|---:|---:|")
for name,details in d["historical_native_timing_19p75"].items():
    m=details["measurements"]
    put("| "+names[name]+" | "+" | ".join(f"{m[k]['median']:.3f}" for k in ("prediction_s","integration_s","pure_compute_s"))+" |")
put()
put("18.25° 无同口径纯积分时间。两档 F16 只有含输出的历史 Engine 墙钟。")
put()
put("## 核对与来源")
put()
put("本次使用既有轨迹，没有新增求解。逐份核对了 10 个训练角和 2 个留出角的 F16 历史 SHA-256，复算了训练接触事件、两档 GP 预测参考和留出评分窗。三路粗网格误差取自原评分记录，未重跑原生推进。")
put()
for source in [d["frozen_model"],*[s["native_scores"] for s in d["queries"].values()],d["historical_source"]]:
    put("- `"+source.replace("\\","/")+"`")
put()
put("同目录的 results.json 包含未取整误差、权重、计时样本、源文件路径和校验值。使用 Python 3.10 依次运行 pad_compare.py 和 summary.py 可复核。")
(here/"README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
