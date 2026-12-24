# EJS01 星形弹性关节 — 完整运行档案

Hector 式整体星形弹性关节（NBR80 六瓣胶体），粗 C144（144 Q4、216 胶体节点、433 修正分量），细参考 F3（11,520 Q4、0.25 μs）。本目录补齐两个独立整工况留出档 **4.125 / 5.375 rad/s** 的**四路完整运行档案**（原粗 C144 / 粗+GP / 粗+GP+PD / 细参考 F3），含求解器输入卡、输出日志、收据、计时、误差评分、边界重建与生成脚本。

## 目录结构

```
examples/ejs01_star_joint/
├── README.md
├── run_archive/
│   ├── speed_4p125/、speed_5p375/
│   │   ├── comparison.json, comparison_7_vs_21.json, error_reduction.json, comparison.png
│   │   ├── raw_c144/    EJS01_0000.rad/out, EJS01_0001.rad/out, mesh.npz, receipt.json,
│   │   │                timings.json, pilot_audit.json, speed_pilot.json, starter/engine.log
│   │   ├── F3/          同上（细参考，0.25 μs）
│   │   ├── gp_only/     EJS01_0001.rad/out, mesh.npz, trajectory.npz, receipt.json,
│   │   │                run_config.json, timing.json, feedback_audit.json, starter/engine.log
│   │   ├── gp_pd/       同上
│   │   └── truth_replay/ receipt.json, source.json, pilot_receipt.json, contact_projection.json
│   ├── fit21/           frozen.json, model.json, predictions/{speed_4p125,speed_5p375}/gp_prediction.json
│   ├── retrain21_status.json, retrain21_summary.json
│   └── compact_dataset.json, compact_manifest.json, compact_status.json
├── showcase/
│   ├── README.md, accuracy_speed_4p125.json, accuracy_speed_5p375.json, impulse.json, impulse.py
│   ├── timing_provenance.json, tables.md, render_tables.py
│   └── boundary/        README.md, frozen.json, summary.json, accuracy_speed_*.json,
│                        reconstruction_timing.json, reconstruct_boundary.py, model.npz
└── scripts/             14 个原始生成/训练/评分/计时脚本（run_star.py、fit_fixed_stroke_speed_gp.py、
                         validate_c144_campaign_gp.py、export_peak_speed_compact.py、
                         ejs01_c144_binary_intercept_userwi.c 等）
```

## 权威来源与校验

- 原生运行：`F:/Coarse-to-Fine/EJS01-fixed-stroke-speed-retrain21-20261214-r01/`（GP 两路）、`F:/Coarse-to-Fine/EJS01-fixed-stroke-speed-compact-20261202-r01/`（C144 与 F3）
- 展示/评分/边界重建：`D:/2026Spring/Coarse-to-Fine/output/ejs01_showcase_20261221/`
- 生成脚本：`D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/elastic_joint_reversal_r01/`
- `showcase/timing_provenance.json` 给出四路 `native_receipt` / `engine_finish_log` / `engine_deck` 的权威 SHA-256；4.125 档四路 `receipt.json` 已逐项核对一致。

## 关键口径（勿混用）

- 两档留出峰速 4.125 / 5.375 rad/s，输入峰值转角约 11.2°，停驱观察 19.0 ms，全程 168.6–168.7 ms；C144 1.0 μs，F3 0.25 μs，GP+PD 反馈更新 1.0 μs，两条 GP 共用冻结名义冲量。
- 误差相对同工况 F3；共有 72 个胶体内部材料节点时空向量 RMS，胶体变形位移/速度扣除胶环整体刚体运动；速度使用 F3 的旧半步物理时钟。
- 计时有两套口径：`timing_provenance.json` 中的 `archived_engine_process_wall_time` 是归档 Starter+Engine 墙钟（含文本 CLOAD 解析与 0.9 μs 密集历史 I/O），`historical_development_4p625.pure_timing` 是同口径纯计算；不可把墙钟加速比称成纯计算加速比。
- 第二阶段边界重建（1,152 个 F3 边界节点，144 共有 + 1,008 新增）只改输出算子，不写回接触求解器，与主表共有节点误差基线口径不同、不可直接相减。

## 未纳入内容

- GP 两路 `EJS01_0000.rad`（1.39–2.78 GB，文本施力卡）、`EJS01_0000.out`（1.27–3.19 GB）、`EJS01_0000_0001.rst`（0.86–2.17 GB）、`EJS01T01`（0.97–2.17 GB），以及 F3 5.375 档 `trajectory.npz`（696 MB）——均超 GitHub 单文件 100 MB 上限。
- `fit21/predictions/*/gp/` 下的 `.npy`（231–584 MB）仅保留 `prediction.json` 收据；48 工况大库 `EJS01-angle-speed-compact-20261214-r01`（86 GB）与展示 GIF 亦未入库。
