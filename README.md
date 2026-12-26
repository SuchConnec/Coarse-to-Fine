# Coarse-to-Fine（C2F）粗网格 FEM + 学习修正力研究仓库

本仓库记录一个"粗网格有限元 + 学习修正力"的显式动力学降阶研究：在粗网格 OpenRadioss 求解器的时间推进中，用细网格结果构造的**真实修正力**训练 GP 模型，再把 GP 预测反馈回粗网格，实现粗网格自主闭环推进，并用 PD 稳定化反馈抑制长期漂移。仓库包含修改后的 OpenRadioss 源码、C2F 核心算法、两个代表性算例及复现所需的文档与少量样本数据。

> 本仓库为**研究存档**，不是开箱即用的产品。算例复算需要自行构建求解器；历史轨迹、GP 模型缓存和大规模求解输出不入库，详见 `docs/DATA_INVENTORY.md`。

## 两阶段接触预测论文修订稿（2026-12-25）

[英文稿 PDF](paper/journal_20261225/preview.pdf) · [LaTeX 主文件](paper/journal_20261225/main.tex) · [改动说明与编译方法](paper/journal_20261225/README.md) · [全部 11 张图](paper/journal_20261225/figures.pdf)

本版重写了引言，展开式 (13) 的几何错位项，在附录 C 补充 Q4 几何插值的二阶估计，并统一了黑白图件。四个 TeX 文件与八张矢量算例图均可在修订稿目录中直接查看。

## 两阶段接触预测论文工作稿（2026-12-24）

[英文稿 PDF](paper/arxiv_closeout_20261224/preview.pdf) · [LaTeX 源码包](paper/arxiv_closeout_20261224/preview_source.zip) · [八张结果图](paper/arxiv_closeout_20261224/figures.pdf)

本版共 33 页，含 11 张图和 10 张表，涵盖双圆盘碰撞、机器人触探硅胶、弹性轮越障、星形弹性关节和足垫落地。解压源码包后，在解压目录中用 pdfLaTeX 或 Tectonic 编译 `main.tex`。作者署名和单位待补。

**[作者备答](paper/arxiv_closeout_20261224/reviewer_scope.md)** 单独收录模拟审稿问题、英文拟答和直接数据驱动对照。备答中的 TeX 链接可在同目录解压源码包后查看，部分证据链接依赖原研究工作区。

## 目录结构

```
.
├── README.md                      本文件：项目目标、技术路线、快速上手
├── AGENTS.md                      后续 AI Agent 协作规范
├── handoff.md                     研究进度、技术决策、已知问题
├── REPOSITORY_AUDIT.md            入库审计（文件统计、验证、待确认项）
├── .gitignore
├── paper/
│   ├── main.tex                   2026-12-20 英文稿（自包含，源自 paper/main7.4.tex）
│   ├── arxiv_closeout_20261224/   2026-12-24 英文稿、源码包、结果图和作者备答
│   └── journal_20261225/          2026-12-25 英文修订稿、可编译源码、黑白图件和改动说明
├── OPENRADIOSS_SOURCE.json        上游版本与本次修改/新增文件清单
├── provenance/
│   ├── OPENRADIOSS_PATCH.diff     5 个修改文件的完整 diff
│   └── CURATED_FILE_LIST.txt      入库源码文件清单（9,618 项）
├── FEM/
│   ├── Fortran/
│   │   ├── OpenRadioss/           修改后的 OpenRadioss 完整源码（AGPL-3.0）+ extlib v75 依赖库
│   │   └── force_correction_pipeline/
│   │       ├── *.py               粗细网格自由度映射、真实修正力生成、误差对比
│   │       └── force_correction_workflow.md   修正力框架说明
├── c2f/
│   ├── learning/                  GP 训练/推理、自主闭环、全场恢复的代码版本
│   │   ├── body_gp_inputs_v42_r1/code/
│   │   ├── anchored_secant_gp_v106/code/
│   │   ├── autonomous_residual_gp_v101/code/ + recover.py
│   │   ├── autonomous_objective_gp_v100/code/
│   │   ├── boundary_gp_v57/code/
│   │   └── CURRENT_BASELINE.json
│   ├── deployment/                数据生成/批处理流水线源码（无运行时二进制）
│   │   ├── code/  frozen_sources/  config/  vendor/
│   │   └── manifest.json  launch.sh  report.sh  README_启动与存储.md
│   └── feedback/w01/              W01 的 GP 反馈、PD 稳定化、自主闭环源码
├── examples/
│   ├── radioss/w01_preload_v02/   W01 弹性轮越障：粗网格模型 + 结果节选
│   ├── palp01/                    PALP01 偏心触探：11 帧样本 + 读取器
│   ├── ejs01_star_joint/          EJS01 星形弹性关节：4.125/5.375 rad/s 留出四路完整运行档案
│   └── padthr_c52_holdout/        PADTHR 双胶垫落地：18.25°/19.75° 留出、10 档训练时程、
│                                  100 μs 力平衡、58–74 ms 几何诊断、接触卡与生成脚本
└── docs/
    ├── DEPENDENCIES.md            依赖与版本说明
    ├── REPRODUCTION.md            算例复现说明
    ├── DATA_INVENTORY.md          数据清单与来源
    ├── OPENRADIOSS_MODIFICATIONS.md  OpenRadioss 修改说明
    └── source_notes/              方法框架的原始研究笔记
```

## 技术路线

1. **粗细网格配对**：同一物理算例建立细网格与粗网格模型（见 `examples/` 与 `FEM/Fortran/force_correction_pipeline/`）。
2. **自由度映射**：`build_fine_to_coarse_map.py` 按 Q4 形函数建立细→粗节点映射；`extract_coarse_time_grid.py` 以粗网格物理时间为主时间轴。
3. **真实修正力生成**：细网格结果按物理时间插值到粗时间轴，再空间插值到粗节点；粗网格重算总节点力，与目标的差即为修正力（`make_correction_force.py`、`make_target_kinematics.py`）。
4. **GP 训练与推理**：以粗网格状态为输入训练 GP 预测修正力（`c2f/learning/` 各版本 `code/`）。
5. **粗网格自主闭环**：把 GP 预测反馈回粗网格，见 `c2f/learning/autonomous_*_gp_v1xx/` 与 `c2f/feedback/w01/`。
6. **PD 稳定化反馈**：`c2f/feedback/w01/force_cadence.hpp`、`contact_stability_bound.cpp` 等。
7. **全场响应恢复**：`c2f/learning/autonomous_residual_gp_v101/recover.py` 与 `docs/source_notes/full_field_increment_20261218.md`。
8. **误差评价**：`compare_corrected_to_target.py`、`c2f/deployment/code/replay_audit.py`、`acceptance.py`。

## 环境配置

- **求解器**：Linux x86-64，CMake + Fortran/C++ 编译器，构建见 `FEM/Fortran/OpenRadioss/INSTALL.md` 与 `HOWTO.md`。外部库 **extlib v75 已随仓库提供**（`FEM/Fortran/OpenRadioss/extlib/`，144 MB），版本匹配时构建脚本跳过联网下载。
- **Python**：3.9+，依赖 `numpy`、`scipy`、`joblib`、`psutil`、`matplotlib`、`Pillow`、`threadpoolctl`；详见 `docs/DEPENDENCIES.md`。
- **许可**：OpenRadioss 部分为 **AGPL-3.0**（见 `FEM/Fortran/OpenRadioss/LICENSE.md`、`COPYRIGHT.md`）；第三方依赖再分发要求见 `docs/DEPENDENCIES.md`。入库前请项目负责人确认 AGPL 合规。

## 快速上手

```sh
# 1) 校验入库数据与上游源码改动完整性
cd examples/radioss/w01_preload_v02 && sha256sum -c SHA256SUMS
cd ../../../ && python examples/palp01/read_sample.py     # 读取 PALP01 样本

# 2) 构建 OpenRadioss（extlib v75 已随仓库提供；需 gfortran ≥ 11）
cd FEM/Fortran/OpenRadioss && cmake -B build && cmake --build build -j

# 3) 复算 W01：见 examples/radioss/w01_preload_v02/README.md
#    修正力数据流：见 FEM/Fortran/force_correction_pipeline/force_correction_workflow.md
#    完整复现步骤：见 docs/REPRODUCTION.md
```

## 说明与边界

- 本仓库**不含**全量历史轨迹、GP 模型缓存、大规模求解输出、求解器二进制；但**包含** extlib v75 依赖库（构建必需，已授权纳入）。清单见 `docs/DATA_INVENTORY.md`。
- 部分历史脚本含绝对路径（`D:/2026Spring/...`、`/mnt/f/...`），为保留原始程序逻辑未改写；复现时需按 `docs/REPRODUCTION.md` 调整，详见 `handoff.md` 与 `REPOSITORY_AUDIT.md`。
- 本仓库**未引入 Git LFS**。

## 上游与致谢

OpenRadioss：https://github.com/OpenRadioss/OpenRadioss ，上游 commit `2a24677398e934e5cd38b5fde1e6c9c37ac1d07a`。本地修改与新增文件见 `OPENRADIOSS_SOURCE.json` 与 `provenance/OPENRADIOSS_PATCH.diff`。
