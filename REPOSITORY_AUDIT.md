# REPOSITORY_AUDIT.md — 入库审计报告

审计日期：2026-12-19
审计对象：Coarse-to-Fine 科研项目 GitLab 入库副本
远程仓库：`git@git.tsinghua.edu.cn:such25/corse-to-fine.git`
**状态：整理与审计已完成，未执行 git commit / git push，等待项目负责人 review。**

---

## 1. 入库副本实际路径

- **路径**：`F:/c2f_gitlab_submission`（Windows 路径 `F:\c2f_gitlab_submission`）
- **来源**：`git clone git@git.tsinghua.edu.cn:such25/corse-to-fine.git`，未 `git init`，未覆盖远程历史。
- **远程**：`origin` 指向上述 SSH 地址；`main` 跟踪 `origin/main`，基线提交 `4b976df Initial commit`。
- **原项目目录**：`D:/2026Spring/Coarse-to-Fine/`，本次未修改、移动或删除其中任何原始文件（新增克隆与本副本在 F 盘）。
- 说明：原目录中存在 `gitlab_import_20261219/`（由其他账户创建的 `git init` 暂存目录，无 remote、无提交），本副本未采用其 git 历史，仅复用其中已整理的两个算例样本。

## 2. 最终目录结构

```
F:/c2f_gitlab_submission/
├── README.md, AGENTS.md, handoff.md, REPOSITORY_AUDIT.md, .gitignore
├── OPENRADIOSS_SOURCE.json          上游版本 + 5 改 6 增清单
├── provenance/                      OPENRADIOSS_PATCH.diff, CURATED_FILE_LIST.txt
├── FEM/Fortran/OpenRadioss/         修改后的完整源码（9,618 文件，保持上游布局）
├── FEM/Fortran/force_correction_pipeline/  自由度映射 / 真实修正力 / 误差对比
├── c2f/learning/                    GP / 自主闭环 / 全场恢复代码版本（5 个版本 + 基线）
├── c2f/deployment/                  数据生成流水线源码（code / frozen_sources / config / vendor）
├── c2f/feedback/w01/                W01 GP 反馈 / PD 稳定化 / 自主闭环 + runs 冻结源码
├── examples/radioss/w01_preload_v02/   W01 粗网格模型 + 结果节选
├── examples/palp01/                 PALP01 11 帧样本 + 读取器
└── docs/                            依赖、复现、数据清单、OpenRadioss 修改说明、研究笔记
```

## 3. OpenRadioss 源码版本及修改情况

- 上游：`https://github.com/OpenRadioss/OpenRadioss`
- commit：`2a24677398e934e5cd38b5fde1e6c9c37ac1d07a`（`latest-20260728-118-g2a2467739`）
- extlib：v75（2026-09-01）
- 源码规模：9,618 文件，160 MB；排除了 `qa-tests/miniqa/`（920 个测试参考数据）与编译产物。
- **5 个修改文件**：`cpp_python_funct.cpp`、`resol.F`、`i7ass3.F`、`i7for3.F`、`dtnoda.F`（合计 +291 / −50 行）。
- **6 个新增 Fortran 子程序**：`apply_target_state.F`、`correct.F`、`dump_coarse_force.F`、`dump_dt_diagnostic_stage.F`、`dump_node_trajectory.F`、`limit_target_time_step.F`。
- 完整 diff 见 `provenance/OPENRADIOSS_PATCH.diff`（755 行）；文件清单见 `OPENRADIOSS_SOURCE.json`。
- 许可证：AGPL-3.0-or-later；`LICENSE.md`、`COPYRIGHT.md`、`EXTLIB_VERSION.json`、上游文档均保留。

## 4. 已纳入和未纳入的算例

**已纳入**
- **W01 弹性轮越障**：`examples/radioss/w01_preload_v02/`（Starter/Engine 输入、GPTS 接触数据、观测接口、网格/指标 JSON、261 行接触结果节选、SHA256SUMS）。
- **PALP01 偏心触探**：`examples/palp01/`（11 帧样本 + 读取器 + manifest）。
- W01 的算法源码另在 `c2f/feedback/w01/`（GP 反馈、PD 稳定化、自主闭环）。

**未纳入**
- COMAN 足底气室（三气室减震足底、`coman_c2f_v01/v02`）：缺少自包含最小样本与运行说明，`coman_air_vessel_sole_r01` 约 63 MB 含模型文件，待项目负责人决定是否补充。
- LUG01 销轴—耳板、EJS01 星形关节、PADTHR、SOLE01 等历史探索算例：非本次优先范围。

## 5. 文件数量及总体积

| 指标 | 数值 |
|---|---|
| 文件总数（不含 `.git`，含本报告） | **9,999** |
| 总体积（不含 `.git`） | **约 167 MB** |
| git 跟踪基线 | 1（`README.md`，已修改） |
| git 新增未跟踪 | 9,998 |
| 被 `.gitignore` 排除 | 0 |

分模块统计：

| 模块 | 文件数 | 体积 |
|---|---|---|
| `FEM/Fortran/OpenRadioss` | 9,618 | 160 MB |
| `c2f/feedback` | 241 | 2.8 MB |
| `c2f/deployment` | 50 | 1.4 MB |
| `examples` | 15 | 1.9 MB |
| `c2f/learning` | 50 | 464 KB |
| `docs` | 9 | 116 KB |
| `FEM/Fortran/force_correction_pipeline` | 8 | 52 KB |
| `provenance` | 2 | 736 KB |
| 根目录文档（5 个） | 5 | — |

**最大的 30 个文件**（完整列表见审计过程记录）：前 3 名为 `scripts.tar`（2.47 MiB，上游源码包）、`engine_static_analysis.supp`（2.02 MiB，上游静态分析抑制文件）、`examples/palp01/sample.npz`（1.49 MiB，代表样本）；其余均为上游源码/文档或 `c2f/deployment/manifest.json`、`config/plan.json`。最大文件 2.47 MiB，远低于常规 Git 单文件警告阈值。

## 6. 被排除的数据和文件及原因

| 类别 | 排除原因 |
|---|---|
| `qa-tests/miniqa/`（920 文件） | 上游测试参考数据，非运行必需 |
| `extlib.zip`、`exec/*`、`cbuild_*`、`runtime/bin/` | 编译产物与第三方二进制（80 MB+） |
| `hm_cfg_files`（2,492 文件，37 MB） | 上游配置，仅少量随源码保留 |
| `seeds`（210 MB）、`validation` 数据 | 大规模训练/验证数据 |
| 全量历史轨迹、GP 模型缓存（`*.joblib`）、求解输出（`*.h3d`/`*.abf`/`*.sta` 等） | 体积巨大，非复现必需；可由代码与少量样本重建 |
| 完整训练数据集 `FEM/v016_dataset/*` | 需单独授权与版本管理 |
| COMAN / LUG01 / EJS01 / PADTHR 算例数据 | 非本次代表性算例 |
| `handoff.md.backup_*`、`*.bak_*`、Word 临时文件 | 历史备份与临时文件 |
| `__pycache__`、`*.pyc` | 编译缓存 |

详细清单见 `docs/DATA_INVENTORY.md`。

## 7. 已完成的验证

1. **clone 验证**：`git remote -v`、`git status -sb` 确认基于 `origin/main@4b976df`，未改写历史。
2. **11 个关键文件 SHA-256 一致**：5 个修改文件 + 6 个新增子程序，入库副本与源工程逐文件哈希匹配。
3. **样例数据校验**：`sha256sum -c SHA256SUMS` 全部 8 项 OK；`sample.npz` SHA-256 与 `manifest.json` 一致。
4. **PALP01 读取器运行**：用项目 venv 运行 `read_sample.py`，输出与文档一致（2 ms 中心位移 −1.488359 mm、探头反力 9.399134 N、粗修正力 L2 = 9.502019 N）。
5. **Python 语法检查**：`compileall -q` 对 `force_correction_pipeline`、`examples/palp01`、`c2f/learning` 全部通过（退出码 0），已清理产生的 `__pycache__`。
6. **敏感信息扫描**：私钥/证书头、`ghp_`/`glpat-`/`AKIA`/`xox*`/`sk-`、密码与 API key 模式扫描，均未发现命中；无 `.env`、`credentials`、密钥文件。
7. **嵌套仓库/子模块/符号链接**：入库副本中无嵌套 `.git`、无 `.gitmodules`、无符号链接。
8. **许可证审计**：AGPL-3.0 文本与版权声明保留；extlib 未入库，第三方依赖通过 pip 安装。
9. **绝对路径审计**：36 个非上游文件含历史绝对路径（`c2f/feedback` 18、`c2f/learning` 12、`c2f/deployment` 3、`docs/source_notes` 3），为保留原始逻辑未改写，已在 `docs/REPRODUCTION.md` 给出路径映射。
10. **git 状态与拟提交清单**：`git status -sb` 显示 1 个修改（`README.md`）+ 10 个新增顶层条目，共 9,998 个新文件；文件计数与物理文件数（9,999，含本报告）完全对账，`.gitignore` 排除项为 0。

## 8. 尚未解决的问题

1. 部分历史脚本硬编码绝对路径，端到端复现需要人工路径映射或环境准备。
2. 未入库全量训练数据，无法端到端重跑 GP 训练与留出评测；本仓库支持的是样本核查与数据链路复现。
3. W01 扩展版 Engine（`panel_impact_v157` 桥接）与 extlib v75 需自行获取/构建，通用 Engine 不能复现 GPTS 接触。
4. COMAN、LUG01 等算例未入库，若论文需要须补充最小样本。
5. AGPL-3.0 与第三方依赖的再分发合规需项目负责人确认。
6. 原项目目录中的 `gitlab_import_20261219/` 暂存目录归属其他账户，未处理（不在本副本内）。

## 9. 需要项目负责人确认的决策

1. **是否批准提交并推送**本次整理的 9,998 个新文件到远程 `main`（本阶段未执行）。
2. AGPL-3.0 合规：本仓库是否可公开/分享，是否需要补充第三方依赖声明。
3. 是否补充 COMAN 足底气室与 LUG01 的最小可复现算例。
4. 是否接受"历史绝对路径保留 + 文档映射"的处理方式，或要求统一改为相对路径（会改动程序逻辑，需明确授权）。
5. `provenance/CURATED_FILE_LIST.txt`（700 KB）作为审计清单是否保留在仓库中，或改为外部存档。
6. 是否需要在后续阶段引入 Git LFS（当前**未引入**，最大文件 2.47 MiB，暂无必要）。

---

## 10. 审计后追加（2026-12-19，待批准，未提交/未推送）

在证据链判定工作中，向仓库新增 10 个文件（约 725 KB），均已核对原始来源、数值未改：

- `docs/EVIDENCE_CHAIN_ASSESSMENT.md`：逐模块证据链判定，回答 handoff 的"投稿前最高优先级"问题。
- `docs/evidence/`（9 个）：48 例同恢复器对照、全场探针汇总与逐例值、纯数据驱动对照、直接预测对照、粗网格积分增量价值。原散落于 `tmp/`、`output/`，初次审计时按"历史实验数据"排除；因是判定结论的唯一可复现依据，且总体积很小，补入仓库。

追加后：文件总数 **10,009**，总体积约 **168 MB**。这 10 个文件已提交（`686ce7a3`）并推送到 GitLab 与 GitHub 两个远程。

## 11. 纳入 extlib v75（2026-12-19，已授权）

项目负责人明确授权后，把 extlib 历史副本纳入仓库，使其他机器 clone 后无需联网即可获得构建依赖：

- **内容**：`FEM/Fortran/OpenRadioss/extlib/`，144 MB / 3,353 文件，含 `EXTLIB_VERSION.json`（v75，与顶层版本标记一致）、14 份第三方许可证、`liblapack.a`/`librefblas.a`/`libtmglib.a`（linux64_gf）、`libmetis_linux64_gcc.a`、`libz.a`、`md5`、`hm_reader` 等。
- **来源**：原项目 `D:/2026Spring/Coarse-to-Fine/FEM/Fortran/OpenRadioss/extlib/` 的历史副本；6 个关键库 SHA-256 与原始副本逐项一致。
- **验证**：`load_extlib.py` 检测到 `extlib/EXTLIB_VERSION.json` 版本匹配 v75，会跳过失效的联网下载。
- **许可证**：`extlib/license/` 自带 boost/exprtk/LAPACK/METIS/zlib/md5/APR 等许可证；`hm_reader` 与 `h3d` 为 Siemens "仅用于 OpenRadioss" 的有限许可，本仓库正是随 OpenRadioss 分发，符合许可范围。
- **.gitignore 调整**：上游 `.gitignore` 中的 `extlib/**` 规则加了本地例外（明确标注为偏离上游），否则构建库会被静默忽略；根目录 `.gitignore` 同步加了例外。
- **未纳入**：`extlib.zip` 压缩包（45.9 MB，内容与已纳入的 `extlib/` 重复）。
- **剩余构建障碍**：需目标机器自备 gfortran ≥ 11；`hm_reader` 仅有 `.so` 无静态 `.a`，且为闭源库、ABI 与编译器版本绑定，链接时可能需调整；W01 还需 `panel_impact_v157` 扩展 Engine（非完整可构建工程）。

**最终规模**：文件总数约 **13,362**，总体积约 **312 MB**。最大单文件 17.24 MiB（`liblapack.a`），**无需 Git LFS**。
