# 数据清单与来源说明

## 入库原则

- 只入库**代表性样本、结果节选与来源指纹**，支持核查与趋势复现。
- 不入库全量历史轨迹、全部 GP 模型缓存、大规模求解输出、求解器二进制、训练全集。
- 每个样本带 `README.md` 与校验信息（`SHA256SUMS` / `manifest.json`），可核对来源。

## 已入库数据

| 位置 | 内容 | 体量 | 来源 | 校验 |
|---|---|---|---|---|
| `examples/palp01/sample.npz` | PALP01 偏心触探 11 帧样本（细/粗节点坐标、位移、速度、质量、反力、修正冲量） | 1.49 MiB | `palpation_deep_20261215_r01/x3500_a5000`，训练样本 | `manifest.json` 中 `sample_sha256` = `a50eb51e4a14d24213236537d3f5423891d4d486cd6ca22f3396c9702ccaaa5a` |
| `examples/palp01/read_sample.py` | 样本读取与校验器 | 2.9 KiB | 项目自有 | 随样本 |
| `examples/radioss/w01_preload_v02/CONTACT_0000.rad`、`CONTACT_0001.rad` | W01 Starter/Engine 输入（2023 格式） | 70 KiB | `FEM/v016_learning/wheel_obstacle_w01/preload_v02/C_full_01` | `SHA256SUMS` |
| `examples/radioss/w01_preload_v02/otto_gpts.dat`、`.on` | GPTS 接触数据与空白启用文件 | 263 KiB | 同上 | `SHA256SUMS` |
| `examples/radioss/w01_preload_v02/panel_observer.dat` | 观测接口节点/单元编号 | 8.5 KiB | 同上 | `SHA256SUMS` |
| `examples/radioss/w01_preload_v02/geometry.json`、`metrics.json` | 网格/时间/模型参数；结果统计节选 | 17 KiB | 同上，去掉机器路径与计时 | `SHA256SUMS` |
| `examples/radioss/w01_preload_v02/contact_samples.csv` | 接触力历史每 2,000 步抽样，261 行 | 23 KiB | 原始 `otto_gpts_history.csv`（520,001 行） | `SHA256SUMS` |
| `provenance/OPENRADIOSS_PATCH.diff` | OpenRadioss 5 个修改文件的完整 diff | 755 行 | 上游源码 `git diff` | 见 `OPENRADIOSS_SOURCE.json` |
| `FEM/Fortran/OpenRadioss/extlib/` | extlib v75 构建依赖库（含 14 份许可证与版本标记） | 144 MB / 3,353 文件 | 原项目历史副本 `FEM/Fortran/OpenRadioss/extlib/`，2026-12-19 经授权纳入 | 6 个关键库 SHA-256 与原始副本一致 |
| `docs/evidence/`（9 文件） | 证据链判定所需对照数据 | 725 KB | `tmp/`、`output/`，初次审计按历史数据排除，判定需要而补入 | 只读复制，数值未改 |

PALP01 样本的来源指纹（原始 `native.npz`、`label.npz`、receipt 等）记录在 `examples/palp01/manifest.json` 的 `sources_sha256` 字段。W01 全部 8 个数据文件已通过 `sha256sum -c SHA256SUMS` 验证。

## 未入库数据（保留在原项目目录）

| 类别 | 位置（原目录） | 原因 |
|---|---|---|
| 全量历史轨迹 | `tmp/`、`output/`、`w01_feedback_v01/runs/`、`F:/Coarse-to-Fine/*` 各算例 | 体积巨大（GB–TB 级），非复现必需 |
| GP 模型缓存 | `FEM/v016_learning/*/models/`、`*.joblib` | 训练产物，可由代码与数据重建 |
| 大规模求解输出 | `*.rad` 运行目录、`[0-9][0-9][0-9][0-9]/`、`*.h3d`、`*.abf`、`*.sta` | 体积大 |
| 完整训练数据集 | `FEM/v016_dataset/*`、`repaired_contact_batch_v15x/production` | 需单独授权与版本管理 |
| 求解器二进制 | `exec/*`、`cbuild_*`、`runtime/bin/` | 构建产物 |
| `extlib.zip` 压缩包 | 原项目 `extlib.zip`（45.9 MB） | 内容已解压纳入 `extlib/`，压缩包重复，不重复入库 |
| COMAN / LUG01 / EJS01 / PADTHR 等算例数据 | `F:/Coarse-to-Fine/COMAN-*`、`FEM/v016_learning/*` | 未作为代表性算例入库 |
| 原始文档备份 | `FEM/handoff.md.backup_*`、`*.bak_*` | 历史版本，仅保留当前 handoff 快照 |

## 数据说明

- PALP01 样本时间间距不均，帧 0–1 与 500–501 用于相邻帧校验；修正冲量区间不可由相邻样本时间差替代。
- W01 的 `metrics.json` 峰值取自 520,001 行原生时刻记录，降采样 CSV 会漏掉短时峰值。
- 所有索引从 0 开始；向量分量按 x、y，y 轴向上。
