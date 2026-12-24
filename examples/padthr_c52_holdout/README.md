# PADTHR C52/F16 整角度留出原始时程（18.25° / 19.75°）

原版 PADTHR 双足垫落地算例的两个整角度留出工况的**原始分区时程数据**，补足此前只有汇总表（`scoring/results.json`）的问题。两档均为 74.0 ms，冻结于 2026-11-29；训练角为 18.00°、18.30°、18.50°、18.75°、18.95°、19.20°、19.45°、19.70°、19.85°、20.00°，留出档不参与任何训练或模型选择。

## 文件说明

### 原始数据（`data/a18p25/`、`data/a19p75/`）

| 文件 | 大小 | 内容 |
|---|---|---|
| `prediction.npz` | 64.5 MiB | GP 预测的**跟/掌接触冲量与力** + **足板位姿**：`impulse_Ns_or_Nms` 与 `force_N_or_Nm` 为 (37000, 115)，100 μs 间隔的 115 个接触自由度；`local_q`/`local_v` 为 (3701, 56, 2)，20 μs 间隔的 56 个共有自由点局部位移/速度；另含 `time_s`、`interval_start_s`、`durations_s`、`event_times_s`、`event_names`、`node_ids`、`force_node_ids`、`dof`、`training_angles_deg`、`force_kriging_weights`、`reference_kriging_weights` |
| `nominal_bins.f64` | 32.5 MiB | **实加补力**：37,000 × 115 个 float64（`<f8`），即 C52 原生回放中每个 2 μs 名义力区间实际施加的修正力/力偶，与 `prediction_lock.json` 中的 `nominal_sha256` 一致 |
| `prediction_lock.json` | 0.9 KiB | 冻结锁定：角度、训练角、`uses_holdout_fine: false`、上述两个文件的 SHA-256、模型回执 SHA-256 |
| `final_score.json` | 10.7 KiB | 细解评分结果 |
| `rollout_receipt.json` | 0.6 KiB | 粗网格推进回执 |

### 训练时程（`training/`）

`padthr-c52-compact-labels-v1` 的 10 档 TRAIN（18.00°–20.00°，229 MB）：每档 `labels.npz`（真修正力 `[37000,115]` + 细参考/原粗局部 `[3701,56,2]`）、`geometry.npz`、`metadata.json`、`target_receipt.json`、`case_score.json`，附 `dataset.json` 与 `layout.npz`。详见 `training/README.md`。

### 模型与评分

- `model/`：`dataset_frozen.json`、`model_receipt.json`、`whole_angle_loo.json`
- `scoring/`：`pad_compare.py`、`summary.py`、`results.json`、`README.md`（直接预测对照的评分脚本与汇总表）
- `scoring/e19p75_20261217/`：`score.py`、`fit.py`、`native.py`、`present.py`、`parity.py`、`media.py`（19.75° 专项评分/校核脚本）
- `f16_force_balance_tilt18/`：`forces_100us.csv`（271 KiB，18° F16 反馈下 100 μs 分箱的名义/ PD 跟掌力与细解原生力对照）、`force_balance.json`

### 100 μs 分区竖向力平衡（`force_balance/`）

与 18° 同格式的另外两幅 `forces_100us.csv`（33 列、740 个 100 μs 分箱），覆盖 **18.25° 与 19.75°** 的四条分支：`fine`（F16 细解 26,624 单元）、`raw`（原粗 52 单元）、`nominal`（仅补力 52 单元）、`pd`（PD 思路 52 单元）的**后跟与前掌原生竖向力**，以及名义/PD 施加补力、亏损量与力平衡残差。详见 `force_balance/README.md`。

### 58–74 ms 几何与接触诊断（`geometry_58_74ms/`）

两个留出角的 **F16 细解**与 **GP 补力 + PD（reference_pd）** 在 58–74 ms、20 μs/帧（801 帧）的前掌候选节点全局坐标/速度、足板位姿、间隙/压入量/激活掩码、逐节点施加 PD 反馈力与界面接触力；另附对应的 `audit.json`、`PADTHR_0000.out`、`PADTHR_0001.out`、`threshold_pd.cfg`、原始 `threshold_autonomous_gp_userwi.c` 及编译运行说明。详见 `geometry_58_74ms/README.md`。

### C52/F16 接触卡与生成脚本（`contact_cards/`、`scripts/`）

- `contact_cards/`：`a18p25/` 与 `a19p75/` 下 C52（52 单元）与 F16（26,624 单元）的 `PADTHR_0000.rad`（含 `/INTER/TYPE24/2`）、`PADTHR_0001.rad`、`model.npz`；`scripts/generate_contact_card.py` 已验证可逐字节复现四份 Starter 卡。
- `scripts/`：`export_forces_100us.py`（自包含 CSV 导出）、`generate_contact_card.py`（自包含接触卡生成）及 13 个原始生成链脚本（`threshold.py`、`run.py`、`threshold_active_mesh.py` 等）。详见 `scripts/README.md`。

## 校验

四个大文件的 SHA-256 与 `prediction_lock.json` 中的冻结值完全一致：

| 文件 | SHA-256 |
|---|---|
| `a18p25/prediction.npz` | `b829b9c0c9bf1f7390026f30600be75150dd3a78bd45b726f694f88831359a1e` |
| `a18p25/nominal_bins.f64` | `3d7a5851d41bc66311f0263cd9ce89e9465606da5708ea1e042135e2207d834f` |
| `a19p75/prediction.npz` | `013a90bed7584c7a4cdcf58cfa38c0f4d45e60e458b05dd72b38e4bfaf34a90e` |
| `a19p75/nominal_bins.f64` | `7ec251dedf4053b8cee2cddb46006858c5840e67138998926cd203eb8b5321f1` |

## 来源与未纳入内容

- 来源：`F:/Coarse-to-Fine/PADTHR-C2F/c52_gp_angle_holdout_20261129_r01/`（原始冻结运行）、`D:/2026Spring/Coarse-to-Fine/tmp/direct_compare_20261217/pad/`（评分脚本）、`output/padthr_E_19p75_20261217_r01/` 与 `dual_pad_landing_r01/figures/tilt18_F16_feedback/force_balance/`。
- 注意：`tmp/padthr_c52_gp_prediction_20261129_r01/{a18p25,a19p75}/prediction.npz` 是重新保存的副本，哈希与冻结锁不一致；本目录采用 F 盘与冻结锁一致的原始版本。
- 未纳入：每个留出档约 4 GB 的完整 `PADTHRT01` 原生轨迹、474 MiB 的 `phase_anchor_xy.f64`、166 MiB 的 `nominal_applied.f64`/`pd_applied.f64`（超出 GitHub 单文件 100 MB 限制）、775 KB 的动画 GIF 及 DLL/ restart 二进制。需要完整原生轨迹时按历史目录获取。
- 评分脚本中的 `ROOT = Path("F:/Coarse-to-Fine/PADTHR-C2F")` 等绝对路径保留原样，复现时需按 `docs/REPRODUCTION.md` 做路径映射。
