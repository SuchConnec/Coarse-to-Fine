# 18.25° / 19.75° 100 μs 分区竖向力平衡（与 18° 同格式）

本目录补齐 18.25° 与 19.75° 两档留出工况的 `forces_100us.csv`，格式与 `../f16_force_balance_tilt18/forces_100us.csv` **逐列一致**（33 列：2 个时间列 + 31 个 `_N` 力序列，740 个 100 μs 分箱，0–74 ms）。

## 四条分支的完整来源

| 前缀 | 含义 | 单元数 | 冻结运行目录（`c52_gp_angle_holdout_20261129_r01` 下） |
|---|---|---|---|
| `fine` | F16 细解参考（对应 18° 的 `fine`） | 26,624 | `references/a18p25/`、`references/a19p75_serial/` |
| `raw` | 原粗网格（无补力） | 52 | `a18p25/raw/`、`a19p75/raw/` |
| `nominal` | 仅名义力补力（GP 预测，无 PD） | 52 | `a18p25/nominal/`、`a19p75/nominal/` |
| `pd` | 名义力 + PD 反馈（reference_pd） | 52 | `a18p25/reference_pd/`、`a19p75/reference_pd/` |

四个分支的原生竖向接触力均从 `PADTHRT01` 按 100 μs 时间窗积分差分得到：
- 后跟：`/TH/RWALL/3` 的 `FNY` 累计冲量
- 前掌：`/TH/INTER/5` 的 TYPE24 `FNY` 累计冲量
- 正值表示全局 Y 向上；CSV 中的数值为每 100 μs 窗内的平均力（N），即该窗竖向冲量 / 100 μs。

名义补力与 PD 反馈列来自冻结的 `nominal_bins.f64`（2 μs）和 `pd_applied.f64`（0.4 μs 回调）；两档均无人工脉冲（`kick_N = 0`）。

## 与原生审计的交叉校验

`force_balance.json` 中 `whole_impulse_Ns` 为全时段积分（N·s，真实 SI 单位）：

| 角度 | `fine_heel_native` | `fine_forefoot_native` | `audit.json` 参考值 |
|---|---|---|---|
| 18.25° | 1.203786401314 | 1.761610150337 | `[0.0, 1.20378640131413]`, `[0.008163846097886562, 1.7616101503372192]` |
| 19.75° | 1.018279432635 | 1.825559377670 | `[0.0, 1.0182794326354603]`, `[0.007146025076508522, 1.825559377670288]` |

名义补力合力与 `nominal/audit.json` 的 `applied_xy_impulse_Ns[1]` 相差 < 8.4e-7 N·s（来自原生第一步半步权重约定，与 18° 脚本一致）。

## 复现

```bash
python scripts/export_forces_100us.py \
    --root F:/Coarse-to-Fine/PADTHR-C2F/c52_gp_angle_holdout_20261129_r01 \
    --angle 18.25 --out examples/padthr_c52_holdout/force_balance/a18p25
```

脚本仅依赖 numpy，内嵌 PADTHRT01 原生格式解析器（源自 `compliant_insertion_r01/native_history.py`）、力分箱（源自 `threshold_replay.py`）与力平衡计算（源自 `plot_f16_feedback_forces.py`）。
