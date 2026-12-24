# 原始 USERWI 源码与运行配置（完整闭环复现）

## 源码

`threshold_autonomous_gp_userwi.c`（444 行，C11）是 18.25°/19.75° 留出算例编译 `threshold_active_c52_userwi.dll` 的**原始源码**，包含：
- 冻结 GP 名义补力表 `nominal_bins.f64`（2 μs bin）的加载与预测；
- 相位锚点 `phase_anchor_xy.f64` 的加载（56 个共有自由节点的足板局部 q/v 参考）；
- 两类反馈模式（BALANCED_PLATE_FEEDBACK / 节点局部相位反馈）与 PD 增益；
- 原生校准输出 `nominal_applied.f64`、`pd_applied.f64`。

## 编译命令（与 `threshold_active_holdout.py:compile_callback()` 一致）

```bash
gcc -std=c11 -O2 -Wall -Wextra -Wno-unused-parameter -Werror \
    -DFREE_NODES=56 -DPAD_ACTIVE_TAPE -shared \
    threshold_autonomous_gp_userwi.c -o threshold_active_c52_userwi.dll
```

## 运行配置 `threshold_pd.cfg`

三行（ASCII）：
1. `kick_cycle end_cycle kick_external_id kick_axis_zero_based feedback_update_every_native_steps slope_q slope_v kick_dv`
   - `reference_pd`：`1 185000 1 1 2 2 -100000000.0 -20000.0 0.0`
   - `nominal`：`1 185000 1 1 2 0 0.0 0.0 0.0`
   - `slope_q = -1e8`、`slope_v = -2e4` 即 `SLOPES` 取负后的 PD 增益，与 `receipt.json` 中 `proportional_damping_gains: [1e8, 2e4]` 对应。
2. 56 个共有自由节点的 1-based 外部 ID（C52 模型 `replay.FREE + 1`）。
3. 足板上表面左右两端节点 ID（`29 84`）。

两档的配置完全相同，已分别归档为 `../a18p25/threshold_pd_reference_pd.cfg`、`../a19p75/threshold_pd_reference_pd.cfg`（及 `threshold_pd_nominal.cfg`）。

## 闭环所需其余文件

- Starter / Engine 卡：`../contact_cards/{a18p25,a19p75}/C52_PADTHR_0000.rad`、`C52_PADTHR_0001.rad`
- 冻结 GP 名义补力：`../data/{a18p25,a19p75}/nominal_bins.f64`
- 相位锚点：`phase_anchor_xy.f64`（497 MB，受单文件 100 MB 限制**未入库**，需从 `F:/Coarse-to-Fine/PADTHR-C2F/c52_gp_angle_holdout_20261129_r01/{a18p25,a19p75}/reference_pd/phase_anchor_xy.f64` 获取；可由 `../data/{a18p25,a19p75}/prediction.npz` 的 `local_q`/`local_v` 经 `threshold_active_holdout.py:write_phase()` 重建）
- 训练/生成链脚本：`../scripts/`（`threshold_active_holdout.py`、`threshold_active_mesh.py`、`threshold.py`、`threshold_autonomous_gp_replay.py` 等）

## 未入库的大文件说明

`PADTHRT01`（C52 823 MB / F16 1.62 GB）、`nominal_applied.f64` 与 `pd_applied.f64`（各 166 MB）、`phase_anchor_xy.f64`（474 MiB）均超过 GitHub 单文件 100 MB 上限，未纳入仓库。本次已导出其对应的 58–74 ms 20 μs 几何/接触诊断与逐节点 PD 施力，见 `../geometry_58_74ms/`。
