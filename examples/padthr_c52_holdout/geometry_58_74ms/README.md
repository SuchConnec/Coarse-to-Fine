# 58–74 ms 前掌候选节点几何与接触诊断（18.25° / 19.75°）

面向几何分析的最小数据集：两个留出角的 **F16 细解**与 **补力 + PD（reference_pd）**，58.000–74.000 ms、每 **20 μs 一帧（801 帧）**，导出前掌候选节点全局坐标/速度、足板位姿、间隙/压入量/激活记录及接口接触力。原粗（raw）与仅补力（nominal）已由用户自行复算，故未重复导出。

## 目录结构

```
geometry_58_74ms/
├── README.md
├── a18p25/
│   ├── fine_geometry.npz                F16 细解：801 帧 × 335 前掌候选节点
│   ├── fine_geometry_receipt.json       来源 PADTHRT01 SHA-256、数组形状
│   ├── reference_pd_geometry.npz        GP 补力 + PD：801 帧 × 16 前掌候选节点
│   ├── reference_pd_geometry_receipt.json
│   ├── audit_fine.json / audit_reference_pd.json
│   ├── PADTHR_0000_fine.out             F16 Starter 输出（3.18 MB，含 /INTER/TYPE24/2 定义）
│   ├── PADTHR_0000_reference_pd.out     C52 Starter 输出（来自共享 starter_groups）
│   ├── PADTHR_0001_fine.out / PADTHR_0001_reference_pd.out   Engine 输出
│   ├── receipt_fine.json / receipt_reference_pd.json
│   ├── engine_fine.log / engine_reference_pd.log
│   └── threshold_pd_{nominal,reference_pd}.cfg
├── a19p75/                              同上（细解来自 references/a19p75_serial）
└── scripts/
    ├── export_geometry_58_74ms.py        自包含导出脚本（仅 numpy）
    ├── threshold_autonomous_gp_userwi.c  原始自治闭环 USERWI C 源码
    └── USERWI_CONFIG.md                  编译命令与运行配置说明
```

## npz 数组说明

| 数组 | 形状 | 单位/含义 |
|---|---|---|
| `time_s` | (801,) | 20 μs 帧时刻，58.000–74.000 ms |
| `node_ids` | (N,) | 前掌候选节点外部 ID（F16: 335，C52: 16），即 `model['fore_contact_nodes'] + 1` |
| `node_xy_m` | (801, N, 2) | 前掌候选节点**全局坐标**（`initial_m + DX/DY`） |
| `node_vxy_m_s` | (801, N, 2) | 前掌候选节点**全局速度**（VX/VY） |
| `gap_um` | (801, N) | 节点相对**未变形地形高度场**的竖向间隙（μm，正值=在地面上方） |
| `penetration_um` | (801, N) | `max(0, -gap_um)`，节点压入量（μm） |
| `activation` | (801, N) | 节点几何激活掩码：`gap_um <= 10`（TYPE24 gap cap） |
| `min_node_gap_um` | (801,) | 每帧最小节点间隙 |
| `min_edge_gap_um` | (801,) | 每帧前掌**外露折线边**对地形的最小竖向间隙（含左/右侧边与底边） |
| `edge_penetration_um` | (801,) | `max(0, -min_edge_gap_um)`，连续边压入量（μm） |
| `contact_active` | (801,) | 每帧几何接触激活：`min_edge_gap_um <= 10` |
| `vn_mm_s` / `vt_mm_s` | (801, N) | 节点法向/切向速度（沿地形局部坡度分解） |
| `plate_master_xy_m` | (801, 2) | 足板主节点全局坐标 |
| `plate_master_vxy_m_s` | (801, 2) | 足板主节点全局速度 |
| `plate_angle_deg` | (801,) | 足板转角（由上表面两端节点连线求得） |
| `plate_corners_xy_m` | (801, 4, 2) | 足板四角全局坐标（由刚体局部尺寸与转角重建） |
| `force_edges_ms` | (161,) | 100 μs 接触力分箱边界（58–74 ms） |
| `heel_fy_N` / `forefoot_fy_N` | (160,) | 后跟 `/TH/RWALL/3` 与前掌 `/TH/INTER/5` 竖向接触力 |
| `heel_fx_N` / `forefoot_fx_N` | (160,) | 对应水平接触力 |
| `forefoot_active_100us` / `forefoot_active_20us` | (160,) / (801,) | 求解器侧前掌激活代理：`forefoot_fy_N >= 2 N`（沿用 `threshold_contact_phases.py:THRESHOLD_N`） |
| `ground_profile_m` | (59, 2) | 固定地形高度场 |
| `pd_node_ids` / `pd_node_fx_N` / `pd_node_fy_N` | (56,) / (801, 56) ×2 | **仅 reference_pd**：56 个自由节点的实际施加 PD 反馈力（来自 `pd_applied.f64`，20 μs 采样） |

## 关键物理说明

1. **逐点接触力**：OpenRadioss TYPE24 + T01 只输出**界面合力**（`/TH/INTER/5` 的 FNX/FNY/FNZ/MZ），不输出逐节点接触力。本数据集因此提供：逐节点几何间隙/压入量/激活、逐节点**实际施加的 PD 反馈力**（`pd_node_*`），以及界面级接触力（`forefoot_fy_N` 等），三者可联合用于几何分析；若需真实逐节点接触力，须在求解器侧另加 TYPE24 逐节点诊断输出，归档原生历史中不存在该通道。
2. **间隙参考面**：`gap_um` / `min_edge_gap_um` 均以**未变形地形**为基准，与 `audit.json` 的 `min_fore_node_gap_m`、`min_fore_edge_gap_m` 同口径。C52 粗网格因单元大，折线边可压入地形 266–276 μm（见下表），与 `audit_reference_pd.json` 一致；F16 细解贴合地形，最小节点间隙约 17.4–17.5 μm（与 `max_forefoot_vertical_overlap_um = 0` 一致）。接触力非零来自弹性地形壳变形 + TYPE24 10 μm gap cap，故纯几何 `contact_active` 与求解器 `forefoot_active_20us` 不要求逐帧相等。
3. **速度时钟**：`node_vxy_m_s` 为 T01 在 20 μs 时刻保存的原生 VX/VY；按审计说明，原生速度时钟相对位置时钟存在半个步长偏置，几何分析时请留意。

## 校验摘要

| 角度 / 分支 | 前掌候选节点 | 最小节点间隙 | 最小边间隙 | 最大边压入 | 58–74 ms 前掌竖向冲量 |
|---|---:|---:|---:|---:|---:|
| 18.25° fine | 335 | 17.499 μm | 14.983 μm | 0 | 1.7616 N·s（与 audit 1.761610150 一致） |
| 18.25° reference_pd | 16 | 12.585 μm | −266.057 μm | 266.057 μm | 0.1117 N·s（与 audit 0.111650527 一致） |
| 19.75° fine | 335 | 17.388 μm | 15.019 μm | 0 | 1.8256 N·s（与 audit 1.825559378 一致） |
| 19.75° reference_pd | 16 | 16.486 μm | −275.840 μm | 275.840 μm | 0.0994 N·s（与 audit 0.099371508 一致） |

C52 reference_pd 的边压入量与 `audit_reference_pd.json` 的 `min_fore_edge_gap_m`（18.25°: −266.071 μm；19.75°: −275.889 μm）吻合，差值来自 20 μs 抽帧与全原生步扫描。

## 复现

```bash
python scripts/export_geometry_58_74ms.py \
    --root F:/Coarse-to-Fine/PADTHR-C2F/c52_gp_angle_holdout_20261129_r01 \
    --angle 18.25 --lane fine --out examples/padthr_c52_holdout/geometry_58_74ms/a18p25
```

来源：`F:/Coarse-to-Fine/PADTHR-C2F/c52_gp_angle_holdout_20261129_r01/`；逐点间隙/速度/足板定义沿用 `output/padthr_force_cause_20261215_r01/contact_diag.py` 与 `dual_pad_landing_r01/threshold_replay.py:exposed_polyline_gap()`。
