# PADTHR C52 紧凑训练时程（`padthr-c52-compact-labels-v1`）

补齐 18.25° / 19.75° 整档留出实验所对应的 **10 档 TRAIN 训练时程**（18.00° seed、18.30°、18.50°、18.75°、18.95°、19.20°、19.45°、19.70°、19.85°、20.00° seed），74.0 ms、0.4 μs 原生步长、2 μs 名义力表、20 μs 物理时钟。

## 目录结构

```
training/
├── dataset.json         冻结清单：schema、时钟、10 档角度/role、fine_sha256、metadata 哈希、划分与标签定义
├── layout.npz           布局与索引
└── cases/case_001..010/
    ├── labels.npz       ~23 MB，每档 6 个数组（见下）
    ├── geometry.npz     85 节点 C52 几何、地形高度场、接触节点组、集中质量
    ├── metadata.json    角度、role、fine_sha256、来源哈希
    ├── target_receipt.json
    └── case_score.json
```

`labels.npz` 数组：
| 名称 | 形状 | 含义 |
|---|---|---|
| `impulse_Ns_or_Nms` | (37000, 115) | 2 μs 区间的名义补力（真修正力标签），115 = 56 自由点 + 主节点的 X/Y + 主节点 ZZ |
| `reference_local_q` / `reference_local_v` | (3701, 56, 2) | F16 细解在 56 个共有自由点的足板局部位移/速度参考 |
| `raw_local_q` / `raw_local_v` | (3701, 56, 2) | 原粗 C52 同口径局部位移/速度（留一档基线用） |

## 划分与来源

- `dataset.json`：`train` 10 档、`development_angles_deg = [19.0]`、`holdout_angles_deg = [18.25, 19.75]`（留出档数据在上级 `../data/`）。
- 来源：`F:/Coarse-to-Fine/PADTHR-C2F/c52_compact_dual_gp_validation_20261130_r01/training/`；原始导出脚本 `../scripts/threshold_c52_compact_labels.py`。
- 四个大文件（两档留出 `prediction.npz` / `nominal_bins.f64`）的 SHA-256 与 `prediction_lock.json` 一致，详见上级 `README.md`。

## 生成脚本

在 `../scripts/` 中已补齐训练标签生成、GP 训练/预测与留出评分链：
`threshold_c52_compact_labels.py`（生成本目录）、`threshold_active_gp_predict.py`、`threshold_active_campaign.py`、`threshold_nominal_gp_train.py`、`threshold_c52_compact_holdout.py`、`threshold_c52_intercept_gp.py`、`threshold_active_holdout_score.py`、`threshold_active_phase_alignment.py`、`threshold_autonomous_gp_score.py` 等。

脚本中的绝对路径（如 `F:/Coarse-to-Fine/PADTHR-C2F`）按原样保留以避免改变程序逻辑，复现时按 `docs/REPRODUCTION.md` 做路径映射。
