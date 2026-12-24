# PADTHR C52/F16 生成与导出脚本

## 自包含脚本（仅依赖 numpy）

| 脚本 | 用途 |
|---|---|
| `export_forces_100us.py` | 从四条分支的 `PADTHRT01` 原生历史导出 100 μs 分区竖向力平衡 CSV（与 18° 同格式，33 列） |
| `generate_contact_card.py` | 从 `model.npz` 重新生成 C52/F16 的 `PADTHR_0000.rad` Starter 接触卡（已验证四份逐字节一致） |

## 原始工程生成脚本（来自 `D:/2026Spring/Coarse-to-Fine/dual_pad_landing_r01/`）

保留原样以支持完整复现与审计，不改动程序逻辑：

| 脚本 | 角色 |
|---|---|
| `threshold.py` | `build_model()`、`type24_card()`、`build_starter()` —— 地形与 TYPE24 接触卡核心定义 |
| `run.py` | 基础双足垫网格 `mesh()`、`starter()`、T01 通道解析入口 |
| `threshold_replay.py` | `force_packets()`、`configure_case()`、回放配置 |
| `threshold_active_mesh.py` | C52（52 单元）/ C104（104 单元）分级网格 `mesh()`、`run_raw()` |
| `threshold_active_case.py` | 名义补力与 PD 分支的原生回放 |
| `threshold_active_fine.py` | F16 细解算例准备与物理校核 |
| `threshold_active_holdout.py` | 18.25°/19.75° 整角度留出流程、`nominal_bins.f64` 生成 |
| `certify_threshold.py` | 细解认证与原生 T01 审计 |
| `threshold_contact_phases.py` | 接触阶段与冲量事件检测 |
| `threshold_gp_replay.py` | `callback_trace()`（读取 `pd_applied.f64`） |
| `native_history.py` | 源自 `FEM/v016_learning/compliant_insertion_r01/native_history.py`：T01 原生格式解析 |
| `analyze_b01.py` | 源自 `FEM/v016_learning/enclosed_three_disks_b01/analyze_b01.py`：`channels()` |
| `thick_pad_gripper_run.py` | 源自 `FEM/v016_learning/thick_pad_gripper_r01/run.py`：`fields()` 等基础格式函数 |

## 路径说明

原始脚本按 `D:/2026Spring/Coarse-to-Fine` 的目录布局解析依赖（`run.py` 中 `LEARNING = ROOT.parent / 'FEM/v016_learning'`；`threshold.py` 中 `CONTACT_SOURCE` 为 **仅用于元数据记录的文档字符串**，不参与任何计算），未改动以避免改变程序逻辑。在新环境复现时，请按 `docs/REPRODUCTION.md` 的路径映射处理，或直接使用上表两个自包含脚本。
