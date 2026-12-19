# 算例复现说明

本仓库只包含**代表性样本与结果节选**，不包含全量历史轨迹、GP 训练缓存或大规模求解输出。因此复现分为三个层级：核查样本、复算粗网格、重跑修正力/训练链路。

## 0. 通用准备

文件路径策略：历史脚本含绝对路径，复现时按下列映射设置环境变量或在本地副本中替换：

| 历史路径 | 含义 | 本仓库对应 |
|---|---|---|
| `D:/2026Spring/Coarse-to-Fine/FEM` | 原 FEM 根目录 | 本仓库 `FEM/` 与 `c2f/` |
| `D:/2026Spring/Coarse-to-Fine/FEM/v016_learning` | 算法与算例 | 本仓库 `c2f/learning/`、`c2f/feedback/w01/` |
| `F:/Coarse-to-Fine/W01-C2F` / `/mnt/f/Coarse-to-Fine/W01-C2F` | W01 运行根 | 本仓库 `examples/radioss/w01_preload_v02/` + `c2f/feedback/w01/` |
| `/mnt/f/...` | WSL 下的 F 盘 | Windows 下等价于 `F:/...` |

不要直接改写入库脚本；如需修改，复制一份到工作目录再改。

## 1. PALP01 偏心触探（样本核查）

自包含，仅依赖 NumPy：

```sh
python examples/palp01/read_sample.py
```

预期输出：2.000 ms 中心竖向位移 −1.488359 mm，探头竖向反力 9.399134 N。读取器先核对 `sample.npz` 的 SHA-256 与 `manifest.json` 中的源文件指纹。样本为 11 帧摘录，**不能**据此复现完整积分、训练或评测；原始算例 `palpation_deep_20261215_r01/x3500_a5000` 的完整数据留在原项目目录。

## 2. W01 弹性轮越障（粗网格复算）

数据位于 `examples/radioss/w01_preload_v02/`，含 Starter/Engine 输入、接触数据、观测节点、结果节选与校验和。

```sh
cd examples/radioss/w01_preload_v02
sha256sum -c SHA256SUMS
```

复算要求：
- 已构建并配置 `RAD_CFG_PATH` 的 OpenRadioss Starter；
- 项目扩展版 `panel_impact_v157` Engine，含 `bridge.cpp` 与 `frozen/nurbs_gpts_bridge.cpp` 处理观测与 GPTS 接触；通用 Engine 单独运行会漏掉接触作用；
- Linux，单线程，至少 5 GB 输出空间。

运行示例（在临时工作目录中进行，避免污染样例目录）：

```sh
set -eu
: "${STARTER:?Set STARTER}" "${GPTS_ENGINE:?Set GPTS_ENGINE}"
workdir=$(mktemp -d)
cp CONTACT_0000.rad CONTACT_0001.rad otto_gpts.dat otto_gpts.on panel_observer.dat "$workdir/"
cd "$workdir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$STARTER" -i CONTACT_0000.rad -np 1
"$GPTS_ENGINE" -i CONTACT_0001.rad
test -s otto_gpts_history.csv && test -s panel_history.csv
```

原始求解器 SHA-256 见样例 README，可用于确认版本。样例 README 还给出平路/越障窗口的统计值与峰值来源说明。

## 3. 真实修正力生成链路

`FEM/Fortran/force_correction_pipeline/` 提供从细/粗网格原始结果生成修正力的脚本，顺序与数据流见 `force_correction_workflow.md`：

1. `extract_nodal_trajectory.py`：从 `.on` 输出提取节点轨迹（需求解器以 `dump_node_trajectory.on` 运行）。
2. `extract_coarse_time_grid.py`：从粗网格轨迹提取唯一 `cycle,time`，作为主时间轴。
3. `build_fine_to_coarse_map.py`：Q4 形函数空间映射。
4. `make_target_kinematics.py`：细场按物理时间插值到粗时间轴。
5. `make_correction_force.py`：粗网格重算节点力，生成修正力。
6. `compare_corrected_to_target.py`：误差对比。

三种运行模式（原始 FEM / 残差生成 / 加修正力）由算例目录中的 `.on` 标志文件控制，详见 `force_correction_workflow.md`。

## 4. GP 训练与自主闭环

- `c2f/learning/`：各版本 `code/` 目录为自包含模块，按版本 README/脚本入口运行；`CURRENT_BASELINE.json` 记录历史基线版本 v93。
- `c2f/feedback/w01/`：GP 反馈、PD 稳定化、自主闭环脚本；`W01_C64R1_FRAMEWORK.md`、`W01_COMPACT_TRAINING.md` 说明训练策略。
- 历史脚本需要外部数据与冻结引擎源码（位于 `runs/`），本仓库不提供完整训练集，无法端到端重跑训练；可复现的是数据链路与推理逻辑。

## 5. 数据生成流水线

`c2f/deployment/` 为数据生成/批处理源码（不含运行时二进制、seeds 与 hm_cfg_files）。入口见 `launch.sh`、`report.sh`、`README_启动与存储.md`；`manifest.json` 记录原始冻结包的文件哈希，其中被排除的 runtime/seeds 条目仅作来源核对。

## 6. 无法在本仓库复现的部分

- 完整训练与留出评测（需全量数据集，见 `docs/DATA_INVENTORY.md`）。
- COMAN、LUG01 等未入库算例。
- 依赖 extlib v75 与扩展版 Engine 的完整求解器构建。
