# OpenRadioss 修改说明

## 上游版本

- 上游：https://github.com/OpenRadioss/OpenRadioss
- commit：`2a24677398e934e5cd38b5fde1e6c9c37ac1d07a`
- 版本描述：`latest-20260728-118-g2a2467739`
- extlib：v75（2026-09-01）

入库源码位于 `FEM/Fortran/OpenRadioss/`，保持上游相对路径布局。完整清单见 `provenance/CURATED_FILE_LIST.txt`（9,618 项，排除了 `qa-tests/miniqa/` 测试参考数据与编译产物）。

## 修改文件（5 个）

| 文件 | 改动量 | 目的 |
|---|---|---|
| `common_source/modules/cpp_python_funct.cpp` | 14 行（+/-） | C++/Python 接口函数调整，支撑闭环反馈的数据交换 |
| `engine/source/engine/resol.F` | +40 行 | 求解主循环中加入修正力/目标状态调用的钩子 |
| `engine/source/interfaces/int07/i7ass3.F` | 43 行 | Type 7 接触接口装配阶段调整（GPTS 接触/观测） |
| `engine/source/interfaces/int07/i7for3.F` | 202 行 | Type 7 接触力计算调整，配合真实修正力与 GPTS 数据 |
| `engine/source/time_step/dtnoda.F` | +42 行 | 节点时间步控制调整，支持限制目标时间步 |

完整 diff 见 `provenance/OPENRADIOSS_PATCH.diff`（755 行）。各文件在入库副本中与源工程 SHA-256 一致。

## 新增 Fortran 子程序（6 个）

均位于 `engine/source/user_interface/`：

| 文件 | 作用 |
|---|---|
| `apply_target_state.F` | 在每个粗网格时间步用 `target_kinematics.txt` 覆盖粗节点状态（残差生成模式） |
| `correct.F` | 在 `CALL ACCELE` 前把 `correction_force.txt` 中的修正力加到 `NODES%A`（加修正力模式） |
| `dump_coarse_force.F` | 输出粗网格重算的总节点力 `coarse_total_force.txt` |
| `dump_dt_diagnostic_stage.F` | 输出时间步诊断信息 |
| `dump_node_trajectory.F` | 逐时间步输出节点轨迹 `nodal_trajectory.txt` |
| `limit_target_time_step.F` | 限制目标时间步，配合时间步控制 |

## 运行模式

模式由算例目录中的标志文件控制（详见 `FEM/Fortran/force_correction_pipeline/force_correction_workflow.md`）：

1. **原始 FEM**：无 `force_probe_mode.on`、无 `force_correct_mode.on`，新增接口不改变计算。
2. **残差生成**：放 `force_probe_mode.on` + `target_kinematics.txt`，输出 `coarse_total_force.txt`。
3. **加修正力**：放 `force_correct_mode.on` + `correction_force.txt`，`CORRECT` 把修正力加到加速度计算前的节点力。

## 完整性验证

- 5 个修改文件、6 个新增文件均存在，且与源工程逐文件 SHA-256 一致。
- 入库副本中 OpenRadioss 目录无嵌套 `.git`、无 `.gitmodules`、无符号链接。
- `LICENSE.md`、`COPYRIGHT.md`、`EXTLIB_VERSION.json` 及上游文档均保留。
- 已排除：`qa-tests/miniqa/`（920 个测试参考数据）、`exec/` 与 `cbuild_*` 编译产物、`extlib.zip` 压缩包（其内容已解压纳入 `extlib/`）。
- **extlib v75 已纳入**（2026-12-19 追加）：`extlib/` 144 MB / 3,353 文件，含版本标记 `EXTLIB_VERSION.json`（v75）与 14 份第三方许可证；6 个关键库 SHA-256 与原始副本一致。因上游已不可达，这是唯一可用的依赖来源。上游自带 `.gitignore` 中的 `extlib/**` 规则已加本地例外（明确标注为偏离上游），否则构建库会被忽略。

## 待确认

- 上述修改未回推上游；如需开源贡献，需整理为独立 patch 并与上游讨论。
- AGPL-3.0 再分发合规需项目负责人确认。
