# OpenRadioss 粗时间轴驱动的粗细残差修正框架

## 1. 三种物理模式

### 模式一：原始 FEM

算例目录中不要放：

```text
force_probe_mode.on
force_correct_mode.on
```

这时 `APPLY_TARGET_STATE`、`DUMP_COARSE_FORCE`、`CORRECT` 都不改变计算。可选地放 `dump_node_trajectory.on` 只用于输出每个时间步轨迹，它不改变方程。

### 模式二：残差生成模式

算例目录中放：

```text
force_probe_mode.on
target_kinematics.txt
```

不要放：

```text
force_correct_mode.on
```

每个粗模型时间步先用 `target_kinematics.txt` 覆盖粗节点状态，然后 OpenRadioss 用同一个粗模型重新计算总节点力，最后在 `CALL ACCELE` 前输出：

```text
coarse_total_force.txt
```

### 模式三：加修正力的粗网格 FEM

算例目录中放：

```text
force_correct_mode.on
correction_force.txt
```

不要放：

```text
force_probe_mode.on
```

`CORRECT` 在 `CALL ACCELE` 前把 `correction_force.txt` 中的修正力加到 `NODES%A`。

## 2. 新的主原则：以粗网格时间序列为准

主时间轴不是细网格的 `NCYCLE`，而是粗网格的物理时间序列：

```text
coarse_time_grid = [(cycle_c[0], TT_c[0]), (cycle_c[1], TT_c[1]), ...]
```

细网格因为单元更小，稳定时间步通常更小，所以它的 `NCYCLE` 不能和粗网格 `NCYCLE` 对齐。正确做法是：

```text
细网格原始结果 q_f(TT_f)
        ↓ 按物理时间插值到每个粗模型 TT_c[n]
q_f(TT_c[n])
        ↓ 再按空间 Q4 形函数插值到粗节点
q_fc(cycle_c[n], TT_c[n])
```

最终生成的 `target_kinematics.txt` 使用粗网格的 `cycle_c` 和 `TT_c`。

## 3. 数据流

### 3.1 先跑两个原始 FEM

细网格原始 FEM：

```text
fine_original/
  fine_0000.rad
  fine_0001.rad
  dump_node_trajectory.on
  nodal_trajectory.txt
```

粗网格原始 FEM：

```text
coarse_original/
  coarse_0000.rad
  coarse_0001.rad
  dump_node_trajectory.on
  nodal_trajectory.txt
  coarse_time_grid.txt
```

其中 `coarse_time_grid.txt` 从粗网格 `nodal_trajectory.txt` 提取唯一的 `cycle,time` 得到。

### 3.2 生成细到粗目标轨迹

输入：

```text
fine_original/nodal_trajectory.txt
coarse_original/coarse_time_grid.txt
fine mesh
coarse mesh
fine_to_coarse_map.txt
```

输出：

```text
target_kinematics.txt
```

格式：

```text
# cycle time node_id x y dx dy vx vy ax ay
```

这里的 `cycle,time` 是粗网格时间轴；`x,y,dx,dy,vx,vy,ax,ay` 是细解先时间插值、再空间插值得到的目标状态。

### 3.3 残差生成

`coarse_probe` 使用和 `coarse_corrected` 完全相同的粗网格输入文件。差别只在算例目录文件：

```text
coarse_probe/
  coarse_0000.rad
  coarse_0001.rad
  force_probe_mode.on
  target_kinematics.txt
```

输出：

```text
coarse_total_force.txt
```

格式：

```text
# cycle time node_id mass fx_total fy_total
```

### 3.4 生成修正力

Python 后处理：

```text
fx_corr = mass * ax_target - fx_total
fy_corr = mass * ay_target - fy_total
```

输出：

```text
correction_force.txt
```

格式：

```text
# cycle time node_id fx_corr fy_corr
```

### 3.5 正式修正运行和对比

`coarse_corrected`：

```text
coarse_corrected/
  coarse_0000.rad
  coarse_0001.rad
  force_correct_mode.on
  correction_force.txt
  dump_node_trajectory.on
  nodal_trajectory.txt
```

比较对象不是细网格全节点，而是：

```text
coarse_corrected/nodal_trajectory.txt
        vs
target_kinematics.txt
```

因为两者都定义在同一个粗节点集合和同一个粗时间轴上。

## 4. 必须保持一致的东西

`coarse_probe` 和 `coarse_corrected` 的粗网格模型必须一致：

```text
同一份 coarse_0000.rad
同一份 coarse_0001.rad
同一套材料、接触、边界条件、时间步控制
```

差别只能是：

```text
coarse_probe:     force_probe_mode.on + target_kinematics.txt
coarse_corrected: force_correct_mode.on + correction_force.txt
```

如果粗网格模型不一致，那么模式二生成的 `F_total` 就不是模式三实际会遇到的 `F_total`，修正力会失去意义。

## 5. 时间步一致性要求

第一版推荐让粗网格三次运行使用相同时间步控制，最好固定粗模型时间步，避免模式二和模式三的 `TT` 漂移。

如果暂时不固定时间步，也必须做检查：

```text
abs(TT_run - TT_in_target_file) <= tolerance
```

不满足时不能直接使用该行修正力。

## 6. 需要的脚本

建议不要直接用裸 `python` 命令，因为当前机器的默认 `python` 仍指向旧的 Anaconda root 环境。后处理脚本建议统一用：

```text
E:\Anaconda\envs\python-3.10\python.exe
```

这个环境已确认是 Python 3.10，并且可用 `numpy`。

```text
extract_coarse_time_grid.py
extract_nodal_trajectory.py
build_fine_to_coarse_map.py
make_target_kinematics.py
make_correction_force.py
compare_corrected_to_target.py
```

其中最关键的变化在 `make_target_kinematics.py`：它必须以 `coarse_time_grid.txt` 为主循环，而不是以细网格输出步为主循环。
