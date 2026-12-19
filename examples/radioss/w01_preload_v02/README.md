# W01 弹性轮预载与越障

本例保存项目自建的二维弹性轮粗网格算例及一次计算结果的节选。可直接检查模型、接触几何与数值结果。**复算接触需要项目的 OpenRadioss 扩展版 Engine。** 两份 `.rad` 文件没有定义轮面与路面的原生接触接口，通用 Engine 单独运行这两份文件会漏掉接触作用。

## 模型与来源

原工程算例为 `FEM/v016_learning/wheel_obstacle_w01/preload_v02/C_full_01`。项目脚本 `geometry.py` 根据同心圆和给定凸起函数生成节点、单元与路面，`preload_v02/prepare_preload.py` 设置阻尼和驱动时刻，`prepare_full.py` 将计算时长设为 130 ms。下列输入取自该次历史计算，未附带生成脚本、求解器程序、第三方示例或商用材料库。弹性体参数供数值试算使用，未用实测轮胎数据标定。

轮体外半径 50 mm、内半径 32 mm、厚度 10 mm，采用 64 × 4 个 QBAT 单元。固定路面有 104 个单元。凸起高度 6 mm，半宽 24 mm。轮毂主节点为 321。前 30 ms 竖向载荷平滑增至 −30 N，竖向质量阻尼在 50 ms 时撤去。55–65 ms 水平速度和转速分别升至 2 m/s 和 −40 rad/s。时间步为 0.25 μs。输入单位为 kg、m、s。

| 文件 | 用途 |
|---|---|
| `CONTACT_0000.rad`、`CONTACT_0001.rad` | Starter 和 Engine 的 2023 格式输入 |
| `otto_gpts.dat`、`otto_gpts.on` | 项目 GPTS 接触数据与空白启用文件。保留空文件 |
| `panel_observer.dat` | 项目观测接口所需的节点及单元编号 |
| `geometry.json` | 网格编号、时间与模型参数，供独立核查 |
| `contact_samples.csv` | 原始 `otto_gpts_history.csv` 每 2,000 步取一行，共 261 行数据，时间间隔 0.5 ms |
| `metrics.json` | 取自原分析 `W01_C_full_comparison.json` 的 `startup_damped` 组及其统计窗口，省略机器路径和计时 |
| `SHA256SUMS` | 六份模型文件和两份结果节选的校验值 |

## 核查结果

平路滚动窗口为轮心横坐标 −52 至 −42 mm，平均竖向接触力 30.087 N。越障窗口为 −24 至 24 mm，轮毂最高点相对平路均值抬升 8.749 mm，竖向接触力峰值 128.143 N。全程峰值 758.014 N 出现在离障后的再接触阶段。平路滚动平均压缩约 1.554 mm，低于原先设定的 2–5 mm 展示目标。

力峰值取自 520,001 行原生时刻记录。节选的 CSV 保留轮侧接触力、激活积分点数、罚势能和穿透量，可用于核查响应趋势。降采样会漏掉短时峰值。精确峰值请看 `metrics.json`。这些数值仅表征此粗网格基线，未涉及学习补力、细网格收敛或留出测试。

## 复算条件

在本目录可用 `sha256sum -c SHA256SUMS` 核对数据。复算时需要已配置运行库和 `RAD_CFG_PATH` 的 OpenRadioss Starter，以及原工程 `panel_impact_v157` 版本的 Engine，后者使用 `bridge.cpp` 与 `frozen/nurbs_gpts_bridge.cpp` 处理观测和 GPTS 接触。历史运行使用单线程，原脚本预留至少 5 GB 输出空间。

以下为 Linux 下的调用示例。先将 `STARTER` 和 `GPTS_ENGINE` 环境变量设为对应可执行文件的绝对路径，从本目录复制输入到临时工作目录运行，以免在样例目录产生输出。

```sh
set -eu
: "${STARTER:?Set STARTER}" "${GPTS_ENGINE:?Set GPTS_ENGINE}"
workdir=$(mktemp -d)
cp CONTACT_0000.rad CONTACT_0001.rad otto_gpts.dat otto_gpts.on panel_observer.dat "$workdir/"
cd "$workdir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$STARTER" -i CONTACT_0000.rad -np 1
"$GPTS_ENGINE" -i CONTACT_0001.rad
test -s otto_gpts_history.csv
test -s panel_history.csv
```

原始运行记录中的可执行文件 SHA-256 如下，可用于确认求解器版本。

```text
770b2f70efc88e933a453c5ef91f453807b759de1538883eea2a7114003b1be5  Starter
2b535e276a329a50cddcc9121978577510c1abf17cb08c6df4c195446fcfb84b  GPTS Engine
```
