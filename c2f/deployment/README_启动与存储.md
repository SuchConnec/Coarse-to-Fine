# OpenRadioss repaired-contact server batch v03

This package continues the frozen 512-case plan, then generates the authorized 128 supplemental cases.
It uses four isolated workers, one native Engine thread each, and at most two simultaneous label pipelines.
Scientific thresholds, contact pressure, n6/n120 definitions and 6 microsecond label construction are unchanged.

## 已通过的前置验收

NC001服务器完整迁移通过：
- n120 Engine（含输出/诊断）：2361.699 s；
- 本轮全流程：2427.231 s，复用此前已通过n6；
- 粗细轨迹、修正力标签、真实标签回放，与本机参考在保存精度下差异0；
- 回放位移RMS 0.012153 mm，速度RMS 0.192915 m/s；
- 不代表批量所有形状已验收或四路吞吐已经实测。

## 本批任务

打包时已有167条修复版轨迹完整验收，保留本机，不重算。
服务器接续原512中345条未验收记录（包括有成功中间结果的case），随后追加128：
双椭圆80、圆盘–椭圆32、椭圆–方块16；96训练、16开发、16独立测试。
本包不训练GP/GNN，不启动其余352条后备草案。

本机旧生产批次设置了STOP_REQUESTED，运行中的native求解正常结束后才释放ownership。
不要移除本机这些标记或再启动同一旧队列，否则离线两机之间无法自动获知手动重新派发。

config/plan.json保存参数、角色、已完成本机索引和服务器任务；
config/ownership_release.json必须ready=true，否则批量拒绝启动。
seeds/保存已完成、核对通过的中间阶段；失败的后续阶段不冒充完成。

## 数据可以直接放服务器目录

无需外置SSD作为输出位置。DATA_ROOT可以是任何获准写入且足够大的服务器目录。
当前已核验可写且位于NVMe的是：
/var/tmp/$USER/coarse-to-fine/datasets/repaired640_v03

/var/tmp可能受服务器临时目录清理策略影响；长期归档宜使用管理员提供的NVMe持久目录，例如/data/comdyn/coarse-to-fine。
这只是路径选择，算法与脚本不变。此前/home机械盘仅约101GiB空余，不适合本批。
不要把DATA_ROOT设为包目录、单例gate目录、它们的父目录或已有无关数据目录。

实际167例统计：
- 此次服务器473例：验收后无损压缩约329.30 GiB，建议为结果预留450 GiB；
- 加4路活动工作区和100 GiB根盘余量，按脚本保守的4×12 GiB工作区，建议启动时至少约600 GiB空余；
- 当前包保守按每个活动case 12 GiB检查，而实际观察工作区量级约3 GiB/例；
- 全640条若以后统一搬到服务器：压缩约444.63 GiB，建议约580 GiB结果空间；
- 不压缩的473例约739 GiB，超过此前根盘约718 GiB空余。
这些是按既有形状分族实测外推，复杂例可能更大，脚本会持续检查空间。

压缩仅在整条真实标签回放通过后执行；科学标签、轨迹、输入和关键收据保持可直接读取。
大体积原始诊断与重启文件在同一目录gzip无损保存，验证解压哈希后才移除未压缩副本。
既有数据不移动、不删除；不向外置盘写生成结果。

## 启动

把server_batch_v03.tar.gz和同名.sha256复制到服务器；以下假定仍在原外置盘传输目录。
外置盘仅用来传输安装包，生成数据留在服务器。

    cd "/media/comdyn/Extreme SSD/Linux/coarse-to-fine"
    sha256sum -c server_batch_v03.tar.gz.sha256
    mkdir -p "/var/tmp/$USER/coarse-to-fine/packages"
    tar -xzf server_batch_v03.tar.gz -C "/var/tmp/$USER/coarse-to-fine/packages"
    export DATA_ROOT="/var/tmp/$USER/coarse-to-fine/datasets/repaired640_v03"
    export GATE_DIR="/var/tmp/$USER/coarse-to-fine/sample_gate_v02"
    bash "/var/tmp/$USER/coarse-to-fine/packages/server_batch_v03/launch.sh"

若有获准的持久NVMe目录，仅替换DATA_ROOT；GATE_DIR仍指向已经通过的单例输出。
Python默认python3；可先export PYTHON=/home/comdyn/software/conda/miniconda3/bin/python3。
依赖NumPy、SciPy、Matplotlib；无需Docker、sudo或修改系统动态库。

启动会：
1. 核验压缩包内文件指纹、任务归属及已通过的单例gate。
2. 检查参数化输入在服务器Python环境下的几何等价性。
3. 根据冻结代表算例门槛，四路派发原512的未完成部分。
4. 原阶段有效结案且worker完成后，进入新增128。
5. 任一普通验收失败停止派发，其余活动native求解在安全边界结束。

原有特殊跳过规则仍严格要求同一次运行三项证据：
Engine退出88、日志出现GPTS穿透保护、contact_failure.csv有限depth_m>8mm。
被跳过的case不计入有效训练；必需代表算例若被跳过，后续批次停止等待审查。

## 查看进度

    DATA_ROOT="/var/tmp/$USER/coarse-to-fine/datasets/repaired640_v03" \
      bash "/var/tmp/$USER/coarse-to-fine/packages/server_batch_v03/status.sh"

    tail -n 30 "$DATA_ROOT/host.log"
    cat "$DATA_ROOT/status.json"

status.json区分local_accepted、server_accepted、original512_accepted、
supplement128_accepted、server_skipped、running和remaining。
发生失败查看failure.json、manager_error.json以及cases/<ID>/failure.json。
每条日志：cases/<ID>/worker.log；物理日志在cases/<ID>/data/physical/<ID>/n120/engine.log。

标签位置：cases/<ID>/data/labels/<ID>/labels/interval_label.npz。
真实标签回放：cases/<ID>/data/labels/<ID>/quality_r03.json。
完整样本通过收据：receipts/<ID>.json；归档收尾另有finalization.json。
只有程序正常退出不能代表样本通过验收。

## 暂停、恢复与回传

    DATA_ROOT="$DATA_ROOT" bash "/var/tmp/$USER/coarse-to-fine/packages/server_batch_v03/stop.sh"

等待状态变成停止且无活动worker。STOP不会杀掉正在计算的Engine。
普通暂停后，检查无failure.json/manager_error.json，再手动移除DATA_ROOT/STOP_REQUESTED并重新运行launch.sh。
同一计划有全局独占锁，同一输出还有目录锁，防止误启动两份。

异常断电导致started.json存在而run_complete.json缺失时，保留现场并停止审查，不自动重算成功与否未知的求解。
不可为了继续运行而删除失败、修改验收阈值或伪造通过状态。

    DATA_ROOT="$DATA_ROOT" bash "/var/tmp/$USER/coarse-to-fine/packages/server_batch_v03/report.sh"

回传报告生成在DATA_ROOT/reports，手动复制该小tar.gz回本机即可。
科学数据保持在服务器。

## 时间估计

按NC001约40.45分钟的单例流程，473条四路完全均衡的理想时间约80小时。
不同形状的细网格耗时、共享服务器负载、磁盘压缩和后处理会影响吞吐。
先看首批实际验收速度，再更新ETA；80小时不是完成保证。

## 保留与局限

原始269旧接触样本、已完成167修复版样本、冻结baseline均在本机保留。
本包只带其索引/验收证据及必要续算seed，不把所有已完成科学数据重复打包。
若以后需要在服务器训练全部样本，可再单独同步训练必需文件。
新目录最终保存此次服务器生成的473条；640是两台机器统一清单的总规模。
