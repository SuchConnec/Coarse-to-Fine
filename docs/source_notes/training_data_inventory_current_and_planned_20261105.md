# 训练数据存量、后台生成与完成后规模

核实时间：**2026-11-05T09:48:18+08:00（北京时间）**。项目：`D:/2026Spring/Coarse-to-Fine/FEM`。

本文专门回答：现在有什么可用数据、哪些仍在生成、完成后拟拥有什么，以及它们能否统一训练。统计单位优先采用整条物理碰撞轨迹；物体数、时间帧数、GP支持点数另外计算。本文不改变任何数据划分、接触模型或后台任务。

## 1. 最重要的数字

- **旧接触主线已核验269例记录**：247训练、8整轨迹留出、12开发、2圆盘回归。
- **新修复版已验收116例**：108训练、4开发、4独立测试。
- 新修复版最终计划：**512例=400训练＋56开发＋56独立测试**，目前还差396例完成验收。
- 原旧接触目录还列了12条封存独立测试定义，目前没有完整数据，不计作已有样本。
- 核心目录当前共有**385条已可追溯的版本化数据记录**；不是这些记录全部都可加入同一次TRAIN。旧新接触必须分库存放。
- 另有早期几何、尺度/速度、真实扰动、间距和三体专项数据，后文单列。它们存在复用/别名及不同标签口径，不机械叠加到上述数字。

数据“可用”在本报告中指：存在原验收记录，且所需轨迹、标签和收据文件可找到。它不表示每条都从未参与分析，也不表示当前GP对这些数据已泛化成功。

## 2. 目前已有：旧接触主线数据

|用途|已有例数|说明|
|---|---|---|
|训练|247|U247实际使用的TRAIN，包含U160等子集|
|整轨迹留出|8|旧255池内保留；已有结果分析，不再是首次盲测|
|开发|12|多轮方法诊断使用的V001等组合|
|圆盘回归|2|E005/E015，偏心4/12mm|
|合计|269|上述四类互斥|
|封存独立测试定义|12|Z001等，尚未生成完整数据，不计入269|

### 2.1 几何组成

|碰撞组合|训练247|留出8|开发12|回归2|已有合计|
|---|---|---|---|---|---|
|圆盘–圆盘|11|2|0|2|15|
|圆盘–椭圆|84|2|4|0|90|
|椭圆–椭圆|134|4|4|0|142|
|圆盘–方块|8|0|2|0|10|
|椭圆–方块|10|0|2|0|12|
|方块–方块|0|0|0|0|0|

旧主线“255例”=247 TRAIN＋8留出。75、123、160、247是同一旧数据池上历次训练子集/扩充规模，不能相加为新样本。旧269核心目录没有方块–方块；此前方块专项数据另列。

这269例的记录参数均为尺度参数80mm、相对速度80m/s、间隙5mm、摩擦0；材料沿用E=0.5GPa、rho=1200kg/m³、nu=0.3、厚10mm，n6/n120。形状/姿态/偏心实际逐条范围见索引CSV。原始旧接触和标签协议与当前修复版不同。

目录入口：[旧281条目录索引（含12条未生成定义）](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/gp_full_pool_v149/catalog.json)；实际角色划分：[U247训练/开发/留出计划](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/gp_full_pool_v149/plan.json)；验收汇总：[旧数据验收记录](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/gp_full_pool_v149/reports/data_acceptance.json)。

每条catalog记录保存`physical6`、`physical120`、`labels`、`receipt`及常见`cache/mass`路径。旧样本分散于多个历史目录，按catalog定位，不凭文件夹名字重新猜。

### 2.2 旧269例标签来源目录

|来源目录|索引引用数|
|---|---|
|[cross_shape_gp_v108](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/cross_shape_gp_v108)|8|
|[eccentric_coverage_gp_v93](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/eccentric_coverage_gp_v93)|10|
|[ellipse_coverage_data_v123](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/ellipse_coverage_data_v123)|48|
|[ellipse_gap_fill_v128](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/ellipse_gap_fill_v128)|12|
|[ellipse_range192_v129](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/ellipse_range192_v129)|49|
|[ellipse_skip_continue_v143](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/ellipse_skip_continue_v143)|71|
|[geometry_family_gp_v117](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/geometry_family_gp_v117)|19|
|[joint_coverage_gp_v121](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/joint_coverage_gp_v121)|8|
|[local_regime_gp_v115](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/local_regime_gp_v115)|1|
|[local_regime_gp_v116_fixed5mm](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/local_regime_gp_v116_fixed5mm)|43|

这是catalog引用数。若其他实验目录通过联接、复制或alias复用同一条结果，不能再次计数。

## 3. 目前已有：新修复版数据

|组合|已验收训练|已验收开发|已验收独立测试|已验收合计|最终计划合计|
|---|---|---|---|---|---|
|圆盘–圆盘|24|0|0|24|40|
|圆盘–椭圆|24|1|1|26|104|
|椭圆–椭圆|12|2|2|16|144|
|圆盘–方块|18|0|0|18|48|
|椭圆–方块|22|1|1|24|128|
|方块–方块|8|0|0|8|48|

所有“已验收”均要求完成对应n6、n120、真实标签构造和真实标签FEM回放，生成最终`data_receipts/<case>.json`。只有n6完成、只有n120完成或已开始探针的算例，都计在未完成项。

已验收的116例中，有1条原始物理结果含用户单例能量接受决定，其余按本轮r03协议入库。r03本身仍含已授权的覆盖/回放局部凹性告警，不能将“按r03验收”写成零告警。

### 3.1 GS054现已成为可用训练数据

GS054：方块–方块，偏心13.246596mm、姿态0°。原n6最大能量漂移4.58358%，用户明确接受这条结果。已复用原n6并完成n120和真实标签回放，最终数据收据现已存在。

真实标签回放：q RMS=0.182712mm、v RMS=0.822548m/s、末帧q RMS=0.351409mm，原精度条件通过。原粗网格对应q=1.656932mm、v=17.496262m/s。

原`checks.energy=false`与`strict_passed=false`保留，登记`accepted_with_user_exception=true`。此例可用是带明确标记的人工接受，不代表所有算例能量阈值已放宽。记录：[README.md](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/geometry_split_contact_data_v152/revisions/20261105_GS054_user_energy_exception/README.md)。

## 4. 正在生成与排队的批次

|批次|计划|已验收|尚未验收|状态快照|
|---|---|---|---|---|
|repaired_contact_batch_v150|32|32|0|completed  |
|repaired_contact_expand320_v151|288|42|246|coverage_FEM N320043 n120|
|geometry_split_contact_data_v152|64|42|22|true_label_replay GS055 |
|geometry_split_expand512_v153|128|0|128|queued_after_v152_64  |

### 4.1 当前角色数量与剩余目标

|角色|已验收|全部完成后|尚需验收|
|---|---|---|---|
|train|108|400|292|
|development|4|56|52|
|independent_test|4|56|52|

### 4.2 四个批次的物理路径

|计划例数|运行/代码/状态|数据|
|---|---|---|
|32|[repaired_contact_batch_v150](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/repaired_contact_batch_v150)|[production](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/repaired_contact_batch_v150/production)|
|288|[repaired_contact_expand320_v151](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/repaired_contact_expand320_v151)|[production](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/repaired_contact_expand320_v151/production)|
|64|[geometry_split_contact_data_v152](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/geometry_split_contact_data_v152)|[production](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/geometry_split_contact_data_v152/production)|
|128|[geometry_split_expand512_v153](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/geometry_split_expand512_v153)|[production](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/geometry_split_expand512_v153/production)|

当前两路数据生产分别运行v151和v152，v153追加128例在v152结束后接续；详细状态见[本次进程快照](D:/2026Spring/Coarse-to-Fine/FEM/research_notes/training_data_inventory_evidence_20261105/generation_state_snapshot.json)。进程活跃性以本次时间为准，后续重新核实PID与create_time。

新生成采用`v142-repaired-mechanism-v145-engine`，q8和原压力定义，每套网格独立建立接触映射。旧255数据不会为了切换接触而重算，也没有被自动混入新池。

该任务仍是数据生成。新512计划尚未全部完成，当前未启动基于完整新数据的统一/几何分工GP训练。

## 5. 全部生成后，拟拥有的新修复版数据

|碰撞组合|训练|开发|独立测试|合计|
|---|---|---|---|---|
|圆盘–圆盘|32|4|4|40|
|圆盘–椭圆|84|10|10|104|
|椭圆–椭圆|116|14|14|144|
|圆盘–方块|36|6|6|48|
|椭圆–方块|96|16|16|128|
|方块–方块|36|6|6|48|

400训练＋56开发＋56独立测试。512是计划上限，只有成功验收/明确接受的记录才形成有效样本；授权跳过、未解决失败不会自动补成512条有效数据。

### 5.1 几何分工可用规模

|模型|最终训练单体轨迹|来自的物理训练场景|职责|
|---|---|---|---|
|smooth GP|596|364|自身是圆盘/椭圆，适应不同碰撞对象|
|square GP|204|168|自身是方块，适应圆盘/椭圆/方块伙伴|

两个模型的来源物理场景有交集：圆盘–方块和椭圆–方块同时为两个模型贡献数据，所以364＋168不能当作532条独立场景。全部物理TRAIN仍是400，全部训练单体轨迹800。

以典型每体399个标签时刻估算，400场景约319200条单体时刻行；若每体选166个支持时刻，约132800支持点。具体由实际数组和采样规则决定，不应把所有时刻行都当成独立运动样本，也不应无预算堆入稠密GP。

### 5.2 连同旧数据，能否说拥有781例？

若新512全部验收，主线目录会保有旧269＋新512=**781条版本化数据记录**，其中各自都有TRAIN/开发/测试/回归角色。这个数用于存储/资产清点，不能写成781条同口径训练轨迹。专项旧数据尚未全部跨版本去重，也没有包括在781中。

新旧记录之间，当前已验收新例有0条、最终512计划有0条，与旧269在索引所列初始参数上匹配。接触版本不同，标签仍不同；这只是参数匹配，不证明全部离散机制/状态完全一致。因此不能把版本化记录总数直接当作独立参数空间覆盖数。

## 6. 新512例的参数空间

固定条件：材料、尺度参数R=80mm、速度80m/s、表面间隙5mm、摩擦0、初始自转0、n6/n120、2.4ms及6µs标签网格。

|组合|核心变化范围|连续变量数|
|---|---|---:|
|圆盘–圆盘|偏心0–20mm|1|
|圆盘–椭圆|椭圆轴比1.02–1.4、姿态±20°、偏心0–20mm|3|
|双椭圆|两轴比各1.02–1.4、两姿态各±20°、偏心0–20mm|5|
|圆盘–方块|方块姿态0°、偏心0–16mm|1|
|椭圆–方块|椭圆轴比1.02–1.3、姿态±10°、偏心0–16mm|3|
|方块–方块|双方姿态0°、偏心0–16mm|1|

另46条单坐标外扩：轴比至1.5、姿态至±25°或偏心至24mm；其他坐标留在核心内部。402全局核心＋64局部扰动＋46外扩=512。训练局部云围绕8个中心，双方及整条云都在TRAIN。

圆盘半径80mm，方块边长约141.8mm；椭圆半轴80sqrt(r)、80/sqrt(r)mm，真实初始面积保持一致。离散质量以实际网格为准。

当前范围主要是温和偏心的两体迎撞。未覆盖擦边、任意方块姿态、摩擦、初始自转/振动、材料变化、任意尺度/速度、任意网格和多次碰撞。独立测试主要检验同范围未见参数组合；外扩区也含TRAIN，不自动等于严格范围外外推。

双椭圆全局核心训练72条，另32邻域与12外扩组成116 TRAIN；五维联合仍偏薄。全局核心明显偏向边界，两端各10%区间占约46%–49%，均匀分布应为20%。后续若补点，内部联合组合优先。

详细统计：[assessment.md](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/geometry_split_expand512_v153/reports/parameter_space_audit_20261104/assessment.md)；全部512行参数：[all512_parameters.csv](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning/geometry_split_expand512_v153/reports/parameter_space_audit_20261104/all512_parameters.csv)。

## 7. 一条样本实际包含什么

以下以新批NC001已完成文件的数组头为例，未把单例形状硬套到所有历史数据。

|文件|主要内容|已核对的典型数组形状|
|---|---|---|
|n6/trajectory.npz|粗节点位置x、位移d、速度v、时间、质量矩阵|x/d/v为1201×98×2，质量矩阵98×98|
|n120/trajectory.npz|细计算的粗空间投影轨迹|x/d/v为1200×98×2，而非29282个细节点|
|labels/interval_label.npz|区间起始/中心时刻、节点ID、质量、速度端点、动量变化、粗作用平均及label|label为399×98×2|
|quality_r03.json|真实标签FEM回放、粗网格对照、末帧/逐体/分离后等验收|完整JSON与passed/checks|
|repaired_input.json、run_complete.json|网格映射、Engine、输入哈希、完成与计时|可追溯收据|
|生产目录data_receipts/case.json|标签、轨迹、物理验收等最终文件指纹|可入库证据|

两体各49粗节点，故场景标签的98是节点数，最后2是空间方向。单体GP一次取49×2=98个输出分量；不要混淆“98场景节点”和“98单体力分量”。

n120目录表示求解层级，当前收集轨迹已投影至粗空间。需要完整细节点原始输出时，要检查相应求解输出/归档，不能以此NPZ声称保存了全部细场。

力标签保留物理量，尚未逐case归一化。训练时从该模型TRAIN拟合共享统计（或按受控对照固定已有TRAIN统计）。SI单位为主：m、s、m/s、N；报告转换mm、ms、µs。

3491维是旧GP特征构造的输入契约，不是原始NPZ每帧自带3491个字段。原始运动、几何、单元/边及接触信息经因果历史采样构成输入。当前新数据生成完成，不等于全部模型训练cache已经创建。

6µs是标签区间/力更新尺度；典型399区间是时刻数，不是399条独立case，也不是FEM只有399个内部积分步。

## 8. 其他仍保留的历史专项数据（单列、不机械相加）

|数据组|本次核对到的规模/状态|用途与限制|
|---|---|---|
|早期NURBS pilot64|计划64；现存61个processed NPZ|不是61条全部已重新验收；保留旧manifest/质量口径|
|v17局部补充|现存9个processed NPZ|旧1.9ms、局部形状/初值补充；非当前512|
|v87尺度/速度|33条quality通过；21训练/6开发/6原测试|速度64–96m/s、尺寸尺度0.9–1.1；部分基础例已被后续池引用|
|v96真实扰动|P010±、P014±共4条quality通过|用于v106等邻域响应；同目录其他case多数为旧样本复用|
|v112间距诊断|G003/G007共2条quality通过|3/7mm间距，非当前固定5mm新池|
|三体v81|14条data_ready：8训练＋2验证＋4已分析开发|每场3个物体、连续/同时碰撞，4.8ms量级；旧接触/细化标签口径|
|三体v83间距补点|首条SEQ_GAP_TR01有quality通过；总体宿主失败|不可把计划12训练/4新测试写成已全部ready|
|修复版困难例专项|RXS004、RXE007、QQ003、QQ008、RXS004_b20共5条r03质量通过|迁移/困难回归，未自动并入512；原r02失败仍保留|
|更早薄圆环300例、旧500例|用户已要求删除|现存元数据/脚本不等于原始数据仍可训练|

历史专项路径：

- [nurbs-gpts-label-v1-pilot64-v01](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/nurbs-gpts-label-v1-pilot64-v01)
- [nurbs-gpts-local-enrichment-v17](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/nurbs-gpts-local-enrichment-v17)
- [shape_family_size_speed_v87](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/shape_family_size_speed_v87)
- [eccentric_perturbation_v96](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/eccentric_perturbation_v96)
- [gap_invariant_gp_v112](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/gap_invariant_gp_v112)
- [history_contact_composition_v81](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/history_contact_composition_v81)
- [m_gap_coverage_v83](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/m_gap_coverage_v83)
- [contact_coverage_replay_v145](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/contact_coverage_replay_v145)
- [contact_repaired_deployment_v147](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset/contact_repaired_deployment_v147)

特别注意：v96目录有37个带quality的标签子目录，并不代表37条新扰动轨迹；其中只有上述4条是该轮新增。v83的15个physical/labels目录也不代表15条新完成样本。目录/文件数、别名和实际独立场景数必须区分。

本报告不把所有历史实验树做无条件全量相加。若未来决定合并某个专项，必须先按初值、接触/标签版本、原始来源、角色划分和收据去重审计。

## 9. 训练与划分约束

1. 新旧接触各自成库；先用新修复版做统一GP/几何分工GP对照，不能悄悄混入旧255补数。
2. 一条物理轨迹的所有时刻和双方物体放在同一个split。局部扰动云不拆到训练和测试两边。
3. 开发和已分析留出可用于诊断；原独立测试经分析后只作回归，不重新包装成新盲测。
4. TRAIN统计用于同模型全部case；不能每条case独立标准化后宣称跨算例预测成功。
5. 正确历史力误差、真实标签回放、自主FEM闭环三类结果分别报告。数据可用不表示模型闭环已经通过。
6. 按原授权，仅有证据的GPTS退出88/深度超过8mm才可自动跳过；其他失败停止或取得明确的逐项处置决定。GS054的能量例外单独标记。
7. 原始2%能量和其他门槛的“通过”与带人工例外接受要区分；覆盖和回放局部凹性的r03告警本身也要保留。
8. 真实标签、接触参数、网格与施力时间积分绑定；改变标签口径后要重新做回放和受控对照。

## 10. 存放、归档及如何找一条数据

主数据根：[v016_dataset](D:/2026Spring/Coarse-to-Fine/FEM/v016_dataset)；学习/状态根：[v016_learning](D:/2026Spring/Coarse-to-Fine/FEM/v016_learning)。

新批每个case的结构为：

```text
v016_dataset/<批次>/production/
  physical/<case>/n6/
  physical/<case>/n120/
  labels/<case>/labels/interval_label.npz
  labels/<case>/quality_r03.json
v016_learning/<批次>/production/
  data_receipts/<case>.json
  progress.json
  state/status.json
  state/heartbeat_r03.json
  archives/<case>.json
```

最新v153的大型已验收诊断gzip和probe.npz中间文件冷存于[geometry_split_expand512_v153](E:/FEM_archives/geometry_split_expand512_v153)。D保留代码、输入、轨迹、标签、报告与收据。需要诊断原文件时，使用该批`code/storage.py --restore <archives/case.json>`按manifest恢复并校验。

旧数据的实际物理路径以catalog的physical6/physical120/labels为准。跨版本aliases不应被重新复制生成。当前数据生成脚本没有自动把旧新目录拼成训练矩阵，也没有自动替换v93、v106或其他冻结模型。

## 11. 本次交付的机器清单

- [inventory.json](D:/2026Spring/Coarse-to-Fine/FEM/research_notes/training_data_inventory_evidence_20261105/inventory.json)：所有统计、各批角色数量、能量例外、专项数据与数组结构。
- [record_index.csv](D:/2026Spring/Coarse-to-Fine/FEM/research_notes/training_data_inventory_evidence_20261105/record_index.csv)：旧281个定义＋新512计划，共793行；逐行标出ready/status/split/几何参数/物理和标签绝对路径。793不是793条已生成数据。
- [record_index.json](D:/2026Spring/Coarse-to-Fine/FEM/research_notes/training_data_inventory_evidence_20261105/record_index.json)：完整索引，含原记录和缺失信息。
- [generation_state_snapshot.json](D:/2026Spring/Coarse-to-Fine/FEM/research_notes/training_data_inventory_evidence_20261105/generation_state_snapshot.json)：本次后台状态与进程快照。

本次对主线所有已验收记录检查了必要文件存在及原quality/receipt状态；没有为制作清单重新运行FEM或训练，也没有全量重新读取所有大型轨迹哈希。历史专项中的processed数量仅为文件盘点，未升级为新的质量认证。

研究总览：[research_master_summary_and_handoff_20261105.md](D:/2026Spring/Coarse-to-Fine/FEM/research_notes/research_master_summary_and_handoff_20261105.md)。其中09:25后台快照较早；数据数量以本文时间戳和本文机器清单为准。

## 12. 完成后的汇总验收应做什么

- 以实际有效样本重建400/56/56及每个几何组合数量，列出所有缺口、失败和人工接受例外。
- 重做参数密度与边界偏置审计，尤其双椭圆内部联合空间；检查重复初值和局部云相关性。
- 冻结新池的数据版本、质量协议、split及训练归一化来源，再设支持点/内存/推理预算。
- 在相同数据上比较统一与几何分工GP；最终看未见轨迹自主位移、速度、末帧、逐体与分离后漂移和成本。
- 多次碰撞、间距、速度/尺寸等专项若要重新并入，先统一标签与输入契约；当前512不能替代这些方向的单独验证。
