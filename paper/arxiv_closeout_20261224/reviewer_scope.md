# 两阶段接触预测的对抗审稿备忘

## 计算力学期刊审稿意见与英文答复

**主张应限定在保留粗网格有限元积分的预测流程。** 同一名义力下检验反馈，同一轨迹上检验重建，同一报告区域和时间网格上比较各载荷。最容易被追问的证据缺口是增益筛选尚未前瞻验证、部分算例只覆盖一个阶段，以及总冲量相消后留下的载荷误差。以下英文可依审稿问题选用。[方法](main.tex) · [双圆盘](collision.tex) · [滚轮](wheel.tex) · [其他算例](examples.tex)

投稿前复审跟踪训练目标、理论假设和测量口径。表 4 拆开硅胶上表面投影和反力约束，图 6 在固定轨迹上比较表面恢复。附录 D 保留材料配对与等弧长配对的差异。图 9、表 8 核对星形关节的两阶段输出和原生扭矩。表 10 和图 11(e,f) 以峰值箱的左端点报告时刻。[英文稿](preview.pdf) · [算例范围](examples.tex#L11)

### 第三轮独立复审结论

补充材料来自 GitHub 提交 ce06d8fc1bcd6f599ed9b32f99d2eedfc86de767。已逐文件比对两个算例目录的 325 个 Git 对象。对抗审稿初读给出大修意见，集中在足垫标签处理、训练载荷失败、关节两种输入时钟及查询历史。修回后，审稿人核对了表 8 的 30 个全程误差、换边窗 8 个数字、图 9 和十档训练负结果。复审提出的小修涉及 21 档结论范围、换边扭矩端点、19 ms 停留的近似性和留出速度的重复使用，均已写入英文稿。[关节记录](../../runtime/arxiv_closeout_20261224/review_ce06d8f/ejs01_star_joint/run_archive/) · [足垫训练数据](../../runtime/arxiv_closeout_20261224/review_ce06d8f/padthr_c52_holdout/training/)

稿中把增益筛选列为建议的离线程序。本次补传记录了固定增益和实际响应，缺少按文中传播式预先排序、先定任务容差再验证的独立实验。现有结果支持逐工况检查零增益、峰值、冲量与波形，不能据此宣称筛选程序已通过验证。[筛选条件](main.tex)

### 为什么保留粗网格积分？

保留求解器可以追查动量经过哪些力项传递。稿内的检验分别固定名义力、积分轨迹或取样时钟。若追问积分本身的精度收益，应同时给出本文件末尾同训练集的直接预测结果。[研究问题](main.tex#L75) · [冲量分解](collision.tex#L229)

> We retain the FE update to track the contributions of contact, external loads and learned forces to the momentum of each body. For example, the wheel can follow the fine rim motion closely while its contact and nominal impulses are individually large and nearly cancel. Keeping the solver lets us measure this cancellation and test the effect of changing feedback with the nominal force held fixed.

### 两阶段各自贡献了多少？

同一套在限制轨迹上拟合的 POD，输入原粗运动时整边界误差达 834.19 μm，大偏心还多出一段几何接触。针对原粗重训总残差后误差为 109.04 μm。重训会改变回归目标、特征分布与基底，后一个对照衡量替代流程。三条开发轨迹各有一次几何接触，边界点和时间帧高度相关，独立工况数为三。[同一恢复器](cc/predict.py#L62) · [逐例事件](cc/fit120_motion_n120.csv) · [算术均值](cc/motion_means.csv)

> With one fixed POD reconstruction, mean boundary RMS errors were 834.19, 243.33, 136.78 and 27.48 µm for the uncorrected, nominal-only, feedback-only and combined runs. On the combined trajectories the lift alone already detected all three geometric intervals. Adding the learned residual reduced the number of misclassified samples from seven to two and the mean separation-time error from 4.67 to 1.33 µs. These results concern three interpolated offsets and the sampled polygonal gap.

### 参考边界抽稀会改变几何接触结论吗？

表 2 和表 3 均用 1197 帧、每盘 96 点。表 3 的分段标准取自参考，所有输出共享同一掩码。为单独评估参考抽稀，重跑三例至 902 μs，记录完整 480 点。比较两个参考时均使用每例 0–900 μs 的 451 帧。原生接触时程的共同前缀与共点状态完全一致。[逐例评分](cc/impact_scores.csv) · [完整边界记录](cc/impact_trace.py) · [核对程序](cc/impact_scores.py)

> We repeated the n120 impacts with all 480 boundary nodes per disk in the observer. We kept the predictions fixed and evaluated both reference polygons at the same 451 times per case from 0 to 900 µs. Changing the reference from 96 to 480 vertices changed the mean gap RMS error from 640.56 to 638.60 µm for the lift and from 44.12 to 45.77 µm for the reconstruction with feedback. All three reconstructed intervals ended at 856 µs, one sample before separation on the full polygons. The n24 solution missed one sample in total and the reconstruction missed three.

> In the full records we also checked whether errors outside contact dominate the result. At the largest offset with the nominal force alone, reconstruction reduced the gap RMS error during reference contact from 717.79 to 97.02 µm. The full-record error increased from 429.99 to 589.36 µm. Samples from the first separated frame after impact onward accounted for 99.1% of the squared reconstruction error in that run.

### 比中等网格直接求解好在哪里？

共同参照 n120 时，n24 原生冲量误差显著更小。n24 与 n120 同时改变时间步、网格和接触离散，差值不能单独给出空间收敛阶。另把训练参考从 n24 换至 n120，整边界误差从 84.23 降至 27.48 μm，原生力 RMS 却从 3577 升至 3913 N。两条训练路线共享开发集。[运动](cc/motion_means.csv) · [载荷](cc/force_means.csv) · [读出误差分项](cc_load/README.md)

> Against n120 the n24 simulation gave mean boundary and gap errors of 87.50 and 114.94 µm. The reconstructed n6 results were 27.48 and 49.58 µm. For native contact the corresponding planar impulse errors were 0.014 and 2.143 N·s. Applying the n24 contact rule to sampled n120 positions already produced impulse errors of 1.041–1.061 N·s on the 2 µs grid. The output force therefore depends on the contact discretization as well as the recovered displacement.

### 数学分析能保证什么？

固定延拓的质量投影下界针对体域离散范数。附录 D 的迹估计另计插值差和配对偏移。圆盘的弦上位置按材料参数选取。以 N320010 的第一条粗边为例，材料分数 0.5 处的归一弧长约 0.52717，两种位置在弦上相差约 638 μm。这个数衡量两种配对的差异，预测误差仍按同一套材料点计算。[配对实现](../main74_check_20261224/recovery/rebuild.py#L41) · [网格坐标](../../runtime/arxiv_closeout_20261224/cc/N320010/input24/mass_project.dat) · [初始偏移](cc/predict.py#L23)

将导数与几何特征全部删去，双圆盘三例平均边界误差从 27.48 变为 27.89 μm，间隙从 49.58 变为 52.22 μm，分类仍错两帧。传播式按所选增益对应的实际余项成立。冻结内部状态并令余项为零的排序需要另外验证。支承峰值上界还需控制每个分箱两端的跟踪动量差、限制所致的动量差以及箱内其他外载冲量差。[投影命题](main.tex#L352) · [动量与峰值界](main.tex#L491) · [迹估计](main.tex#L1475) · [特征消融](cc/motion_means.csv) · [反馈开关试验](w01_scores.csv)

> The projection bound concerns the mass-weighted displacement error for a fixed prolongation. On an arc we retain the discrepancy between the continuously paired interpolant and its sampled trace. The curvature estimate for equal arc fractions needs an extra term when the chord fraction comes from a material coordinate. We compute the disk offsets directly from the paired coordinates.

> For a bin of width τ, endpoint bounds on momentum tracking and transfer errors, together with a bound on the error in other impulses, give a peak error bound of [2(ηₜ + ηᵣ) + ηₒ]/τ. These bounds require information about the reference solution. We use the identity to interpret the observed errors. The propagation identity retains a history-dependent remainder that can contain first-order contributions. Omitting it gives a local screening model whose ranking can change at a contact switch. Our experiments evaluate fixed gains. Prospective validation of the ranking against full-horizon task tolerances remains open.

### 数学递推是否足以选取增益？

增量应力实现的切线取决于历史量如何冻结。每次扰动恢复同一更新前状态，独立扰动一个位移或传入速度分量。即使两种实现沿相容轨迹给出相同的力，固定历史做偏导时得到的刚度项、速度项也可能不同。实际余项保留这部分差异。[切线与余项](main.tex#L709)

> A displacement-based elastic term contributes the assembled stiffness to the displacement derivative with the sign convention in the paper. An incremental implementation using the incoming velocity can put that same stiffness, multiplied by the previous step length, in the velocity derivative. Retaining the residual makes the propagation identity exact for either implementation. Dropping it for screening requires a separate check in free simulations.

### 滚轮的峰值为何能差三个数量级？

图 7、8 的 [76,88) ms 窗涵盖接近凸起和上坡。轮毂由 x = −35.16 mm 到 −12.78 mm，凸起顶点在 0。整段积分到 90 ms 也只到约 −9.05 mm，论文限定到达目标时刻和指定窗口的精度。[原生记录](w01_readout/audit.json)

64 条弦固定时改用细积分点及参考长度仍得 81.58 kN，保留细轮缘换粗规则则为 69.27 N。相同材料位置的偏移投影到粗高斯点对应的道路法向。按施力时刻归箱，名义力跨箱施加时按交错速度时间段的覆盖比例混合。自由积分中换至 256 边的同时重新反算和拟合，单独隔离当前几何靠规定运动试验。两速度配仿射趋势时速度权重为 0.4 和 0.6，证据范围为 1.865 m/s 开发速度。[交叉试验](load_review.md) · [自由积分配对](w01_load/thin_review.py) · [细分箱](w01_readout/README.md)

> At a common material point the 64-edge chord penetrated 122.75 µm and the fine rim penetrated 3.91 µm. These depths lie on different branches of the pressure law. In the free 64-edge run, the vertical contact, nominal and feedback impulses were +492.112802, −491.563862 and +0.003931 N·s. Their near cancellation gives a useful vertical impulse estimate, while the contact force applied to the road retains its full magnitude. On 256 edges adding the corrections increased the vertical RMS error from 1.014 to 8.365 N in 1 µs bins.

### 换一个分箱起点，轮例的峰值结论还成立吗？

原文以 76 ms 为首箱起点，100 μs 均力峰偏高 3.25%。仅报这一数值会漏掉起点敏感性。图 7(e,f) 用同一组轨迹遍历 1 到 100 μs 的整数箱宽及每种箱宽的所有整微秒起点。每箱的粗细动量增量差用质量和速度另算。5050 组比较中，64 边支承力估计误差乘箱宽与动量增量差的最大绝对残差小于 8×10⁻¹⁶ N·s。[逐箱宽结果](w01_readout/clock_sweep.csv) · [独立动量核验](w01_readout/clock_sweep.py)

> At a width of 10 µs, varying the bin origin changes the peak bias of the 64-edge estimate from +29.95% to +72.50%. At 100 µs the range narrows to +1.95% through +4.12%. On the 256-edge trajectory, the native vertical force has lower RMS error than the estimate at every width and origin tested. All comparisons reuse the same crossing.

### 足垫是否使用了留出轨迹的接触时刻？

从十档训练的接触事件、运动样本和反算冲量重跑八折留一。事件 6 项、补力和运动各 15 项的排序与冻结记录吻合。三个模型均选中 0.15°，运动和冲量都选保留全部五事件。查询预测与三路 C52 推进先于留出 F16 生成。此次脚本与冻结源码的 SHA-256 不同，按原工况选项得到两角冻结预测的数值复现。[复拟合记录](pad_training/audit.json) · [核验程序](pad_training/audit.py) · [角度留一](../../runtime/arxiv_closeout_20261224/padthr_c52_holdout/model/whole_angle_loo.json) · [冻结设置](../../runtime/arxiv_closeout_20261224/padthr_c52_holdout/model/model_receipt.json) · [执行顺序](../../runtime/arxiv_closeout_20261224/padthr_c52_holdout/scripts/threshold_active_holdout.py#L291) · [逐事件核验](pad_load/events.csv)

> We predicted five timing anchors from the training angles. The predicted intervals of shared support were [67.065, 70.194) and [68.464, 73.400) ms. We generated the held-out F16 solutions after the coarse runs and used their intervals [67.0, 70.2) and [68.4, 73.4) ms for scoring every method. Whole-foot peaks use all 740 bins, including flight.

> We repeated selection and prediction from the ten compact training records. All three rankings agreed with the archive. The predictor source differs from the version recorded at freezing. Across both queries the maximum differences from the frozen nominal force and moment were below 2 × 10⁻⁹ N and 5 × 10⁻¹¹ N m, respectively.

### 前掌载荷损失是否源于 GP 外推、PD 或错误的事件预测？

十个训练角逐角用本角的反算标签自由推进，关闭反馈。原版验收要求回放通过物理检查且局部位移、速度在三窗均改善。十档均通过，另行统计的双垫载荷联合判据十档均失败。该结果来自归档回放评分。独立复算了原粗板系位移、速度 30 组时窗，训练开环原生力逐步记录未包含在紧凑包中。[评分与验收](../../runtime/arxiv_closeout_20261224/review_ce06d8f/padthr_c52_holdout/scripts/threshold_active_case.py#L135) · [三窗逐角分数](pad_training/training_scores.csv) · [反算处理](../../runtime/arxiv_closeout_20261224/review_ce06d8f/padthr_c52_holdout/scripts/threshold_f16_target.py#L98)

> The loss occurs before fitting. In ten free training runs each angle received its own binned inverse loads with feedback off. The shared-support velocity RMS error fell from 227.15–235.97 to 0.44–6.47 mm/s. The heel force RMS error decreased from 11.09–13.81 to 2.21–2.90 N, while the forefoot error increased from 3.63–5.11 to 107.28–231.37 N. The training acceptance rule required physical checks and motion improvement. The separate joint load criterion failed in every case.

### 足垫是否仅因离散参数不一致而失效？

每个从节点沿用相同罚刚度，单位长度的采样数量却变化 16 倍。F16 两档实际步长约 0.235–0.245 μs，符合 0.4 μs 上限。归档的早期检查要求与上限完全相等，因此把这两例标成未通过。[F16 原步长判据](../../runtime/arxiv_closeout_20261224/padthr_c52_holdout/scripts/threshold_active_fine.py#L99)

冻结数据可检验相对于 F16 的预测差和固定运动下的节点抽稀效应。改变罚权重后须重新积分，现有证据不能推出真实接触压力或网格收敛。[静压试验](pad_cards/README.md) · [固定轨迹抽稀](pad_geometry/README.md) · [节点及边内间隙](pad_geometry/geometry.json)

> The per-node penalty makes the aggregate stiffness sensitive to sampling density. On the recorded F16 motion, retaining the shared nodes gave 6.338% and 6.353% of the full elastic impulse estimates. At 19.75° and 68.7 ms the two C52 nodes had positive vertical clearances of 19.33 and 18.17 µm, both within the 20 µm penalty gap. The straight edge between them intersected the bump by 0.273 mm. We use F16 as a discrete reference and restrict the sampling comparison to recorded positions.

### 分箱峰值很准，能否直接用于判定接触和分载？

支承估计有一致端点权重下的动量依据，分区还需跨界内力。两条留出轨迹上事后评价整足估计，原始 100 μs 峰值偏差 +0.631%、+0.586%。按 200、500、1000 μs 重分箱并遍历整箱起点的 34 次比较复用同一对轨迹。最差绝对偏差为 0.474%，只反映继续平均的敏感性。19.75° 下，实加名义力和反馈与原生力须在同一箱相加后再找峰。PD 峰所在箱原生 36.7551 N、名义 340.1715 N、反馈 1.7567 N，原生自身峰值在 4.4 ms 后。[分箱复核](load_output/peak_sensitivity.csv) · [分区误差及离地误报](readout_review.md) · [分力表](load_output/scores.csv)

> The estimated whole-foot peaks were 0.1 and 0.6 ms late at 18.25° and 19.75°, respectively. At the steeper angle the error in one 100 µs bin reached +20.92 N. The estimate reached at least 2 N in 15 of 428 and 12 of 460 bins with zero reference support. None of these bins were consecutive. Forefoot and heel impulse errors were both positive at each angle and the plate correction nearly canceled their sum. We therefore evaluate load sharing and contact timing separately.

### 硅胶反力是否使用了查询真值？

上表面反力匹配只用训练解，查询输入为偏置与深度。首轮先冻结预测，再生成查询细解。查看原评分后，追加只投影的第一阶段消融。相同训练集、GP 权重、PD 增益和接触律下逐组反演并拟合，24 条预测全部固定后重新评分。原两组 16 条时程共 19,216 个采样值逐点一致。八例在投影和匹配后均逐次改善。表 4 检验训练目标，图 6 另行固定轨迹检验表面恢复。[表 4](examples.tex#L106) · [复算程序](palp_targets.py) · [逐例结果](palp_targets.json) · [目标构造](../original_twostage_20261224/palp/run.py#L99) · [冻结与回放](../../runtime/original_twostage_20261224/palp/freeze.json) · [表面验证](surface_check.csv) · [逐边核验](palp_contact.json)

> Only training reactions enter the surface adjustment. The original predictions were frozen before the reference runs. After inspecting those results, we added a projection-only control and recomputed all 24 first-stage predictions before rescoring. On six interpolations the mean relative error in the native vertical reaction fell from 74.602% at common nodes to 6.577% with projection and to 1.126% with reaction matching. The corresponding errors on two offset extrapolations were 79.115%, 11.078% and 3.315%. Most of the reduction occurred at the projection step.

> We also changed the output surface while holding the integrated motion fixed. On the six interpolations local reconstruction reduced displacement error from 3.854% to 0.288% while increasing the reaction error evaluated on the surface from 1.126% to 3.594%. Across 192 material edges the time RMS of the sum of absolute errors fell from 2.272 to 0.572 N on average. The RMS of the signed sum rose from 0.072 to 0.225 N. The Q4 errors canceled more strongly in every case.

### 关节对照能支撑多大的结论？

固定行程库的 21 个训练速度排除了四个指定留出档。归档报告最初两档 4.125 和 5.375 rad/s，曾用于七档与 21 档拟合的比较。另两档 4.3125、5.1875 rad/s 未见这组配对结果。两路名义冲量文件相同，求解器输入表间隔不同。两条 F3 和 4.125 原粗的完整轨迹缺档，120 个与 F3 对照的 RMS 指标由两份评分表交叉核验。其余五条时程独立积分，净角冲量误差与原记录相差小于 5×10⁻¹⁷ N·m·s。[逐窗分数](joint_review/joint_scores.csv) · [核验](joint_review/audit_joint.py) · [归档说明](mechanical_cases.md#ejs01-星形弹性关节)

> Both configurations used the same archived nominal impulses at 2 µs spacing. The input tables had spacings of 2 µs for the nominal run and 1 µs with feedback. We therefore compare the configurations as recorded. At 5.375 rad/s the torque RMS error with and without PD was 192.81 and 212.15 mN m with seven training speeds, and 113.42 and 107.81 mN m with 21. We used the same two queries in this earlier comparison.

> In the 21-speed fit, both full-record torque errors favored zero gains. Within the 15 ms windows around the change of loaded faces, the local velocity errors favored feedback at both speeds. The 1152-node boundary results use a separate linear reconstruction trained on four histories. It improved displacement and slightly increased velocity error on all four corrected trajectories. It acts after integration.

[七档与 21 档对照](../../runtime/arxiv_closeout_20261224/review_ce06d8f/ejs01_star_joint/run_archive/speed_5p375/comparison_7_vs_21.json) · [边界恢复](joint_boundary.csv) · [模型与评分核验](joint_boundary.py)

## 前轮审稿留档

此前对正文范围的判断适用于固定求解器内的消融。直接预测的同数据比较留作下文备答，报告时给出输出、训练集、评分域及窗口。现有实验支持讨论反馈和恢复对指定量的影响，积分带来的精度、效率和泛化优势均需独立比较。[主稿](main.tex) · [归档对照](cc/README.md) · [复算范围](README.md)

### W01 可写到哪一步

**在 1.865 m/s 的 C64R1 重建例中，固定两供体 F2 名义力表、0.5 μs 积分步长、1 μs 反馈刷新和一组增益，四种带名义力的开关组合中只有 P 与 D 同开完成 90 ms。** 未施加修正的粗模型同样完成。F2 供体为 1.850、1.875 m/s，查询速度已多次用于开发。名义力 2 μs 分箱，跨箱的速度更新按物理重叠取权。启用时 $k_p=8.2\times10^9\,\mathrm{s}^{-2}$、$k_d=1.28\times10^5\,\mathrm{s}^{-1}$，停用时相应增益取零。原有仅补力及 PD 配对加上本次仅 P、仅 D 两次补跑，四路重启、求解器、积分控制和接触输入指纹一致。[拟合 3–23 行](../../runtime/w01_regenerated_f2_20261221/models/speed_1p865/models/fit_receipt.json#L3) · [输入复核 18–49 行](w01_terms.py#L18) · [工况历史](mechanical_cases.md#L29)

| 名义力上的反馈 | 已施力步数 | 末帧观测 ms | 末次施力 ms | 结束状态 |
|---|---:|---:|---:|---|
| 无 | 166428 | 83.213 | 83.2135 | 随后触发原生时钟检查，下一计划时刻约 83.214 ms |
| 仅 P | 44735 | 22.367 | 22.3670 | 预载期 22.3675 ms，穿透 178.17 μm 触发保护 |
| 仅 D | 161384 | 80.691 | 80.6915 | 接近凸起时 80.6920 ms，穿透 162.81 μm 触发保护 |
| P 与 D | 180000 | 89.999 | 89.9995 | 90 ms 正常完成 |

两次穿透保护阈值均为 160 μm，退出码 88。仅名义力的退出码为 89。报错来自循环编号、有限时间、预定时刻及步长的联合检查，失败步本身缺逐项诊断。83.214 ms 是按末次施力加一步算出的计划时刻。此前轮缘误差已明显增大。退出原因的记录仅支持表中判定，具体失稳根因仍待定位。[原两路 101–205 行](../../runtime/w01_regenerated_f2_20261221/rollouts/campaign_reaudited.json#L101) · [新增两路 35–157 行](w01_runs.json#L35) · [P 保护 2 行](../../runtime/arxiv_closeout_20261224/w01_terms/p_only/contact_failure.csv#L2) · [D 保护 2 行](../../runtime/arxiv_closeout_20261224/w01_terms/d_only/contact_failure.csv#L2) · [时钟与跨箱 119–140 行](../../code/Coarse-to-Fine/c2f/feedback/w01/runs/w01_pure_inference_engine_20261215_r01/autonomous_gp_c64r1_generated.hpp#L119)

### 实际施力与增益复核

- 外层 JSON 的 “gains” 为写入通用配置的两个零值，GP 接口要求该字段置零。“observed_feedback_history” 只检查特定 CSV 是否存在。原生模型从 48 字节头读出 $\beta_q=-k_p,\ \beta_v=-k_d$，对“当前减参考”的位置和旧半步速度差乘以相应系数与节点质量。轮缘 128 坐标接受反馈，轮毂竖向仅取名义力。原始显式模型中的附加偏置已在这组配对试验前清零，三条反馈路线持有相同参考，每两步更新。原生代码生成时还插入了反馈开关。[配置写出 208–210 行](../../code/Coarse-to-Fine/c2f/feedback/w01/run_reference_feedback.py#L208) · [状态字段 300–302 行](../../code/Coarse-to-Fine/c2f/feedback/w01/run_reference_feedback.py#L300) · [原生读取 32–61 行](../../code/Coarse-to-Fine/c2f/feedback/w01/runs/w01_pure_inference_engine_20261215_r01/gp_feedback_c64r1_generated.hpp#L32) · [开关与公式 22–52 行](../w01_pd_replacement_20261220/native/prepare_hook.py#L22) · [清零 32–53 行](../w01_pd_replacement_20261220/regenerate/run_matched_rollouts.py#L32)
- 独立读取三组模型，去掉头后 SHA-256 均以 58871af78b702266 开头，90000 行附加偏置全零。逐步从 176 段 Wendland 系数、状态观测、模型参考和质量重算 129 个分量，核对原生施力记录。P、D、PD 各自有效时段内反馈单分量最大绝对值约 4890.00、7801.97、9.56 N，三组总施力重算的最大绝对差为 $1.46\times10^{-11}$ N。仅名义力差约 $3.40\times10^{-7}$ N，与原生加力记录的舍入量一致。有效时长和运动状态均有差异，这些峰值只用于确认各项实际启用。[原生与逐步核验 69–94 行](w01_runs.json#L69) · [130–155 行](w01_runs.json#L130) · [原两路舍入与施力 117–176 行](../../runtime/w01_regenerated_f2_20261221/rollouts/campaign_reaudited.json#L117) · [核对公式 86–149 行](../w01_pd_replacement_20261220/regenerate/run_matched_rollouts.py#L86)

### 评分窗口与结论边界

- 从原始观测与逐步接触记录独立重算了评分表 13 行、每行 8 项指标。64 个外圈共点按 1 μs 采样，F2 旧半步速度线性提前 0.125 μs 与粗步对齐，保留初始速度。原粗加四条修正路线的共同完整微秒窗为 [0, 22.367) ms。评分窗前段 [76, 80.692) ms 只涵盖到达该窗的原粗、仅补力、D 和 PD 四条路线，位移 RMS 依次为 140.568、1371.724、138.258、0.694 μm，速度为 151.67、3938.79、2584.65、33.71 mm/s。P 在预载期就已退出。[时层与窗口 30–66 行](w01_scores.py#L30) · [评分 2–14 行](w01_scores.csv#L2)
- 整个 [76, 88) ms 只有原粗和 PD 完成。轮缘位移 RMS 为 247.729、1.126 μm，速度 RMS 为 161.56、23.03 mm/s。原生竖向接触绝对峰值为 227.83 N、81.89 kN，F2 为 61.99 N。平面接触冲量误差范数由 0.0168 增至 507.51 N·s。计入实际补力后的 C64R1 竖向冲量为 0.552872 N·s，接近 F2 的 0.552952 N·s。100 μs 合计峰值为 62.79 N，缩至 1 μs 则为 171.83 N，另有 305 个负值箱。早期验收的 76–78.916 ms 前缀含另一条实时恢复力路线，4352 点全场评分另列。[当前外圈与载荷 2–11 行](w01_scores.csv#L2) · [两种箱宽复核](w01_readout/README.md) · [旧全场 17–38 行](../w01_pd_replacement_20261220/ACCEPTANCE.md#L17)
- **历史精度补证。** 已在输入校验脚本找到 20 档速度列表，覆盖 0.5–3.0 m/s，1.865 位于 1.805 与 1.9 之间。该版本同速三路均到 90 ms。越障窗 64 个外圈共点位移 RMS 原粗、仅补力、加 PD 为 247.8、5863.7、18.8 μm。两条补力路线均用 0.5 μs，原粗 0.25 μs。评分出自历史汇总，原冻结运行件仍缺。33 档的 79.685 ms 早停也应另标版本。[速度常量 26–27 行](../../code/Coarse-to-Fine/c2f/feedback/w01/w01_native_propagation_inputs.py#L26) · [归档情况 39–52 行](mechanical_cases.md#L39)
- **足以推翻普遍必要性的反例。** 同一查询、同一 C64R1，改由 C64R4 供体生成名义力后，关闭 PD 亦能完成。该组开 PD 后速度 RMS 从 222.33 降至 68.82 mm/s，但 XY 接触冲量向量误差由 0.00199 增至 0.02447 N·s。本稿 C256R1 网格使用本格标签，仅名义力也完成了无扰动工况。旧 27 档四速度资料缺对应仅补力支，只能用于运动和冲量诊断。[C64R4 42–55 行](../w01_pd_replacement_20261220/ACCEPTANCE.md#L42) · [C256R1 输入复核](load_review.md#L60) · [27 档 102–112 行](../w01_pd_replacement_20261220/ACCEPTANCE.md#L102)

EJS01 固定行程 21 训练档的两例正好与 W01 形成条件对照。4.125、5.375 rad/s 从动轴全程速度 RMS 仅补力 6.917、4.794，加 PD 12.614、13.537 mrad/s。它们支持按任务检查零增益。PADTHR 共载窗关 PD 时原生前掌反力 RMS 误差已为 135.01、225.76 N，开 PD 后为 135.18、228.17 N。加上各轨迹的前掌实加补力后，载荷估计的对应 RMS 误差为关 PD 4.25、4.94 N，开 PD 4.14、5.08 N。全程竖向反馈冲量分别为 +0.00385、+0.01567 N·s。[关节误差 5–11 行](joint.csv#L5) · [足垫冲量](pad_diagnosis.md#用冲量核实支承去向) · [分区读出](load_output/scores.csv)

## 英文备答（按问题选用）

**论文究竟检验什么？**

> We study a coarse FE solver with a learned force correction. We test feedback with the nominal force history fixed. To assess reconstruction, we vary the surface output on one integrated trajectory. These paired comparisons identify the effects of the two interventions within this solver.

**何时必须开启 PD？**

> At 1.865 m/s we held the F2-based force table and the 0.5 µs integration step fixed. Of the four gain combinations tested, only the full PD pair reached 90 ms. Removing D triggered the penetration limit during preload at 22.3675 ms. Removing P triggered it during approach at 80.692 ms. With both gains zero, the solver last applied the force at 83.2135 ms and failed its clock check on the next step. The uncorrected model also finished. Separately tuned single-term controllers remain untested.

**是否同时修好了接触力？**

> The C64R1 feedback run reached the target time with a peak vertical contact force of 81.89 kN. The F2 reference peaked at 61.99 N. A prescribed-motion probe also produced a large coarse contact force. Adding the applied corrections gives a vertical impulse within 0.016% of F2 over the approach and ascent window. This sum peaks at 62.79 N in 100 µs bins and at 171.83 N in 1 µs bins, with 305 negative bins at the finer resolution. On C256R1 with feedback the same addition increases the 1 µs force RMS error from 1.014 to 8.365 N. [Wheel load comparison](w01_readout/README.md)

**为什么没有直接预测基线？**

> The paper asks how feedback and reconstruction affect an existing FE rollout. Direct prediction is a relevant alternative when the prescribed inputs are available over the full horizon. In a separate archived wheel comparison with 27 training speeds, mean displacement errors over the scoring window across four speeds were 16.78 µm for linear interpolation, 42.80 µm for direct GP prediction and 44.80 µm for the feedback rollout. We limit our claims to the paired interventions within the FE solver.

上段的四个速度是 0.75、1.35、2.35、2.75 m/s。若审稿人追问两供体重建自身的直接基线，应优先给出下段同工况对照。两个批次的评分域分别是外圈 64 点与全场 4352 点。[27 档 102–109 行](../w01_pd_replacement_20261220/ACCEPTANCE.md#L102) · [两供体全场 17–38 行](../w01_pd_replacement_20261220/ACCEPTANCE.md#L17)

> With the same two F2 training speeds, direct linear interpolation gave a full-field displacement RMS error of 0.76 µm over 76–88 ms at 1.865 m/s. The feedback rollout gave 108.90 µm. The force-only run ended within that interval. This comparison favors interpolation for the prescribed wheel motion.

**参考本身是否已经足够准？**

> In silicone indentation we also passed the predicted coarse reference through the same local reconstruction. Across the six interpolation cases, the mean relative velocity errors were 2.104% for the predicted reference and 2.105% after integration with feedback. Across the two offset extrapolations, the corresponding errors were 2.495% and 2.561%. These results give no evidence of a velocity advantage from integration for this loading family.

这组采用逐例相对范数的算术平均。平方项分解表另取逐例归一化平方后的均值，二者不能直接互换。若讨论轴相位，关节直接 GP 在按从动轴相位对齐后得到 4.7225、3.2807 mrad/s。若讨论触探力，双线性单独预测力与用输出表面重算力的六例均值分别为 0.121%、5.089%。说明预测对象和相位定义后再回答。[触探各路径 9–23 行](../original_twostage_20261224/palp/README.md#L9) · [轴相位对照 2–5 行](joint_phase.csv#L2) · [触探输出 2–55 行](surface_check.csv#L2)

## 前轮双圆盘与载荷备答

**双圆盘主例能否说明需要先积分？**

> We restricted the paper to the behavior of a retained coarse FE solver. The six training and three development offsets also support a comparison outside that scope. With the same n120 histories a GP fitted to fine boundary displacements gives a mean planar RMS error of 11.53 µm, compared with 27.48 µm for the integrated and reconstructed result. Passing the predicted coarse reference through the same reconstruction gives 27.05 µm. A GP trained on the fine contact resultant itself gives still smaller load errors on these interpolations. Our tests do not establish an accuracy advantage over direct prediction.

同一 2 μs 时钟上，直接 GP 位移进 n24 接触的三例 XY 力 RMS 误差为 953.3、846.5、2851.7 N，两阶段输出同算子为 1218.8、1255.6、2226.4 N。若直接对细接触力做 GP，三例仅 0.258、0.115、6.388 N。该基线须明确训练对象、平滑的单参数插值和试验身份。正文的内部消融只覆盖了保留粗积分的流程。[双圆盘](cc/README.md) · [离线重算](cc_load/README.md) · [直接力诊断](cc/load_split_n120.csv)

**载荷为何应独立评价？**

> The inferred correction is the residual of the entire nodal balance. It can counter excessive contact on a wheel or supply momentum missing from an impact. At the largest development offset the horizontal impulses on the second disk were +15.366 N·s from contact, +3.157 N·s from the nominal correction and −0.012 N·s from feedback. The fine contact impulse was +18.738 N·s. We score the force recomputed from the output surface separately.

**两条足垫记录能否把缺口都归因于接触点数？**

> The archived feedback runs lose 1.64996 and 1.72619 N·s of native forefoot impulse. The extra heel impulse offsets about 7% of each loss. In controlled compression, selecting four nodes on either mesh gives 10 N, while retaining 64 on the fine mesh gives 160 N. We then evaluated the elastic penalty along the recorded fine trajectories. Keeping only the nodes shared with C52 retained 6.338% and 6.353% of the estimated impulse. At 19.75° during shared support, switching the retained nodes to the recorded C52 feedback trajectory reduced the estimate by a further 21.25%. These estimates hold the sampled trajectories fixed. [Contact geometry](pad_geometry/README.md)

只开名义补力的两档中，名义项占两垫总缺额的 99.86% 和 99.92%。19.75° 的 PD 路径若把原生前掌力乘 16，共载 RMS 误差仍为 49.84 N。若将前掌实加名义力与反馈力计入前掌载荷估计，共载 RMS 误差为 5.08 N。该估计在部分前掌离地箱仍有正负波动。论文中应标明原生接触、合计载荷估计及分箱宽度。[足垫复核](pad_review.md) · [读出与离地误报](readout_review.md#峰时局部假峰与离地误报) · [W01 原生载荷复核](load_review.md) · [W01 越障反例](w01_readout/README.md)
