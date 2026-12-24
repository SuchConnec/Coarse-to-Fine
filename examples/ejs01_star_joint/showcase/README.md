# 星形弹性关节成果展示

选取 21 档固定行程 GP 的两个独立留出工况，指令峰速 4.125 和 5.375 rad/s，输入峰值转角约 11.2°，NBR80，停驱观察 19.0 ms。C144 为 144 个胶体单元、1.0 μs 积分步长，F3 为 11,520 个胶体单元、250.0 ns 积分步长。两条 GP 共用冻结名义冲量，GP＋PD 反馈更新间隔为 1.0 μs。所有回放均完成。

## 动画

统一视窗、等物理间隔采样、相同播放速度与 1× 位移倍率。四路各自一个 GIF，胶体网格随归档节点运动。画面集中展示星形胶环与刚性爪。

| 工况 | 原粗 C144 | 粗网格＋GP | 粗网格＋GP＋PD | 细参考 F3 |
| --- | --- | --- | --- | --- |
| 4.125 rad/s | [GIF](animations/EJS01_speed_4p125_raw_c144.gif) | [GIF](animations/EJS01_speed_4p125_gp_only.gif) | [GIF](animations/EJS01_speed_4p125_gp_pd.gif) | [GIF](animations/EJS01_speed_4p125_f3.gif) |
| 5.375 rad/s | [GIF](animations/EJS01_speed_5p375_raw_c144.gif) | [GIF](animations/EJS01_speed_5p375_gp_only.gif) | [GIF](animations/EJS01_speed_5p375_gp_pd.gif) | [GIF](animations/EJS01_speed_5p375_f3.gif) |

[逐文件说明](animations/captions.md) · [动画核验](animations/verification.json)

## 误差与时间成本

| 工况 | 全程误差表 | 时间成本 |
| --- | --- | --- |
| 4.125 rad/s | [PNG](tables/speed_4p125_error.png) | [PNG](tables/speed_4p125_time.png) |
| 5.375 rad/s | [PNG](tables/speed_5p375_error.png) | [PNG](tables/speed_5p375_time.png) |

所有误差均相对于同工况 F3。共有 72 个胶体内部材料节点时空向量 RMS，速度使用 F3 的旧半步物理时钟。胶体变形位移和速度扣除胶环整体刚体运动。角冲量是输出侧原生接触传递扭矩的累计时间积分，覆盖仿真全程，报告累计曲线的 RMS 误差。百分比由原始精度计算，相对原粗 C144，展示保留一位小数。

4.125 rad/s 仅 GP 与显式 GP＋PD 的胶体全局位移误差分别下降 92.1% 和 91.6%，5.375 rad/s 分别下降 86.4% 和 85.2%。4.125 rad/s 的全程胶体变形速度峰值误差仍较原粗上升，分别上升 30.6% 和 31.4%。

[可复制的数值表、关键窗口 RMS 和峰值](tables.md) · [4.125 评分](accuracy_speed_4p125.json) · [5.375 评分](accuracy_speed_5p375.json) · [传递角冲量](impulse.json)

时间成本采用原归档实测，Starter 与 Engine 分列。GP 路线含文本施力卡读取与密集历史写出，细参考来自原 F3 归档。相同求解配置下的纯计算时间仍待测。 [计时来源](timing_provenance.json)

## 第二阶段细边界重建

按交接中的表示误差分解，先将粗网格运动通过固定 Q4 边形函数提升到 F3 的 1,152 个边界材料节点，再叠加学习的表示残差。星形胶环有 144 个粗细共有边界节点、1,008 个新增细边界节点。此次从已有四条固定行程 TRAIN 细网格原生历史（4.00、4.1875、5.25、5.417 rad/s）拟合星形关节专用的线性岭回归残差算子，并锁定后在两档独立整工况留出上评分。粗位移和旧半步速度共用同一个线性恢复算子。

| 工况 | 重建前后四路边界 RMS | 同一路线的第二阶段变化 | 边界峰值误差 |
| --- | --- | --- | --- |
| 4.125 rad/s | [PNG](tables/speed_4p125_boundary_rms.png) | [PNG](tables/speed_4p125_boundary_change.png) | [PNG](tables/speed_4p125_boundary_peak.png) |
| 5.375 rad/s | [PNG](tables/speed_5p375_boundary_rms.png) | [PNG](tables/speed_5p375_boundary_change.png) | [PNG](tables/speed_5p375_boundary_peak.png) |

4.125 rad/s 的仅 GP、GP＋PD 全周界位移 RMS 从 7.9、8.1 μm 降至 5.1、5.5 μm，分别进一步下降 35.2%、32.3%。5.375 rad/s 从 11.3、11.7 μm 降至 7.5、8.2 μm，分别下降 33.4%、30.2%。全程边界速度 RMS 变化小，两档 GP 与 GP＋PD 均轻微上升。真实投影粗态的独立诊断显示，表示残差在准确的粗运动输入下有明显的位移和速度重建收益。重建只作为当前粗轨迹的输出算子，四条原生路线的运动轨迹与传递扭矩评分取自原始积分。

[边界重建试验及复现说明](boundary/README.md) · [冻结训练收据](boundary/frozen.json) · [逐窗完整精度 JSON](boundary/summary.json)
