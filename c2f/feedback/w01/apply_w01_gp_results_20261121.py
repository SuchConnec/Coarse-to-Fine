"""Insert the completed 90 ms GP feedback results in the original W01 handoff."""

from argparse import ArgumentParser
import os
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parent.parent
W01_BEGIN = b"<!-- W01_STATUS_20261118_BEGIN -->"
W01_END = b"<!-- W01_STATUS_20261118_END -->"
PLAN_BEGIN = b"<!-- W01_GP_FEEDBACK_PLAN_20261120_BEGIN -->"
PLAN_END = b"<!-- W01_GP_FEEDBACK_PLAN_20261120_END -->"
RESULT_BEGIN = b"<!-- W01_GP_CLOSED_LOOP_20261121_BEGIN -->"
RESULT_END = b"<!-- W01_GP_CLOSED_LOOP_20261121_END -->"
OLD_STATUS = "目前没有完成 W01 的 GP 训练或在线验证。".encode("utf-8")
NEW_STATUS = ("W01 已完成同工况 GP 训练、90 ms 参考反馈对照和移除在线真名义力表后的自主运动对照。"
              "当前多工况闭环和相同条件提速待验证。").encode("utf-8")


NOTE = r"""<!-- W01_GP_CLOSED_LOOP_20261121_BEGIN -->
#### 90 ms 闭环结果与状态反馈实现（2026-11-21）

**同真名义力对照已完成。** 固定无调整 F2 目标、粗初态、0.5 µs 积分、2 µs 真名义力和每 1 µs 重算反馈。固定力组于 78.2165 ms 触发穿透保护。直接读取 F2 的参考 PD 与携带离线相位偏置的线性核 GP 反馈均正常完成 90 ms，128 个共有自由轮节点相对 F2 的位置 RMS 约 1.10 nm，交错速度 RMS 约 0.001137 m/s。 [同真名义力评分](F:/Coarse-to-Fine/W01-C2F/feedback_gp_90ms_01/offline_motion_score.json)

**撤掉在线真力表的对照已完成。** 两组从同一粗状态起步，使用同一名义力 GP、0.5 µs 积分和 2 µs 名义力区间，反馈每 1 µs 重算并保持两个积分步，未注入额外速度脉冲。两路原生施力审计均确认名义力来自 GP 预测，F2 轨迹用于事后评分。共同窗口 0–78.084 ms 共 78,085 个观测帧，按 128 个共有自由轮节点计误差。 [求解状态与模型哈希](F:/Coarse-to-Fine/W01-C2F/autonomous_gp_90ms_01/status.json) · [运动评分](F:/Coarse-to-Fine/W01-C2F/autonomous_gp_90ms_01/offline_motion_score.json)

| 在线施力 | 原生推进结果 | 共同窗口位置 RMS | 共同窗口速度 RMS |
|---|---|---:|---:|
| 名义力 GP | 78.0845 ms 穿透 164.94 µm 触发 160 µm 保护，156,169 个施力步 | 38.45 µm | 0.7301 m/s |
| 同一名义力 GP + 状态反馈 | 正常完成 90 ms 和 180,000 步，最大穿透 132.13 µm | 1.09 nm | 0.000813 m/s |

反馈组在整个 90 ms 内的位置和速度 RMS 为 1.15 nm 和 0.001137 m/s。此处验收共有节点运动，接触几何精度和相同输出口径的提速仍需单独评估。名义 GP 用同工况的 2 µs 名义力标签拟合，45,000 个区间的力 RMSE 为 0.000647 N。76–90 ms 留出离散单区间或连续 8 µs 缺口时，力 RMSE 分别为 217.6 N 和 1593.5 N。 [名义力训练收据](F:/Coarse-to-Fine/W01-C2F/autonomous_gp_90ms_01/nominal_training.json) · [自主求解入口](../w01_feedback_v01/run_w01_autonomous_gp.py)

**状态反馈的实际实现。** 每个自由轮节点的 XY 分量分别计算。用同一时刻的 F2 投影位置 $q_i^*$ 和旧交错速度 $v_i^{-*}$ 给归档粗轨迹打 PD 加速度标签 $a_i^T=-k_p(q_i-q_i^*)-k_d(v_i^--v_i^{-*})$，增益为 $8.2\times10^9\,\mathrm{s^{-2}}$ 和 $1.28\times10^5\,\mathrm{s^{-1}}$。同一自由度、同一时刻以稳定粗轨迹 $(q_{a,i},v_{a,i}^-)$ 为锚，取位置、速度和教师加速度之差。教师差中的 F2 项抵消，剩余斜率可由线性核 GP 从三个同工况回放的 384 个标量样本拟合。学得共享斜率 $\beta_q=-8.1999999266\times10^9\,\mathrm{s^{-2}}$、$\beta_v=-1.2800000622\times10^5\,\mathrm{s^{-1}}$。部署模型按相位预存粗锚和其 F2 派生教师值 $b_i(t)=a_i^T(q_{a,i},v_{a,i}^-;t)$，共 90,000 行。在线从当前粗解读 $q_i,v_i^-$，输出
$
F_i^{\rm fb}=m_i\bigl[b_i(t)+\beta_q(q_i-q_{a,i})+\beta_v(v_i^--v_{a,i}^-)\bigr].
$
求解器把此力加到当前名义力并自行积分。两条斜率恰等于教师增益的负值时，代入 $b_i$ 后锚点消去，整式等价于跟踪同工况 F2 的 PD。此次两组对照同时切换了 $b_i$ 和实时偏差项，运动收益归于整套反馈。若需单独归因实时状态项，第三组在同一名义 GP 上只加 $m_i b_i(t)$。 [教师、拟合与导出](../w01_feedback_v01/run_gp_feedback_pilot.py) · [原生在线反馈](../w01_feedback_v01/gp_feedback.hpp)

**多工况待验证。** 固定拓扑先变化一个工况参数，如入障速度，按整条工况留出。对新工况须由训练工况预测名义力及反馈目标信息，例如把反馈写成 $m_i[\beta_q q_i+\beta_v v_i^-+\gamma_i(t,c)]$ 后学习工况 $c$ 下的截距 $\gamma_i$。相位由时钟、已知输入或粗网格在线可测信息确定，留出工况 F2 用于最终评分。共享增益只是候选，状态反馈对新工况的稳定效果由闭环实际检验。

<!-- W01_GP_CLOSED_LOOP_20261121_END -->

"""


def update(original):
    if any(original.count(anchor) != 1 for anchor in (W01_BEGIN, W01_END, PLAN_BEGIN, PLAN_END)):
        raise ValueError("Expected one W01 status block with the existing GP plan")
    start = original.index(W01_BEGIN)
    end = original.index(W01_END)
    plan = original.index(PLAN_BEGIN)
    finish = original.index(PLAN_END)
    if not start < plan < finish < end:
        raise ValueError("Unexpected W01 GP plan placement")
    if RESULT_BEGIN in original or RESULT_END in original:
        if original.count(RESULT_BEGIN) == original.count(RESULT_END) == 1 and (
            plan < original.index(RESULT_BEGIN) < original.index(RESULT_END) < finish
        ):
            return original
        raise ValueError("An incomplete or duplicate W01 result marker is present")
    note = NOTE.encode("utf-8")
    if original[finish - 2:finish] == b"\r\n":
        note = note.replace(b"\n", b"\r\n")
    w01_tail = original[finish:end]
    if w01_tail.count(OLD_STATUS) > 1:
        raise ValueError("Unexpected duplicate GP baseline summary")
    w01_tail = w01_tail.replace(OLD_STATUS, NEW_STATUS)
    updated = original[:finish] + note + w01_tail + original[end:]
    updated.decode("utf-8")
    return updated


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, default=ROOT / "FEM/handoff.md")
    parser.add_argument("--check", action="store_true", help="Verify the insertion without writing")
    args = parser.parse_args()
    path = args.handoff.resolve(strict=True)
    original = path.read_bytes()
    updated = update(original)
    if updated == original:
        print(f"W01 autonomous GP results are already present in {path}")
        return
    if args.check:
        print(f"W01 result insertion verified for {path} ({len(updated)} bytes after update)")
        return

    stage = path.with_name(f"w01_handoff_pending_{uuid4().hex}.tmp")
    with stage.open("xb") as stream:
        stream.write(updated)
    try:
        if path.read_bytes() != original or stage.read_bytes() != updated:
            raise RuntimeError("The handoff changed during editing or the staged bytes differ")
        os.replace(stage, path)
        if path.read_bytes() != updated:
            raise RuntimeError("Could not verify the saved W01 handoff")
    finally:
        stage.unlink(missing_ok=True)
    print(f"Updated the W01 section of {path}")


if __name__ == "__main__":
    main()
