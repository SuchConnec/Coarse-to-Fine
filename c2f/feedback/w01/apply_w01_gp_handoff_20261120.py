"""Apply the W01 GP feedback note to the existing native FEM handoff."""
from argparse import ArgumentParser
from pathlib import Path
import os
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
BEGIN = b"<!-- W01_GP_FEEDBACK_PLAN_20261120_BEGIN -->"
W01_BEGIN = b"<!-- W01_STATUS_20261118_BEGIN -->"
W01_END = b"<!-- W01_STATUS_20261118_END -->"
INSERT_BEFORE = b"### 1. "

NOTE = r"""<!-- W01_GP_FEEDBACK_PLAN_20261120_BEGIN -->
### 当前推进：2 μs 名义力与仅用粗网格状态的 GP 反馈（2026-11-20）

**短期验收范围。** 只要求修正力把共有节点的位置和速度拉近无调整 F2 投影。粗直边在节点之间的穿透、原生接触反力仍记录，沿用求解器现有保护。W01 在参考状态可见时已经完成 130 ms 运动回放。粗积分 0.25 μs、6 μs 冲量平均名义力、每个原生步重算 PD 的实测绝对位置 RMS 为 23.6 nm，速度 RMS 为 0.01605 m/s，峰值穿透为 132.17 μm。该结果支持把真实修正力施加到粗 FEM 以恢复共有节点运动；名义力单独回放、原接触协议和 GP 自主推进仍有各自的验收结果。 [全程评分](F:/Coarse-to-Fine/W01-C2F/feedback_reference_avg6us_full_01/comparison.json)

**三个独立的时间间隔。** 名义修正力默认每 2 μs 更新，每段取原生逐步残差的冲量加权均值。粗积分优先测试 0.5 μs，因此每个名义力区间含 4 个积分步。反馈优先每 2 个积分步重算，其间保持上次的反馈力，在 0.5 μs 积分下即每 1 μs 重算。已有 0.5 μs 积分试验用的是 6 μs 名义力和逐步反馈；已有每两步重算试验用的是 0.25 μs 积分和 6 μs 名义力，两者分别推进到 90 ms。新组合应先跑同配置的参考反馈基线，再与 GP 配对。 [步长试验](F:/Coarse-to-Fine/W01-C2F/feedback_timestep_avg6us_trials_01) · [反馈频率试验](F:/Coarse-to-Fine/W01-C2F/feedback_cadence_pilot_01)

**学习对象。** 同一工况、相位及相容粗初态，采集成对的小位移或小速度扰动与由此推进的粗轨迹。真实名义力表提供参考轨迹上的修正力。离线用 F2 投影在 128 个自由轮节点的 XY 上构造额外反馈力 $u=-M_c(k_p(q_c-q_*)+k_d(v_c^- -v_*^-))$，当前参考增益为 $k_p=8.2\times10^9\,\mathrm{s^{-2}}$、$k_d=1.28\times10^5\,\mathrm{s^{-1}}$。同相位的正、负扰动共享名义力标签，反馈半差提供局部状态响应监督。训练可以读 F2，部署特征限于可在线取得的粗网格位置、原生交错速度、已知相位与工况，必要时加入因果粗历史。离线按完整扰动分支或回放轨迹留出，检查同相位不同粗状态下的反馈方向、大小及名义点额外反馈。固定工况下的相位可以编码参考轨迹信息，W01 单工况通过只支持该工况附近的验证。

**配对验证。**

1. 用同一份 2 μs 真实名义力和相同时钟对比无反馈、可读 F2 的参考反馈与仅用粗状态的 GP 反馈。这样可以判断 GP 能否复现“偏离以后怎样调力”。先离线检查反馈标签，随后各组从相同初态或相同留出扰动自主推进至 130 ms。
2. 全自主试验取消真实名义表的在线查询。用同样的粗输入、名义训练数据和在线预算比较只拟合名义力的 GP 和增加偏离反馈监督的 GP。两组的在线推进均只读粗网格。
3. 评分记录终止时刻、相同时间窗内共有节点位置和速度 RMS、76–88 ms 接触问题窗口的峰值和扰动增长或衰减、反馈计算开销及端到端在线时间。GP 的力值误差用于诊断。轨迹稳定性在实际积分和保持周期上用留出扰动检查；后续可用离散 Lyapunov 或误差传播分析解释哪些接触阶段会放大拟合误差。

**首轮离线结果。** 用现有回放轨迹按整条留出，验证已知 PD 教师的反馈规律。2 μs 名义力开环轨迹上的反馈力 RMSE 为仅相位 734.9 N、RBF 核 GP 710.2 N、线性核 GP 4.75×10⁻⁶ N。各组共用离线由 F2 构造的相位偏置，线性核成功恢复了这一教师的线性偏差响应。首轮使用带相位偏置的单一 W01 工况模型。已准备 0.5 μs / 2 μs / 每两步重算保持的三组原生对照入口，GP 运行时不读取 F2 状态，仍使用相同真实名义力表。现有半步长相位锚点支持先比较至 90 ms。 [离线评分](../w01_feedback_v01/gp_feedback_pilot_result.json) · [原生对照入口](../w01_feedback_v01/run_gp_reference_baseline.py)

<!-- W01_GP_FEEDBACK_PLAN_20261120_END -->

"""


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, default=ROOT / "FEM/handoff.md")
    parser.add_argument("--check", action="store_true", help="Verify the target and insertion point without editing")
    args = parser.parse_args()
    path = args.handoff.resolve(strict=True)
    original = path.read_bytes()
    if original.count(W01_BEGIN) != 1 or original.count(W01_END) != 1:
        raise ValueError("The handoff must contain exactly one W01 status block")
    start = original.index(W01_BEGIN)
    end = original.index(W01_END, start)
    w01 = original[start:end]
    if BEGIN in w01:
        print(f"W01 GP feedback note is already present in {path}")
        return
    if BEGIN in original or w01.count(INSERT_BEFORE) != 1:
        raise ValueError("Cannot locate a unique W01 GP insertion point")
    at = original.index(INSERT_BEFORE, start, end)
    note = NOTE.encode("utf-8")
    if original[at - 2:at] == b"\r\n":
        note = note.replace(b"\n", b"\r\n")
    updated = original[:at] + note + original[at:]
    updated.decode("utf-8")
    if args.check:
        print(f"Validated {path}. The edit inserts {len(note)} bytes and preserves {len(original)} original bytes.")
        return
    stage = path.with_name(f"w01_handoff_pending_{uuid4().hex}.tmp")
    with stage.open("xb") as stream:
        stream.write(updated)
    try:
        if stage.read_bytes() != updated or path.read_bytes() != original:
            raise RuntimeError("Staged bytes differ or the handoff changed during this edit")
        os.replace(stage, path)
        if path.read_bytes() != updated:
            raise RuntimeError("Failed to verify the updated handoff")
    finally:
        stage.unlink(missing_ok=True)
    print(f"Added W01 GP feedback note to {path}; all prior bytes were preserved.")


if __name__ == "__main__":
    main()
