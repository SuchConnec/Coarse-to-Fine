"""Merge the existing multi-condition GP handoff blocks in the native FEM handoff."""

from argparse import ArgumentParser
from datetime import datetime
import hashlib
from pathlib import Path
import re
from tempfile import gettempdir
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
SHARED_BEGIN = "<!-- GP_MULTICASE_REFERENCE_FEEDBACK_SHARED_BEGIN -->"
SHARED_END = "<!-- GP_MULTICASE_REFERENCE_FEEDBACK_SHARED_END -->"
SUPPLEMENT_BEGIN = "<!-- MULTICASE_GP_REFERENCE_SHARED_BEGIN -->"
SUPPLEMENT_END = "<!-- MULTICASE_GP_REFERENCE_SHARED_END -->"
W01_BEGIN = "<!-- W01_STATUS_20261118_BEGIN -->"
W01_END = "<!-- W01_STATUS_20261118_END -->"
RESEARCH_HEADING = "### 通用研究主线｜粗尺度闭合与稳定性"
RESEARCH = r"""### 通用研究主线｜粗尺度闭合与稳定性

1. **先确定粗状态能否决定下一步。** 记细状态为 $X_n$，细推进为 $\Phi_{f,n}$，$R$ 提取关心的粗尺度状态。给定同一工况和外载，学习修正后的粗推进 $\Psi_n$，使 $\Psi_n(RX_n)\approx R\Phi_{f,n}(X_n)$。若两个细状态的 $RX_n$ 相同，下一步投影却不同，仅凭当前 $RX_n$ 的模型至少在一个状态上误差不小于两种下一步距离的一半。此时优先检验应补哪些在线可测信息，例如局部间隙、接触状态、内部变形量或因果历史。
2. **让力修正面向当前状态。** 用同一标签口径提取细解投影上的名义冲量残差，用相容扰动和实际粗 FEM 响应采集偏离后的信息。固定 PD 和预测参考作为现有对照。通用方向是验证 GP 能否直接利用粗状态、已知外载与必要历史预测修正力，从而省掉在线部署所需的整条预测参考。固定 PD 的误差乘积核、GP 学增益仍是备选方案，尚未接入；单工况拟合 PD 教师只验证了对该教师的复现。
3. **把一步一致性和扰动放大分开验证。** 设 $e_n=x_{C,n}-RX_n$，用实际积分及施力保持周期评估粗推进对状态扰动的增益 $\rho_n$。在投影状态可一致初始化、所测区域内增益有界时，
   $$
   \|e_{n+1}\|\le \rho_n\|e_n\|+d_n,\qquad d_n=\|\Psi_n(RX_n)-R\Phi_{f,n}(X_n)\|.
   $$
   $d_n$ 衡量从正确状态出发新增多少误差，$\rho_n$ 衡量已有误差怎样传播。同一粗模型、工况与外载下，两条略受扰动的粗轨迹就能检验扰动增益。带 PD 的比较让两条粗轨迹共享同一参考。接触切换看有限窗内的扰动峰值与恢复，允许细模型也存在的短时放大。离线 F2 仍用于检验预测精度。"""
W01_ROWS = """| W01 留出速度闭环 | 冻结 1.90、2.00 m/s 的名义力与参考数据，留出 1.95 m/s。预载按时间、滚动按规定行驶进度对齐；名义力加权后用 GP 表达，参考位置插值后重建半步速度。0.5 µs 积分、2 µs 名义力、1 µs 反馈下，仅名义力在 79.6545 ms 触发穿透保护；加预测参考 PD 后跑满 90 ms，128 个共有自由轮节点位置 RMS 5.79 µm、速度 RMS 0.0214 m/s。 [留出评分](F:/Coarse-to-Fine/W01-C2F/multicase_speed_01_retry01/speed_1p95_rollout/offline_motion_score.json) |
| W01 名义力与参考的交互 | 1.95 m/s 固定同一 PD，四组均跑满 90 ms。全程位置 RMS 为预测力＋预测参考 5.79 µm、真力＋预测参考 6.90 µm、预测力＋真参考 3.24 µm、真力＋真参考 1.23 nm。真力和真参考仅供诊断。预测名义力相对留出真力的 RMS 为 13.46 N（1.46%）。真实输入组粗长边仍有约 132 µm 局部穿透。 [交叉对照](F:/Coarse-to-Fine/W01-C2F/multicase_speed_01_retry01/speed_1p95_cross_ablation_01/cross_score.json) |
| W01 步长与成本 | 独立 1 µs 步长试验的预测力＋预测参考也跑满 90 ms，位置 RMS 约 5.79 µm，引擎耗时由 191.6 s 降至 104.5 s。已有训练端点时，参考重建三次耗时 3.81–4.20 s，输出逐字节一致。含名义力和文件校验的完整准备两次为 14.9 s 和 71.3 s。 [步长评分](F:/Coarse-to-Fine/W01-C2F/multicase_speed_01_retry01/speed_1p95_rollout_1us/offline_motion_score.json) |"""
DIFFICULTY = r"""- **预测参考与补力的相容性。** 真实轨迹误差可写为 $(y_C-\hat y)+(\hat y-y_{\rm fine})$。前一项在推进时可见，后一项需用留出细解估计。即使粗解恰好在预测参考上，PD 力为零时名义力也可能无法把它推进到下一参考点。W01 先区分入障、离障的相位误差和同接触阶段的变形误差，再检查零反馈时的一步缺陷。EJS01 已用驱动、换边和停驱阶段以及接触约束改善参考，实际原生传力仍需独立评分。"""
W01_FOLLOWUP = """**W01 接续对照。** 1.925、1.975 m/s 的预测输入与粗细网格卡片已通过预检，尚无新增原生推进评分。先沿用现有预测参考和固定 PD 完成两档整工况留出；再在同一名义力、同一粗初态及扰动、同一积分与在线预算下，比较仅名义力、预测参考＋固定 PD、直接依赖粗状态的修正律。记录推进时长、共有窗口误差、入障到离障的扰动增长与恢复、保护触发和成本。无预测参考路线目前是研究假设。 [多留出入口](../w01_feedback_v01/run_w01_speed_holdouts.py)"""


def unique_index(document, marker):
    if document.count(marker) != 1:
        raise ValueError(f"Expected one occurrence of {marker}")
    return document.index(marker)


def replace_once(document, prior, updated):
    index = unique_index(document, prior)
    return document[:index] + updated + document[index + len(prior):]


def enclosing_block(document, begin, end):
    first = unique_index(document, begin)
    last = unique_index(document, end) + len(end)
    if first >= last - len(end):
        raise ValueError(f"Reversed markers for {begin}")
    return first, last


def update(original):
    document = original.decode("utf-8")
    first, last = enclosing_block(document, SHARED_BEGIN, SHARED_END)
    extra_first, extra_last = enclosing_block(document, SUPPLEMENT_BEGIN, SUPPLEMENT_END)
    shared = document[first:last]
    if RESEARCH_HEADING in shared:
        if not first < extra_first < extra_last < last:
            raise ValueError("Existing research summary and supplement require manual reconciliation")
        return original
    if not (extra_last < first or extra_first > last):
        raise ValueError("The existing shared blocks overlap")
    supplement = document[extra_first:extra_last]
    supplement = re.sub(r"^#{2,3}(?= )", lambda match: match.group() + "#", supplement, flags=re.MULTILINE)
    supplement = replace_once(
        supplement,
        "### 多工况 GP 参考反馈｜跨算例研究交接（2026-11-22，北京时间）",
        "### 算例分支补充｜W01、EJS01、PADTHR（2026-11-22，北京时间）",
    )
    supplement = replace_once(
        supplement,
        "跨工况参考生成、原生接触精度和配对计时待验证。",
        "留出速度结果见共享区上表，原生接触精度和同精度配对计时仍待核验。",
    )
    document = document[:extra_first] + document[extra_last:]
    first, last = enclosing_block(document, SHARED_BEGIN, SHARED_END)
    shared = document[first:last]
    eol = "\r\n" if "\r\n" in shared.split("\n", 1)[0] + "\n" else "\n"
    lines = lambda value: value.replace("\n", eol)

    heading = "### 已有证据与适用范围"
    shared = replace_once(shared, heading, lines(RESEARCH) + eol * 2 + heading)
    w01_row_end = "[W01 闭环记录](#w01-current) |"
    shared = replace_once(shared, w01_row_end, w01_row_end + eol + lines(W01_ROWS))
    heading = "### 当前难点"
    shared = replace_once(shared, heading, heading + eol * 2 + lines(DIFFICULTY))
    shared = replace_once(shared, SHARED_END, lines(W01_FOLLOWUP) + eol * 2 + supplement + eol * 2 + SHARED_END)
    document = document[:first] + shared + document[last:]

    w01_first, w01_last = enclosing_block(document, W01_BEGIN, W01_END)
    w01 = document[w01_first:w01_last]
    w01 = replace_once(
        w01,
        "**多工况待验证。**",
        "**2026-11-21 多工况计划。** 后续证据见[共享讨论区](#gp-multicase-reference-feedback)。",
    )
    w01 = replace_once(
        w01,
        "当前多工况闭环和相同条件提速待验证。",
        "多工况已完成一个独立留出速度的闭环，进度与计时口径见[共享讨论区](#gp-multicase-reference-feedback)。",
    )
    edited = document[:w01_first] + w01 + document[w01_last:]
    assert edited.count(RESEARCH_HEADING) == 1
    assert edited.count('<a id="gp-multicase-reference-feedback"></a>') == 1
    assert edited.count('<a id="multicase-gp-reference-feedback"></a>') == 1
    sh_first, sh_last = enclosing_block(edited, SHARED_BEGIN, SHARED_END)
    ex_first, ex_last = enclosing_block(edited, SUPPLEMENT_BEGIN, SUPPLEMENT_END)
    assert sh_first < ex_first < ex_last < sh_last
    return edited.encode("utf-8")


def save(path, original, edited):
    stage = path.with_name(f"handoff_pending_{uuid4().hex}.tmp")
    backup = Path(gettempdir()) / f"handoff_before_shared_gp_{datetime.now():%Y%m%d_%H%M%S_%f}.md"
    staged = False
    try:
        with stage.open("xb") as file:
            staged = True
            file.write(edited)
        with backup.open("xb") as file:
            file.write(original)
        if stage.read_bytes() != edited or backup.read_bytes() != original or path.read_bytes() != original:
            raise RuntimeError("Verification failed or handoff changed concurrently. Reread and retry.")
        stage.replace(path)
        staged = False
        if path.read_bytes() != edited:
            raise RuntimeError(f"Saved handoff differs from the merged bytes. Backup: {backup}")
    finally:
        if staged:
            stage.unlink(missing_ok=True)
    return backup


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, default=ROOT / "FEM/handoff.md")
    parser.add_argument("--check", action="store_true", help="Check merge against the current file without writing")
    args = parser.parse_args()
    path = args.handoff.resolve(strict=True)
    original = path.read_bytes()
    edited = update(original)
    if edited == original:
        print(f"Already merged: {path}")
        return
    if args.check:
        print(f"Merge validated: {len(original)} -> {len(edited)} bytes, shared block unique")
    else:
        backup = save(path, original, edited)
        print(f"Updated: {path}\nBackup: {backup}")
    print(f"Merged SHA-256: {hashlib.sha256(edited).hexdigest()}")


if __name__ == "__main__":
    main()
