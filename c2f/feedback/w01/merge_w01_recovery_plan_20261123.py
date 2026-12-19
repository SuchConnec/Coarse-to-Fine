"""Merge the prepared W01 recovery experiment into the existing FEM handoff."""
from argparse import ArgumentParser
from pathlib import Path

from merge_multicase_gp_handoff_20261122 import SHARED_BEGIN, SHARED_END, enclosing_block, save


HERE = Path(__file__).resolve().parent
PLAN = HERE / "handoff_recovery_plan_20261123.md"
HANDOFF = HERE.parent / "FEM/handoff.md"
OLD = "**W01 接续对照。** 1.925、1.975 m/s 的预测输入与粗细网格卡片已通过预检，尚无新增原生推进评分。先沿用现有预测参考和固定 PD 完成两档整工况留出；再在同一名义力、同一粗初态及扰动、同一积分与在线预算下，比较仅名义力、预测参考＋固定 PD、直接依赖粗状态的修正律。记录推进时长、共有窗口误差、入障到离障的扰动增长与恢复、保护触发和成本。无预测参考路线目前是研究假设。 [多留出入口](../w01_feedback_v01/run_w01_speed_holdouts.py)"
PLAN_BEGIN = "<!-- W01_COARSE_STATE_RECOVERY_ABLATION_BEGIN -->"
PLAN_END = "<!-- W01_COARSE_STATE_RECOVERY_ABLATION_END -->"


def update(original, note):
    document = original.decode("utf-8")
    left, right = enclosing_block(document, SHARED_BEGIN, SHARED_END)
    shared = document[left:right]
    if not note.startswith(PLAN_BEGIN + "\n") or not note.endswith("\n" + PLAN_END):
        raise ValueError("The recovery plan file has unexpected markers")
    if PLAN_BEGIN in document or PLAN_END in document:
        first, last = enclosing_block(document, PLAN_BEGIN, PLAN_END)
        if left < first < last < right and document[first:last].replace("\r\n", "\n") == note:
            return original
        raise ValueError("An existing recovery plan has changed; review it before merging")
    if document.count(OLD) != 1 or OLD not in shared:
        raise ValueError("The W01 paragraph changed; review the current handoff before merging")
    start = document.index(OLD)
    stop = start + len(OLD)
    newline = "\r\n" if document.startswith("\r\n", stop) else "\n"
    return (document[:start] + note.replace("\n", newline) + document[stop:]).encode("utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, default=HANDOFF)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = args.handoff.resolve(strict=True)
    original = path.read_bytes()
    updated = update(original, PLAN.read_text(encoding="utf-8").rstrip("\n"))
    if original == updated:
        print(f"Already present: {path}")
    elif args.check:
        print(f"Merge validated: {path}")
    else:
        backup = save(path, original, updated)
        print(f"Updated: {path}")
        print(f"Backup: {backup}")


if __name__ == "__main__":
    main()
