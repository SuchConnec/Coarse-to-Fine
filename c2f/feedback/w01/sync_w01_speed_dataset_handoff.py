"""Record the W01 data and verification milestones in the project handoff."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
import tempfile
import time

from run_w01_speed_dataset import ROOT


BEGIN = b'<!-- W01_SPEED_REFERENCE_PD_DATASET_20261125_BEGIN -->'
END = b'<!-- W01_SPEED_REFERENCE_PD_DATASET_20261125_END -->'
LABEL = '**本批状态**'.encode()


def sync(handoff, root, state, manifest):
    phase = state['phase']
    train = manifest['acquired_train']
    held = manifest['acquired_heldout']
    status = f'训练资料 {train}/5，独立留出参考 {held}/2。'
    if phase == 'complete':
        status += ' GP 拟合、原生对照与离线评分已完成。'
    elif phase == 'fitting_and_verifying':
        status += ' 数据齐备，GP 拟合及原生验证进行中。'
    else:
        status += ' 队列已退出，阶段与日志见运行收据。'
    url = root.as_posix()
    line = f'**本批状态**　{status} [数据地址清单]({url}/dataset.json) · [队列状态]({url}/campaign_status.json)'
    if phase == 'complete':
        for case, speed in [('speed_1p9375', '1.9375 m/s'), ('speed_1p9625', '1.9625 m/s')]:
            folder = root/'rollouts'/case
            scores = sorted(folder.glob('*score*.json'))
            path = scores[0] if len(scores) == 1 else folder
            line += f' · [{speed} 评分]({path.as_posix()})'
    for _ in range(4):
        raw = handoff.read_bytes()
        start = raw.index(BEGIN)
        stop = raw.index(END, start)
        section = raw[start:stop]
        updated, count = re.subn(rb'(?m)^'+re.escape(LABEL)+rb'[^\r\n]*',
                                 lambda _: line.encode('utf-8'), section)
        if count != 1:
            raise ValueError('W01 campaign handoff block has no unique status line')
        next_bytes = raw[:start]+updated+raw[stop:]
        if raw == next_bytes:
            return
        with tempfile.NamedTemporaryFile(dir=handoff.parent, prefix='.handoff_w01_', delete=False) as stream:
            temp = Path(stream.name)
            stream.write(next_bytes)
        try:
            if handoff.read_bytes() == raw:
                os.replace(temp, handoff)
                return
        finally:
            temp.unlink(missing_ok=True)
    raise RuntimeError('The handoff changed concurrently during W01 update')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--handoff', type=Path, default=Path(__file__).resolve().parents[1]/'FEM/handoff.md')
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    previous = None
    while True:
        try:
            state = json.loads((ROOT/'campaign_status.json').read_text(encoding='utf-8'))
            manifest = json.loads((ROOT/'dataset.json').read_text(encoding='utf-8'))
        except json.JSONDecodeError:
            time.sleep(3)
            continue
        phase = state['phase']
        if phase != previous and phase in ('fitting_and_verifying', 'complete', 'failed'):
            sync(args.handoff.resolve(), ROOT, state, manifest)
            previous = phase
            print(phase, 'handoff synchronized', flush=True)
        if not args.wait or phase in ('complete', 'failed'):
            return
        time.sleep(45.)


if __name__ == '__main__':
    main()
