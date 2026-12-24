"""Read the stock T01 format, retaining external IDs for nonconsecutive parts."""

import struct

import numpy as np


def history(path, *, preload=False):
    data = np.fromfile(path, dtype='u1') if preload else np.memmap(path, dtype='u1', mode='r')
    cursor = 0

    def record():
        nonlocal cursor
        size = struct.unpack_from('>I', data, cursor)[0]
        start = cursor + 4
        stop = start + size
        if struct.unpack_from('>I', data, stop)[0] != size:
            raise ValueError(f'Unmatched T01 record markers at {cursor}')
        cursor = stop + 4
        return data[start:stop]

    def integers(payload):
        return np.frombuffer(payload, dtype='>i4').tolist()

    preamble = [record() for _ in range(4)]
    if tuple(map(len, preamble)) != (84, 80, 24, 88):
        raise ValueError('Unexpected T01 preamble')
    count = integers(preamble[2])[0]
    parts, codes = [], []
    for _ in range(count):
        descriptor, variables = record(), integers(record())
        if len(descriptor) != 60 or (codes and variables != codes):
            raise ValueError('Unexpected T01 part metadata')
        parts.append(struct.unpack_from('>I', descriptor)[0])
        codes = variables
    while struct.unpack_from('>I', data, cursor)[0] == 44:
        record()
    part_info, part_set = integers(record()), integers(record())
    if part_info[:5] != [0, 0, 0, count, 0] or part_set not in (parts, list(range(1, count + 1))):
        raise ValueError('Unexpected T01 part set')
    groups = [{'id': 1, 'entity_ids': parts, 'codes': codes}]
    while struct.unpack_from('>I', data, cursor)[0] == 60:
        gid, _, _, count, variable_count = integers(record())[:5]
        descriptors = [record() for _ in range(count)]
        ids = [struct.unpack_from('>I', item)[0] for item in descriptors]
        codes = integers(record())
        if any(len(item) != 44 for item in descriptors) or len(codes) != variable_count:
            raise ValueError(f'Unexpected T01 group {gid} descriptors')
        groups.append({'id': gid, 'entity_ids': ids, 'codes': codes})
    lengths = [4, 88, *(4 * len(g['entity_ids']) * len(g['codes']) for g in groups)]
    stride = sum(length + 8 for length in lengths)
    rows, trailing = divmod(len(data) - cursor, stride)
    if not rows or trailing:
        raise ValueError(f'Incomplete T01, {rows} complete samples and {trailing} trailing bytes')
    blocks = []
    for length in lengths:
        for marker in (cursor, cursor + 4 + length):
            lengths_saved = np.ndarray((rows,), dtype='>u4', buffer=data, offset=marker, strides=(stride,))
            if np.any(lengths_saved != length):
                raise ValueError('T01 sample framing changed')
        blocks.append(np.ndarray((rows, length // 4), dtype='>f4', buffer=data, offset=cursor + 4,
                                 strides=(stride, 4)))
        cursor += length + 8
    time, global_history = blocks[0][:, 0].astype(float), blocks[1].astype(float)
    if not (np.isfinite(global_history).all() and np.isfinite(time).all() and np.all(np.diff(time) > 0)):
        raise ValueError('T01 time or global history is invalid')
    for group, block in zip(groups, blocks[2:]):
        group['data'] = block.reshape(rows, len(group['entity_ids']), len(group['codes']))
    return time, global_history, {group['id']: group for group in groups}
