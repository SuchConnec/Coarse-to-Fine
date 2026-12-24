"""Detect PADTHR contact phases from saved native pad impulses."""

import json
from pathlib import Path

import numpy as np


FORCE_DT = 100e-6
THRESHOLD_N = 2.
MIN_BINS = 2
TIME_TOL_S = 1e-12


def sustained_intervals(active):
    """Return half-open index ranges occupied in at least two adjacent bins."""
    boundaries = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return [(int(start), int(stop)) for start, stop in boundaries.reshape(-1, 2) if stop-start >= MIN_BINS]


def validate_intervals(intervals, start_s, end_s):
    result = []
    previous_end = start_s
    minimum = MIN_BINS*FORCE_DT
    for bounds in intervals:
        start, stop = map(float, bounds)
        if (not np.isfinite([start, stop]).all() or start < previous_end-TIME_TOL_S
                or stop > end_s+TIME_TOL_S or stop-start < minimum-TIME_TOL_S):
            raise ValueError(f'Invalid sustained contact interval {bounds}')
        result.append([start, stop])
        previous_end = stop
    return result


def event_report_from_intervals(heel_intervals_s, forefoot_intervals_s, *, end_s,
                                start_s=0., legacy_later_only=False):
    """Classify already-binned intervals and select the available scoring windows."""
    start_s, end_s = float(start_s), float(end_s)
    if not np.isfinite([start_s, end_s]).all() or end_s <= start_s:
        raise ValueError('Contact phase horizon must be finite and have positive duration')
    heel = validate_intervals(heel_intervals_s, start_s, end_s)
    fore = validate_intervals(forefoot_intervals_s, start_s, end_s)
    overlaps = []
    minimum = MIN_BINS*FORCE_DT
    for hi, (h0, h1) in enumerate(heel):
        for fi, (f0, f1) in enumerate(fore):
            start, stop = max(h0, f0), min(h1, f1)
            if stop-start >= minimum-TIME_TOL_S:
                overlaps.append(dict(start_s=start, end_s=stop, heel_segment_index=hi, forefoot_segment_index=fi))
    overlaps.sort(key=lambda interval: (interval['start_s'], interval['end_s']))
    first = [item for item in overlaps if item['heel_segment_index'] == 0]
    later = [item for item in overlaps if item['heel_segment_index'] > 0]
    if not fore:
        overlap_class = 'no_forefoot'
    elif first and later:
        overlap_class = 'first_and_later_heel'
    elif first:
        overlap_class = 'first_heel_only'
    elif later:
        overlap_class = 'later_heel_only'
    else:
        overlap_class = 'no_overlap'

    windows = {'whole': (start_s, end_s)}
    status = {'whole': 'available', 'front_touch': 'no_forefoot_contact', 'shared_support': 'no_sustained_overlap'}
    requested_front = None
    if fore:
        requested_front = (fore[0][0]-.0003, fore[0][0]+.0006)
        complete = requested_front[0] >= start_s and requested_front[1] <= end_s+TIME_TOL_S
        if legacy_later_only and not complete:
            raise ValueError('The scoring horizon does not cover the whole forefoot-touch window')
        windows['front_touch'] = (requested_front if complete else
                                  (max(start_s, requested_front[0]), min(end_s, requested_front[1])))
        status['front_touch'] = 'available' if complete else 'clipped_to_horizon'
    elif legacy_later_only:
        raise ValueError('Fine reference has no sustained forefoot contact in the scoring horizon')

    eligible = later if legacy_later_only else overlaps
    selected = eligible[0] if eligible else None
    if selected is not None:
        windows['shared_support'] = (selected['start_s'], selected['end_s'])
        status['shared_support'] = 'available'
    elif overlaps:
        status['shared_support'] = 'no_later_heel_overlap'

    return dict(windows_s=windows, window_status=status, overlap_class=overlap_class,
                threshold_N=THRESHOLD_N, impulse_bin_s=FORCE_DT, minimum_consecutive_bins=MIN_BINS,
                sustained_heel_intervals_s=heel, sustained_forefoot_intervals_s=fore,
                overlap_intervals=overlaps, front_touch_requested_window_s=requested_front,
                selected_shared_support=selected,
                shared_support_rule=('First contiguous overlap of sustained forefoot contact and later heel contact'
                                     if legacy_later_only else 'First chronological sustained overlap of both pads'))


def event_report_from_impulse(time_s, impulse_ns, *, end_s=None, legacy_later_only=False):
    """Bin pad vertical impulse at 100 us, then evaluate the two-pad contact sequence."""
    time = np.asarray(time_s, dtype=float)
    impulse = np.asarray(impulse_ns, dtype=float)
    if time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0.):
        raise ValueError('Contact impulse times must be finite and strictly increasing')
    if impulse.shape == (len(time), 2, 2):
        impulse = impulse[:, :, 1]
    if impulse.shape != (len(time), 2) or not np.isfinite(impulse).all():
        raise ValueError('Provide two finite cumulative vertical impulse histories, heel and forefoot')
    start = float(time[0])
    end = float(time[-1] if end_s is None else end_s)
    if not np.isfinite(end) or not start < end <= time[-1]+TIME_TOL_S:
        raise ValueError('Requested contact horizon is outside the native impulse history')
    count = int(np.floor((end-start+TIME_TOL_S)/FORCE_DT))
    edges = start+np.arange(count+1)*FORCE_DT
    edge_impulse = np.column_stack([np.interp(edges, time, pad) for pad in impulse.T])
    forces = np.diff(edge_impulse, axis=0)/np.diff(edges)[:, None]
    heel, fore = ([[float(edges[lo]), float(edges[hi])] for lo, hi in sustained_intervals(active)]
                  for active in (forces >= THRESHOLD_N).T)
    report = event_report_from_intervals(heel, fore, start_s=start, end_s=end, legacy_later_only=legacy_later_only)
    report['last_complete_force_bin_end_s'] = float(edges[-1])
    return report


def event_report_from_run(folder, *, end_s=None, legacy_later_only=False):
    """Read contact impulses from a completed stock PADTHR native run."""
    from threshold_replay import BASE, CASE

    folder = Path(folder)
    if end_s is None:
        receipt = json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
        end_s = receipt['end_s']
    time, _, groups = BASE.history(folder/f'{CASE}T01', preload=True)
    # Stock RWALL/TYPE24 impulses act on the MAIN side. Score their pad-side reactions.
    impulse = -np.column_stack((BASE.channels(groups[3], [2], [1])[:, 0, 0],
                                BASE.channels(groups[5], [2], [2])[:, 0, 0]))
    report = event_report_from_impulse(time, impulse, end_s=end_s, legacy_later_only=legacy_later_only)
    report['source'] = str((folder/f'{CASE}T01').resolve())
    return report
