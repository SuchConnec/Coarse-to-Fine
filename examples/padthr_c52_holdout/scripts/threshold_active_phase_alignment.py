"""Build and interpolate homologous PADTHR contact phase knots."""

from dataclasses import dataclass, field

import numpy as np

from threshold_contact_phases import event_report_from_intervals


KNOT_ATOL_S = 1e-12


class PhaseCoverageError(ValueError):
    """The query is outside a bracket with one known contact topology."""


@dataclass(frozen=True)
class ContactKnots:
    times_s: np.ndarray
    labels: tuple
    overlap_class: str
    windows_s: dict = field(default_factory=dict)

    @property
    def topology(self):
        return self.overlap_class, self.labels


def contact_knots(events, *, end_s, start_s=0.):
    """Use sustained intervals to group physical contact transitions by time.

    A sustained interval touching a scoring boundary has a censored endpoint.
    Simultaneous transitions retain their individual labels at one spline knot.
    """
    phase = event_report_from_intervals(events['sustained_heel_intervals_s'],
                                        events['sustained_forefoot_intervals_s'],
                                        start_s=start_s, end_s=end_s)
    labelled = [(start_s, 'simulation_start'), (end_s, 'simulation_end')]

    def time_label(time, boundary, label, suffix, censor):
        at_boundary = abs(time-boundary) <= KNOT_ATOL_S
        labelled.append((boundary if at_boundary else time, label + (censor if at_boundary else suffix)))

    def add_interval(first, last, label):
        time_label(first, start_s, label, '_start', '_active_at_start')
        time_label(last, end_s, label, '_end', '_active_at_end')

    for pad in ('heel', 'forefoot'):
        for index, (first, last) in enumerate(phase[f'sustained_{pad}_intervals_s']):
            add_interval(first, last, f'{pad}_{index}')
    for overlap in phase['overlap_intervals']:
        heel, forefoot = (overlap[key] for key in ('heel_segment_index', 'forefoot_segment_index'))
        add_interval(overlap['start_s'], overlap['end_s'], f'shared_heel_{heel}_forefoot_{forefoot}')

    times, labels = [], []
    for time, label in sorted(labelled):
        if not times or time-times[-1] > KNOT_ATOL_S:
            times.append(time)
            labels.append([])
        labels[-1].append(label)
    return ContactKnots(np.asarray(times), tuple(tuple(sorted(group)) for group in labels),
                        phase['overlap_class'], phase['windows_s'])


def compatible_donors(training, target):
    """Return the contiguous donor block whose angular bracket has one topology."""
    angles = np.array([row.angle for row in training])
    if not np.isfinite(target) or len(angles) < 2 or not np.all(np.diff(angles) > 0.):
        raise ValueError('Phase selection needs finite targets and distinct, sorted training angles')
    right = int(np.searchsorted(angles, target))
    if not angles[0] < target < angles[-1] or angles[right] == target:
        raise PhaseCoverageError(f'{target:g}° is outside an interior, unobserved angle bracket')
    below, above = training[right-1:right+1]
    topology = below.events.topology
    if above.events.topology != topology:
        raise PhaseCoverageError(f'Unresolved contact transition at {target:g}° between '
                                 f'{below.angle:g}° ({below.events.overlap_class}) and '
                                 f'{above.angle:g}° ({above.events.overlap_class})')

    first, stop = right-1, right+1
    while first and training[first-1].events.topology == topology:
        first -= 1
    while stop < len(training) and training[stop].events.topology == topology:
        stop += 1
    return training[first:stop]


def interpolate_knots(profiles, weights):
    """Interpolate positive phase durations with the trained angle weights."""
    template = profiles[0]
    ends = template.times_s[[0, -1]]
    if any(profile.topology != template.topology or not np.array_equal(profile.times_s[[0, -1]], ends)
           for profile in profiles):
        raise ValueError('Only identical contact topology and physical horizons share phase durations')
    log_duration = weights @ np.log(np.stack([np.diff(profile.times_s) for profile in profiles]))
    duration = np.exp(log_duration-np.max(log_duration))
    knots = ends[0] + np.r_[0., np.cumsum(duration)] * ((ends[1]-ends[0]) / duration.sum())
    knots[-1] = ends[1]
    if not np.all(np.diff(knots) > KNOT_ATOL_S):
        raise PhaseCoverageError('Inferred phase duration is below the phase resolution')

    events = {}
    for pad in ('heel', 'forefoot'):
        intervals = {}
        for time, labels in zip(knots, template.labels):
            for label in labels:
                if label.startswith(f'{pad}_'):
                    index = int(label.split('_')[1])
                    intervals.setdefault(index, []).append(time)
        events[f'sustained_{pad}_intervals_s'] = list(intervals.values())

    try:
        prediction = contact_knots(events, start_s=ends[0], end_s=ends[1])
    except ValueError as error:
        raise PhaseCoverageError('Inferred pad contact interval is below the sustained contact threshold') from error
    if prediction.topology != template.topology:
        raise PhaseCoverageError('Inferred durations change the sustained overlap topology')
    return prediction


def alignment_indices(profile, warp):
    if warp == 'with_release':
        return np.arange(len(profile.labels))
    if warp == 'onsets':
        return [index for index, labels in enumerate(profile.labels)
                if index in (0, len(profile.labels)-1) or any(label.endswith('_start') for label in labels)]
    raise ValueError(f'Unknown contact phase warp {warp}')
