"""Learn the sub-bin W01 impulse split using two archived speed endpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy.signal import lfilter

from fit_w01_speed_surrogates import W01_OUTPUT, read_force_bins, selected_reference, training_cases
from run_contact_stability_bound import force_file


UPDATE = 1e-6
END = .09
ROWS = round(END/UPDATE)
WIDTH = 256
RANK = 32
TAUS = np.array([4., 16., 64., 256.])*1e-6
RIDGE = 1.e-4
HEADER = struct.Struct('<8siiii')
PHASE = np.arange(ROWS//2)*2*UPDATE
DOMAIN = (PHASE >= .076)&(PHASE < .088)


def data(case):
    dofs, force = force_file(case.native_force, b'W01NCF2\0')
    native = np.arange(ROWS*4+1)
    np.testing.assert_array_equal(force['cycle'][:len(native)], native)
    np.testing.assert_allclose(force['tt'][:len(native)], native*UPDATE/4., rtol=0., atol=3e-12)
    np.testing.assert_allclose(force['dt2'][:len(native)], UPDATE/4., rtol=0., atol=1e-17)
    wheel = np.flatnonzero(dofs['role'] == 1)
    if len(wheel) != WIDTH:
        raise ValueError('Native force map does not contain the 128 free wheel nodes')
    edges, carrier = read_force_bins(case.bins)
    np.testing.assert_allclose(edges[:len(PHASE)+1], np.arange(len(PHASE)+1)*2*UPDATE,
                               rtol=0., atol=2e-15)
    # The reference force cells are centered on raw native times. Integrals
    # between 1-us boundaries use the two half cells and three interior cells.
    ticks = np.arange(ROWS)*4
    raw_1us = np.empty((ROWS, WIDTH))
    for n in range(0, ROWS, 4096):
        block = ticks[n:n+4096]
        raw_1us[n:n+len(block)] = sum(weight*force['f'][block+shift][:, wheel]
                                     for shift, weight in enumerate((.125, .25, .25, .25, .125)))
    carrier = carrier[:len(PHASE), wheel]
    mismatch = float(np.max(np.abs(.5*(raw_1us[::2]+raw_1us[1::2])-carrier)))
    np.testing.assert_allclose(.5*(raw_1us[::2]+raw_1us[1::2]), carrier, rtol=0., atol=2e-3)
    correction = .5*(raw_1us[::2]-raw_1us[1::2])

    state, slots, axes, nodes = selected_reference(case.target, dofs, len(force), END)
    slots, axes = slots[wheel], axes[wheel]
    q0 = nodes['q0'][slots, axes]
    features = np.empty((ROWS, 2*WIDTH))
    for n in range(0, ROWS, 4096):
        take = ticks[n:n+4096]
        q = state[take][:, slots, axes]
        old = state[np.maximum(0, take-2)][:, slots, axes]
        features[n:n+len(take), :WIDTH] = q-q0
        features[n:n+len(take), WIDTH:] = (q-old)/(.5*UPDATE)
    features[0, WIDTH:] = state[0, slots, axes+2]
    if not np.isfinite(features).all() or not np.isfinite(correction).all():
        raise ValueError('Nonfinite aligned W01 training states or impulse innovations')
    return dict(speed=case.speed, q0=q0, input=features, force=correction, dofs=dofs,
                source=dict(speed_m_s=case.speed, target=str(case.target), native_force=str(case.native_force),
                            nominal_bins=str(case.bins), maximum_foldback_residual_N=mismatch))


def basis(rows):
    sampled = np.vstack([row['input'][::8] for row in rows]+[row['input'][2*np.flatnonzero(DOMAIN)[::2]]
                                                          for row in rows])
    scale = np.sqrt(np.mean(sampled**2, axis=0))
    scale = np.maximum(scale, np.r_[np.full(WIDTH, 1e-7), np.full(WIDTH, 1e-5)])
    normalized = sampled/scale
    _, vectors = np.linalg.eigh(normalized.T@normalized)
    return vectors[:, -RANK:].T/scale


def design(row, transform, decay):
    xi = row['input']@transform.T
    blocks = [xi[::2]]
    for value in decay:
        memory = lfilter([0., 1.-value], [1., -value], xi, axis=0)
        blocks.append(memory[::2])
    return np.column_stack(blocks)


def fit(rows, transform, decay):
    features = [design(row, transform, decay) for row in rows]
    # Count the approach and exit but balance the regression toward the
    # obstacle interval, where the force innovations are concentrated.
    weights = np.where(DOMAIN, 1., .1)
    x = np.vstack([value*weights[:, None] for value in features])
    y = np.vstack([row['force']*weights[:, None] for row in rows])
    scale = np.maximum(np.sqrt(np.mean(x**2, axis=0)), 1e-12)
    samples = np.column_stack((np.tile(weights, len(rows)), x/scale))
    gram = samples.T@samples/len(x)
    penalty = RIDGE*np.eye(len(gram))
    penalty[0, 0] = 0.
    coefficients = np.linalg.solve(gram+penalty, samples.T@y/len(x))
    return coefficients[0], coefficients[1:].T/scale, features


def metrics(labels, prediction):
    return {name: dict(rms_N=float(np.sqrt(np.mean((labels[take]-prediction[take])**2))),
                       target_rms_N=float(np.sqrt(np.mean(labels[take]**2))),
                       prediction_peak_component_N=float(np.max(np.abs(prediction[take]))))
            for name, take in [('full', slice(None)), ('obstacle_76_to_88_ms', DOMAIN)]}


def write_model(path, q0, transform, decay, bias, weights):
    with path.open('xb') as stream:
        stream.write(HEADER.pack(b'W01MEM1\0', WIDTH, len(transform), len(decay), 1))
        for channel in (q0, decay, transform, bias, weights):
            np.asarray(channel, dtype='<f8').tofile(stream)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training-root', type=Path, default=W01_OUTPUT/'multicase_speed_01_retry01')
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for case in training_cases(args.training_root):
        rows.append(data(case))
        print(f'Loaded W01 {case.speed:.2f} m/s training labels', flush=True)
    np.testing.assert_array_equal(rows[0]['dofs'], rows[1]['dofs'])
    np.testing.assert_allclose(rows[0]['q0'], rows[1]['q0'], rtol=0., atol=1e-13)
    transform = basis(rows)
    out.mkdir(parents=True, exist_ok=False)
    scores = {}
    for name, decay in [('current_state', np.array([])), ('memory', np.exp(-UPDATE/TAUS))]:
        bias, weights, features = fit(rows, transform, decay)
        model = out/f'{name}.bin'
        checksum = write_model(model, rows[0]['q0'], transform, decay, bias, weights)
        scores[name] = dict(model=str(model), sha256=checksum, decay=decay.tolist(),
                            training={str(row['speed']): metrics(row['force'], x@weights.T+bias)
                                      for row, x in zip(rows, features)})
    report = dict(training=[row['source'] for row in rows], integration_s=.5e-6, update_s=UPDATE,
                  force_bin_s=2*UPDATE, rank=RANK, candidate_memory_tau_s=TAUS.tolist(), ridge=RIDGE,
                  label='Antisymmetric first/second 1 µs force means relative to the matched 2 µs carrier',
                  label_force_role='Conservative redistribution inside each 2 µs bin at fixed wheel impulse',
                  development_speed_used_for_fit=False, models=scores)
    (out/'fit_receipt.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == '__main__':
    main()
