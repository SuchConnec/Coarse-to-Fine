"""Score nominal, reference PD, and the two W01 impulse redistribution arms."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from fit_w01_memory_force import HEADER
from run_contact_stability_bound import force_file
from run_gp_feedback_pilot import observed_file
from run_gp_reference_baseline import score_observers
from run_reference_feedback import write_status
from run_w01_autonomous_gp import STEP, W01_OUTPUT, read_json
from score_w01_composite_force_gp import FINE, FINE_STEP, contact_history, contact_window


CAMPAIGN = W01_OUTPUT/'multicase_speed_01_retry01'
CASE = 'speed_1p95'
BASELINES = ('nominal_gp', 'nominal_gp_feedback')
CANDIDATES = ('current_state', 'memory')


def audit_applied(model, folder, baseline):
    dofs, applied = force_file(folder/'w01_native_applied.bin', b'W01APP2\0')
    baseline_dofs, nominal = force_file(baseline/'w01_native_applied.bin', b'W01APP2\0')
    np.testing.assert_array_equal(dofs, baseline_dofs)
    wheel = dofs['role'] == 1
    states, cols = observed_file(folder, dofs[wheel])
    with model.open('rb') as stream:
        magic, width, rank, count, mode = HEADER.unpack(stream.read(HEADER.size))
        if (magic, width, mode) != (b'W01MEM1\0', 256, 1):
            raise ValueError('Unexpected W01 memory force ABI')
        q0 = np.fromfile(stream, '<f8', width)
        decay = np.fromfile(stream, '<f8', count)
        project = np.fromfile(stream, '<f8', rank*2*width).reshape(rank, 2*width)
        bias = np.fromfile(stream, '<f8', width)
        output = np.fromfile(stream, '<f8').reshape(width, rank*(1+count))
    n = min(len(applied), len(nominal), 2*len(states))
    take = np.arange(n)
    np.testing.assert_array_equal(applied['cycle'][:n], take)
    np.testing.assert_array_equal(nominal['cycle'][:n], take)
    np.testing.assert_allclose(states[:(n+1)//2, 0], applied['tt'][:n:2], rtol=0, atol=3e-12)
    inputs = states[:(n+1)//2]
    xi = (inputs[:, cols]-q0)@project[:, :width].T+inputs[:, cols+2]@project[:, width:].T
    regressors = [xi[::2]]
    regressors.extend(lfilter([0., 1.-d], [1., -d], xi, axis=0)[::2] for d in decay)
    amplitude = np.column_stack(regressors)@output.T+bias
    peak_delta = peak_error = peak_hub = 0.
    for start in range(0, n, 4096):
        cycles = take[start:start+4096]
        signed = np.where((cycles//2)%2 == 0, 1., -1.)[:, None]*amplitude[cycles//4]
        boundaries = (cycles > 0)&(cycles % 2 == 0)
        previous = cycles[boundaries]-1
        earlier = np.where((previous//2)%2 == 0, 1., -1.)[:, None]*amplitude[previous//4]
        left = applied['dt1'][cycles[boundaries], None]
        right = applied['dt2'][cycles[boundaries], None]
        signed[boundaries] = (left*earlier+right*signed[boundaries])/(left+right)
        delta = applied['f'][cycles]-nominal['f'][cycles]
        peak_delta = max(peak_delta, float(np.max(np.abs(delta[:, wheel]))))
        peak_error = max(peak_error, float(np.max(np.abs(delta[:, wheel]-signed))))
        peak_hub = max(peak_hub, float(np.max(np.abs(delta[:, ~wheel]))))
    return dict(shared_native_steps=n, max_applied_wheel_force_change_N=peak_delta,
                max_reconstruction_error_N=peak_error, max_hub_force_change_N=peak_hub,
                passed=peak_error < 2e-6 and peak_hub < 2e-10)


def score(root, campaign):
    out = root/'score.json'
    if out.exists():
        raise FileExistsError(out)
    target = campaign/CASE/'scoring_halfstep_90ms'/'target.bin'
    baselines = {name: campaign/f'{CASE}_rollout'/name for name in BASELINES}
    candidates = {name: root/'rollout'/name for name in CANDIDATES}
    folders = {**baselines, **candidates}
    statuses = {name: read_json(folder/'status.json') for name, folder in folders.items()}
    for name, lane in statuses.items():
        if lane['returncode'] not in (0, 88):
            raise ValueError(f'{name}: unavailable native rollout, exit {lane["returncode"]}')
    motion = score_observers(root, tuple(folders), target_path=target, folders=folders,
                             time_atol_s=3e-12, save=False)
    histories = {name: contact_history(folder, STEP) for name, folder in folders.items()}
    histories[FINE] = contact_history(campaign/CASE/FINE, FINE_STEP)
    windows = {'common_prefix': contact_window(histories, tuple(folders), 0., .09),
               'common_obstacle': contact_window(histories, tuple(folders), .076, .088),
               'candidate_obstacle': contact_window(histories, CANDIDATES, .076, .088)}
    report = dict(case=CASE, role='fixed archived development comparison', motion=motion,
                  native_status=statuses, contact={name: item[-1] for name, item in histories.items()},
                  contact_windows=windows,
                  shared_native_force_audit={name: audit_applied(root/'models'/f'{name}.bin', folder, baselines['nominal_gp'])
                                             for name, folder in candidates.items()})
    write_status(out, report)
    for name, row in motion['runs'].items():
        print(name, row['observed'], histories[name][-1]['guard_event'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--campaign', type=Path, default=CAMPAIGN)
    args = parser.parse_args()
    score(args.root, args.campaign)


if __name__ == '__main__':
    main()
