"""
Input strength check (no training): does stronger input give more V1 activity
and therefore a larger lateral surround effect on the centre column?

For several values of input_scale (lateral on, lateral_scale = 500) we measure the
centre H column for blank / alone / iso / ortho, in L2/3E and in L4E.
"""
import torch

from scripts.marble.build_network import build_network
from scripts.marble.stimuli import test_stimuli, flatten_stimulus

INPUT_SCALES = [5, 6, 7, 8]
LATERAL_SCALE = 500
NAMES = ['blank', 'alone_H', 'iso_H', 'ortho_H']
CENTER_H = 2   # col_center_H
WINDOW = (0.7, 1.0)  # classification window in seconds, as in marble_params.toml


def window_mean(rates, dt):
    """Average a firing-rate time series (time, batch) over the classification window."""
    start, end = int(WINDOW[0] / dt), int(WINDOW[1] / dt)
    return rates[start:end].mean(axis=0)


if __name__ == '__main__':
    stimuli = test_stimuli()
    batch = torch.stack([flatten_stimulus(stimuli[n]) for n in NAMES])

    print(f'{"input":>6} | {"L2/3E blank":>11} {"alone":>7} {"iso":>7} {"ortho":>7}'
          f' {"iso-alone":>10} {"ortho-alone":>12} | {"L4E blank":>9} {"alone":>7}')
    for s in INPUT_SCALES:
        net = build_network(seed=1, input_scale=s, use_lateral=True, lateral_scale=LATERAL_SCALE)
        with torch.no_grad():
            out = net.run(batch)
        dt = net.params['model']['time_params']['dt'] if 'model' in net.params else 1e-3
        l23 = window_mean(net.get_firing_rates(out, area='v1', column=CENTER_H, population='L23e').squeeze(), dt)
        l4 = window_mean(net.get_firing_rates(out, area='v1', column=CENTER_H, population='L4e').squeeze(), dt)
        b, a, i, o = l23
        print(f'{s:>6} | {b:11.4f} {a:7.4f} {i:7.4f} {o:7.4f} {i - a:+10.4f} {o - a:+12.4f} | {l4[0]:9.4f} {l4[1]:7.4f}')