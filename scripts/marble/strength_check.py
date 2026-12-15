"""
Strength check (no training): from which lateral weight strength does the surround
affect the centre column at all?

For several values of lateral_scale we build V1 with lateral connections and compare
the centre column's response to the centre alone vs. with iso or orthogonal surround.
"""
import torch

from scripts.marble.build_network import build_network
from scripts.marble.stimuli import test_stimuli, flatten_stimulus

SCALES = [1, 10, 100, 300, 500, 1000, 3000]
SEEDS = [1, 2]
NAMES = ['blank', 'alone_H', 'iso_H', 'ortho_H']
CENTER_H = 2  # index of col_center_H


def centre_responses(network):
    """L2/3E rate of the centre H column for blank, alone, iso and ortho."""
    stimuli = test_stimuli()
    batch = torch.stack([flatten_stimulus(stimuli[n]) for n in NAMES])
    with torch.no_grad():
        rates = network.read_out(network.run(batch), mode='classification')
    return {n: rates[i, CENTER_H].item() for i, n in enumerate(NAMES)}


def mean_lateral_weight(network):
    """Average effective L2/3E -> L2/3E lateral weight between different columns."""
    conn = network.connections['lateral_v1_v1']
    conn.constrain()
    W = conn.W.detach()
    vals = [W[t * 8, s * 8] for t in range(6) for s in range(6) if t != s]
    return torch.stack(vals).mean().item()


if __name__ == '__main__':
    print(f'{"scale":>6} {"seed":>5} {"mean w":>8} {"blank":>8} {"alone":>8} {"iso":>8} {"ortho":>8}'
          f' {"iso-alone":>10} {"ortho-alone":>12}')
    for scale in SCALES:
        for seed in SEEDS:
            net = build_network(seed=seed, use_lateral=True, lateral_scale=scale)
            r = centre_responses(net)
            print(f'{scale:>6} {seed:>5} {mean_lateral_weight(net):8.2f} {r["blank"]:8.4f} {r["alone_H"]:8.4f}'
                  f' {r["iso_H"]:8.4f} {r["ortho_H"]:8.4f}'
                  f' {r["iso_H"] - r["alone_H"]:+10.4f} {r["ortho_H"] - r["alone_H"]:+12.4f}')