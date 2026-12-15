"""
Pilot: Does training on the centre-orientation task shape the lateral weights
and produce surround suppression?

Setup: V1 only (6 columns), lateral connections on and trainable, no V2.
Task:  classify the orientation of the centre patch (H = 0, V = 1),
       read out from the two centre columns (col_center_H, col_center_V).
Check: lateral weights and suppression index before vs. after training.
"""
import torch

from scripts.marble.build_network import build_network, COLUMN_NAMES
from scripts.marble.stimuli import test_stimuli, flatten_stimulus

# Training stimuli: only those with a centre patch
TRAIN_NAMES = ['alone_H', 'iso_H', 'ortho_H', 'alone_V', 'iso_V', 'ortho_V']
LABELS = torch.tensor([0, 0, 0, 1, 1, 1])        # 0 = horizontal, 1 = vertical
CENTER_COLS = [2, 3]                              # col_center_H, col_center_V


def make_batch(names):
    stimuli = test_stimuli()
    return torch.stack([flatten_stimulus(stimuli[n]) for n in names])


def l23e_rates(network, batch):
    """L2/3E firing rate of each V1 column, averaged over the classification window. Shape (batch, 6)."""
    return network.read_out(network.run(batch), mode='classification')


def suppression_report(network):
    """Centre-column responses for alone / iso / ortho and the suppression index (R_ortho - R_iso) / R_ortho."""
    names = ['blank', 'alone_H', 'iso_H', 'ortho_H', 'alone_V', 'iso_V', 'ortho_V']
    with torch.no_grad():
        r = l23e_rates(network, make_batch(names))
    rest = r[0, 2].item()  # resting rate of the centre H column (blank stimulus)

    out = {}
    for ori, col in (('H', 2), ('V', 3)):
        alone, iso, ortho = (r[names.index(f'{c}_{ori}'), col].item() for c in ('alone', 'iso', 'ortho'))
        si_raw = (ortho - iso) / ortho
        # same index after subtracting the resting rate (only stimulus-evoked activity)
        si_evoked = ((ortho - rest) - (iso - rest)) / (ortho - rest)
        out[ori] = dict(alone=alone, iso=iso, ortho=ortho, si_raw=si_raw, si_evoked=si_evoked)
    return rest, out


def lateral_to_centre(network):
    """Effective lateral weights from each surround column's L2/3E onto the centre columns' L2/3E.
    Rows = target (centre H, centre V), columns = source (left_H, left_V, right_H, right_V)."""
    conn = network.connections['lateral_v1_v1']
    conn.constrain()                       # apply mask + Dale's law, as during simulation
    W = conn.W.detach()                    # (48, 48): target population x source population
    sources = [0, 1, 4, 5]                 # left_H, left_V, right_H, right_V
    table = torch.zeros(2, 4)
    for i, tgt in enumerate(CENTER_COLS):
        for j, src in enumerate(sources):
            table[i, j] = W[tgt * 8 + 0, src * 8 + 0]   # L2/3E -> L2/3E
    return table


def print_state(label, network):
    rest, rep = suppression_report(network)
    W = lateral_to_centre(network)
    print(f'\n--- {label} ---')
    print(f'resting rate centre column: {rest:.4f} Hz')
    for ori in ('H', 'V'):
        d = rep[ori]
        print(f'centre {ori}: alone {d["alone"]:.4f} | iso {d["iso"]:.4f} | ortho {d["ortho"]:.4f} '
              f'| SI raw {d["si_raw"]:+.4f} | SI evoked {d["si_evoked"]:+.4f}')
    print('lateral L2/3E -> centre L2/3E   (left_H  left_V  right_H right_V)')
    for name, row in zip(('centre_H', 'centre_V'), W):
        print(f'  {name:<9}' + ''.join(f'{w:9.4f}' for w in row))
    return rep, W


def train(seed=1, n_iter=100, lr=1e-2, lateral_scale=1.0):
    network = build_network(seed=seed, use_lateral=True, lateral_scale=lateral_scale)
    optimizer = torch.optim.Adam([p for p in network.parameters() if p.requires_grad], lr=lr)
    criterion = torch.nn.CrossEntropyLoss()
    batch = make_batch(TRAIN_NAMES)

    print(f'\n================ seed {seed} ================')
    rep_before, W_before = print_state('before training', network)

    for it in range(n_iter):
        optimizer.zero_grad()
        logits = l23e_rates(network, batch)[:, CENTER_COLS]   # (6, 2)
        loss = criterion(logits, LABELS)
        loss.backward()
        optimizer.step()
        if it % 10 == 0 or it == n_iter - 1:
            acc = (logits.argmax(1) == LABELS).float().mean().item()
            print(f'iter {it:3d}  loss {loss.item():.4f}  acc {acc:.2f}')

    rep_after, W_after = print_state('after training', network)
    return dict(before=rep_before, after=rep_after, W_before=W_before, W_after=W_after)


if __name__ == '__main__':
   results = {seed: train(seed=seed, n_iter=20) for seed in (1,)}
   torch.save(results, 'pilot_center_task_results.pt')