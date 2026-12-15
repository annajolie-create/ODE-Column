"""
Pilot: orientation pop-out task.

Task:    is the centre patch the SAME orientation as its surround (iso) or DIFFERENT (ortho)?
Readout: weighted sum (trainable linear layer) of the L2/3E rates of all 6 V1 columns.
         Without lateral connections this cannot be solved (XOR structure), so the
         no-lateral condition should stay at chance (accuracy 0.5).

Conditions (V1 only, no V2):
  1. no lateral                -> baseline, only the readout is trained
  2. lateral, scale 1,   lr 1.0 -> small start, as in the default config
  3. lateral, scale 500, lr 0.5 -> start at the strength from the strength check
"""
import torch

from scripts.marble.build_network import build_network
from scripts.marble.pilot_center_task import make_batch, l23e_rates, suppression_report

TRAIN_NAMES = ['iso_H', 'iso_V', 'ortho_H', 'ortho_V']
LABELS = torch.tensor([0, 0, 1, 1])          # 0 = same, 1 = different

CONDITIONS = [
    dict(name='no lateral',          use_lateral=False, lateral_scale=1.0,   lr=0.5),
    dict(name='lateral scale 1',     use_lateral=True,  lateral_scale=1.0,   lr=1.0),
    dict(name='lateral scale 500',   use_lateral=True,  lateral_scale=500.0, lr=0.5),
]
READOUT_LR = 0.05                             # learning rate for the linear readout
CENTRE_ONLY = True                            # True = readout only from col_center_H and col_center_V

def lateral_summary(network):
    """Mean lateral weight onto the centre columns, split by whether the surround column
    has the SAME or the OTHER orientation, and by target population (L2/3E or L2/3I)."""
    if 'lateral_v1_v1' not in network.connections:
        return None
    conn = network.connections['lateral_v1_v1']
    conn.constrain()
    W = conn.W.detach()
    same = {2: (0, 4), 3: (1, 5)}             # centre_H <- left_H, right_H ; centre_V <- left_V, right_V
    other = {2: (1, 5), 3: (0, 4)}
    out = {}
    for label, pairs in (('same', same), ('other', other)):
        for tgt_pop, tgt_name in ((0, 'E'), (1, 'I')):
            vals = [W[t * 8 + tgt_pop, s * 8 + 0] for t, srcs in pairs.items() for s in srcs]
            out[f'{label}->{tgt_name}'] = torch.stack(vals).mean().item()
    return out


def print_state(label, network):
    rest, rep = suppression_report(network)
    print(f'  [{label}] resting rate {rest:.4f}')
    for ori in ('H', 'V'):
        d = rep[ori]
        print(f'    centre {ori}: alone {d["alone"]:.4f} | iso {d["iso"]:.4f} | ortho {d["ortho"]:.4f}'
              f' | SI evoked {d["si_evoked"]:+.3f}')
    lat = lateral_summary(network)
    if lat:
        print('    lateral onto centre:  ' + '  '.join(f'{k} {v:.2f}' for k, v in lat.items()))


def train(cond, seed=1, n_iter=50):
    network = build_network(seed=seed, input_scale=6, use_lateral=cond['use_lateral'], lateral_scale=cond['lateral_scale'])    
    readout = torch.nn.Linear(2 if CENTRE_ONLY else 6, 2)
    torch.nn.init.zeros_(readout.weight)
    torch.nn.init.zeros_(readout.bias)
    param_groups = [{'params': readout.parameters(), 'lr': READOUT_LR}]
    net_params = [p for p in network.parameters() if p.requires_grad]
    if net_params:
        param_groups.append({'params': net_params, 'lr': cond['lr']})
    optimizer = torch.optim.Adam(param_groups)
    criterion = torch.nn.CrossEntropyLoss()
    batch = make_batch(TRAIN_NAMES)

    print(f'\n===== {cond["name"]} | seed {seed} =====')
    print_state('before', network)

    for it in range(n_iter):
        optimizer.zero_grad()
        rates = l23e_rates(network, batch)
        if CENTRE_ONLY:
            rates = rates[:, [2, 3]]                          
        rates = (rates - 0.18) * 100                         
        logits = readout(rates)
        loss = criterion(logits, LABELS)
        loss.backward()
        lat = network.connections['lateral_v1_v1']
        g = lat.weights.grad
        print('lateral grad:', None if g is None else g.abs().mean().item())
        print('readout grad:', readout.weight.grad.abs().mean().item())
        optimizer.step()
        if it % 10 == 0 or it == n_iter - 1:
            acc = (logits.argmax(1) == LABELS).float().mean().item()
            print(f'  iter {it:3d}  loss {loss.item():.4f}  acc {acc:.2f}')

    print_state('after', network)


if __name__ == '__main__':
    for seed in [1]:
        train(CONDITIONS[2], seed=seed, n_iter=3)