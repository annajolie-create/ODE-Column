import torch

from src.brain_network import BrainNetwork
from src.utils.paths import config_path
from src.utils.set_seed import set_seed
from scripts.marble.stimuli import make_stimulus, flatten_stimulus, test_stimuli, N_POS

COLUMN_NAMES = ['col_left_H', 'col_left_V', 'col_center_H', 'col_center_V', 'col_right_H', 'col_right_V']

def get_v1_rf_masks(): # Create 6 RF masks for V1 input connectionsV, right_H, right_V. 
    masks = []
    for pos in range(N_POS):
        for ori in ('H', 'V'):
            patches = [None, None, None]
            patches[pos] = ori
            masks.append(flatten_stimulus(make_stimulus(*patches)))
    return torch.stack(masks)


def initialize_v1_rfs(network_params, size_input, input_scale=1.0): # Initialize V1 input connection weights with random values based on the provided network parameters. 
    init = torch.tensor(network_params['model_params']['connection_inits']['input']).unsqueeze(1)  # (8, 1)
    mask = torch.tensor(network_params['model_params']['connection_masks']['input']).unsqueeze(1)  # (8, 1)

    n_cols = network_params['target'].num_columns
    mask = torch.tile(mask, (n_cols, size_input))                     # (48, 27)

    init = init * network_params['general_params']['synaptic_strength']['baseline']
    init = torch.tile(init, (n_cols, size_input))                     # (48, 27)
    rand_weights = abs(torch.normal(mean=init, std=0.1)) * input_scale

    rf_mask_full = get_v1_rf_masks().repeat_interleave(8, dim=0)      # (48, 27)
    mask = mask * rf_mask_full

    return rand_weights * mask, mask


def build_network(seed=1, input_scale=3,
                  use_lateral=False, lateral_scale=1.0,
                  use_v2=False, ff_scale=1.0,
                  use_feedback=False, fb_scale=1.0):
    assert not (use_feedback and not use_v2), 'Feedback braucht V2'
    set_seed(seed)
    network = BrainNetwork.from_toml(config_path('marble_params.toml'))

    # V1
    network.add_area('v1', 6)
    network.add_custom_connection('input', source='input', target='v1',
                                  initializer=initialize_v1_rfs, trainable=False,
                                  size_input=N_POS * 9, input_scale=input_scale)
    if use_lateral:
        network.add_lateral_connection('v1', trainable=True, scale=lateral_scale)

    # V2
    if use_v2:
        network.add_area('v2', 2)
        network.add_feedforward_connection('v1', 'v2', trainable=True, scale=ff_scale)
        if use_feedback:
            network.add_feedback_connection('v2', 'v1', trainable=True, scale=fb_scale)

    # Readout
    network.add_output_connection('v1')
    if use_v2:
        network.add_output_connection('v2', unique_id='output_v2')
    return network


def print_table(**kwargs):
    stimuli = test_stimuli()
    batch = torch.stack([flatten_stimulus(s) for s in stimuli.values()])
    network = build_network(**kwargs)
    network.analysis.summarize_connections()

    with torch.no_grad():
        readouts = network.read_out(network.run(batch), mode='classification')
    if not isinstance(readouts, dict):          # nur ein Output → in Dict packen
        readouts = {'output_v1_output': readouts}

    print(f'\n=== {kwargs} ===')
    for conn_name, rates in readouts.items():
        names = COLUMN_NAMES if '_v1_' in conn_name else ['col_v2_0', 'col_v2_1']
        print(f'\n{conn_name}')
        print(' ' * 12 + ''.join(f'{c:>14}' for c in names))
        for stim_name, row in zip(stimuli.keys(), rates):
            print(f'{stim_name:<12}' + ''.join(f'{r:14.3f}' for r in row))


def plot_input_curve():
    import matplotlib.pyplot as plt

    stim = flatten_stimulus(make_stimulus(None, 'H', None)).unsqueeze(0)
    scales = [1, 2, 3, 4, 5, 6, 7, 8, 10]
    rates_pref, rates_nonpref = [], []

    for scale in scales:
        network = build_network(input_scale=scale)
        with torch.no_grad():
            r = network.read_out(network.run(stim), mode='classification')[0]
        rates_pref.append(r[2].item())
        rates_nonpref.append(r[3].item())

    plt.plot(scales, rates_pref, 'o-', label='col_center_H (prefered)')
    plt.plot(scales, rates_nonpref, 'o-', label='col_center_V (non-prefered)')
    plt.axhline(0.18, color='gray', ls='--', label='silent threshold')
    plt.xlabel('input_scale')
    plt.ylabel('fire rate L2/3E')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    for seed in [1, 2, 3]:
        print_table(use_v2=True, ff_scale=1000, seed=seed)