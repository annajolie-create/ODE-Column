import torch
import matplotlib.pyplot as plt

PATCH = 3   # Patch Size 3x3
N_POS = 3   # left, center, right positions


def make_patch(orientation): # Patch with horizontal or vertical line, or empty patch
    patch = torch.zeros(PATCH, PATCH)
    if orientation == 'H':
        patch[PATCH // 2, :] = 1.0   
    elif orientation == 'V':
        patch[:, PATCH // 2] = 1.0   
    return patch


def make_stimulus(left, center, right): # Stimulus with 3 patches (left, center, right)
    return torch.stack([make_patch(o) for o in (left, center, right)])


def flatten_stimulus(stim): # Flatten stimulus to 1D vector
    return stim.flatten()


def test_stimuli():
    return {
        'alone_H':    make_stimulus(None, 'H', None),
        'iso_H':      make_stimulus('H', 'H', 'H'),
        'ortho_H':    make_stimulus('V', 'H', 'V'),
        'surround_H': make_stimulus('H', None, 'H'),
        'alone_V':    make_stimulus(None, 'V', None),
        'iso_V':      make_stimulus('V', 'V', 'V'),
        'ortho_V':    make_stimulus('H', 'V', 'H'),
        'surround_V': make_stimulus('V', None, 'V'),
        'blank': make_stimulus(None, None, None),
    }


def plot_stimuli(stimuli):
    fig, axes = plt.subplots(1, len(stimuli), figsize=(2.5 * len(stimuli), 1.5))
    for ax, (name, stim) in zip(axes, stimuli.items()):
        image = torch.cat(list(stim), dim=1)  
        ax.imshow(image, cmap='gray_r', vmin=0, vmax=1)
        for x in (2.5, 5.5):                   
            ax.axvline(x, color='red', lw=1)
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    stimuli = test_stimuli()
    plot_stimuli(stimuli)
    print(flatten_stimulus(stimuli['ortho_V']).shape)  