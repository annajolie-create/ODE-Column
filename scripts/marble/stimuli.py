import torch
import matplotlib.pyplot as plt

PATCH = 3   # Patch-Größe 3x3
N_POS = 3   # links, Zentrum, rechts


def make_patch(orientation):
    """Ein 3x3-Patch: 'H', 'V' oder None (leer)."""
    patch = torch.zeros(PATCH, PATCH)
    if orientation == 'H':
        patch[PATCH // 2, :] = 1.0   # mittlere Zeile
    elif orientation == 'V':
        patch[:, PATCH // 2] = 1.0   # mittlere Spalte
    return patch


def make_stimulus(left, center, right):
    """Stimulus aus 3 Patches, Form (3, 3, 3)."""
    return torch.stack([make_patch(o) for o in (left, center, right)])


def flatten_stimulus(stim):
    """Für das Netz: Vektor mit 27 Werten."""
    return stim.flatten()


def test_stimuli():
    """Die Bedingungen aus Dasjas Skizze."""
    return {
        'center_H': make_stimulus(None, 'H', None),
        'iso_H':    make_stimulus('H', 'H', 'H'),
        'ortho_H':  make_stimulus('V', 'H', 'V'),
        'center_V': make_stimulus(None, 'V', None),
        'iso_V':    make_stimulus('V', 'V', 'V'),
        'ortho_V':  make_stimulus('H', 'V', 'H'),
    }


def plot_stimuli(stimuli):
    fig, axes = plt.subplots(1, len(stimuli), figsize=(2.5 * len(stimuli), 1.5))
    for ax, (name, stim) in zip(axes, stimuli.items()):
        image = torch.cat(list(stim), dim=1)   # 3 Patches nebeneinander → (3, 9)
        ax.imshow(image, cmap='gray_r', vmin=0, vmax=1)
        for x in (2.5, 5.5):                   # rote Linien zwischen den Positionen
            ax.axvline(x, color='red', lw=1)
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    stimuli = test_stimuli()
    plot_stimuli(stimuli)
    print(flatten_stimulus(stimuli['ortho_V']).shape)   # sollte torch.Size([27]) sein