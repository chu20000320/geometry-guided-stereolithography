import numpy as np
from scipy import ndimage as ndi


def radial_masks(z):
    x = np.abs((np.arange(300) - 149.5) * 2)
    rx = np.clip(np.round(x / np.diff(z["r_um"])[0]).astype(int), 0, 149)
    u = z["normalized_radial_u"]
    masks = []
    for g in range(16):
        image = (u[g % 4] * 2.948 * (60 + 20 * (g // 4)) / 60)[:, rx]
        b, n = ndi.label(ndi.binary_fill_holes(image >= 1))
        masks.append(b == np.argmax(np.bincount(b.ravel())[1:]) + 1)
    return np.stack(masks)
