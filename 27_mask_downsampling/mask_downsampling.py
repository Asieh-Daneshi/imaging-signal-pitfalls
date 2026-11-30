"""Downsampling a segmentation mask: the rule you pick changes the answer.

Thin structures (vessels, boundaries) are drawn at full resolution, the mask is
reduced by a factor of 4 with three common rules, then scaled back up and
compared with the original. Synthetic data only.
"""
import numpy as np
from scipy import ndimage

rng = np.random.default_rng(0)
N, F = 256, 4
yy, xx = np.mgrid[0:N, 0:N]


def line_mask(width):
    angle = rng.uniform(0, np.pi)
    offset = rng.uniform(-40, 40)
    nx, ny = -np.sin(angle), np.cos(angle)
    dist = (xx - N / 2) * nx + (yy - N / 2) * ny - offset
    return np.abs(dist) <= width / 2


def downsample(mask, rule):
    if rule == "nearest":
        return mask[F // 2::F, F // 2::F]
    blocks = mask.reshape(N // F, F, N // F, F).mean(axis=(1, 3))
    if rule == "mean>=0.5":
        return blocks >= 0.5
    if rule == "any":
        return blocks > 0
    raise ValueError(rule)


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else 1.0


def n_pieces(mask):
    return ndimage.label(mask, structure=np.ones((3, 3)))[1]


rules = ["nearest", "mean>=0.5", "any"]
print("Thin line at 256x256, reduced to 64x64, scaled back up. 200 random lines per width.")
print(f"{'width':>5} {'rule':>10} {'Dice':>6} {'area ratio':>11} {'pieces':>7} {'lost %':>7}")
for width in [1, 2, 3, 4, 8]:
    masks = [line_mask(width) for _ in range(200)]
    for rule in rules:
        d, a, p, lost = [], [], [], 0
        for m in masks:
            small = downsample(m, rule)
            back = np.kron(small, np.ones((F, F), dtype=bool)).astype(bool)
            d.append(dice(m, back))
            a.append(back.sum() / m.sum())
            p.append(n_pieces(small))
            lost += small.sum() == 0
        print(f"{width:>5} {rule:>10} {np.mean(d):6.3f} {np.mean(a):11.2f} "
              f"{np.mean(p):7.2f} {100 * lost / len(masks):7.1f}")

disc = (xx - N / 2) ** 2 + (yy - N / 2) ** 2 <= 40 ** 2
print("\nLarge disc (radius 40), for comparison")
for rule in rules:
    back = np.kron(downsample(disc, rule), np.ones((F, F), dtype=bool)).astype(bool)
    print(f"{rule:>10}: Dice {dice(disc, back):.3f}, area ratio {back.sum() / disc.sum():.2f}")
