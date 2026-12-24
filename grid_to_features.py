"""Learning demo: turn a QR grid into numbers (features) a model can learn from."""
import sys
import numpy as np
from photo_to_grid import photo_to_grid


def transitions(block):
    """Share of neighbouring modules that change colour (busy = high, smooth/blank = low)."""
    if block.size < 4:
        return 0.0
    h = (block[:, 1:] != block[:, :-1]).mean()
    v = (block[1:, :] != block[:-1, :]).mean()
    return float((h + v) / 2)


def grid_to_features(grid):
    n = len(grid)
    f = {"size": n, "version": (n - 17) // 4}
    f["density"] = grid.mean()

    # four quarters of the code
    m = n // 2
    for name, part in [("tl", grid[:m, :m]), ("tr", grid[:m, m:]),
                       ("bl", grid[m:, :m]), ("br", grid[m:, m:])]:
        f["density_" + name] = part.mean()

    # centre window = middle 30 percent, where logos are placed
    c = max(3, int(n * 0.30))
    a = (n - c) // 2
    centre = grid[a:a + c, a:a + c]
    f["centre_density"] = centre.mean()
    f["centre_transitions"] = transitions(centre)

    # "rest" = every module that is not in the centre window or a finder corner
    ok = np.ones((n, n), dtype=bool)
    ok[a:a + c, a:a + c] = False
    ok[:9, :9] = ok[:9, n - 8:] = ok[n - 8:, :9] = False
    ok[6, :] = ok[:, 6] = False                                    # timing lines
    h = (grid[:, 1:] != grid[:, :-1])[ok[:, 1:] & ok[:, :-1]]
    v = (grid[1:, :] != grid[:-1, :])[ok[1:, :] & ok[:-1, :]]
    f["outer_transitions"] = float((h.mean() + v.mean()) / 2)
    f["centre_ratio"] = f["centre_transitions"] / (f["outer_transitions"] + 1e-6)
    return f


def logo_guess(f):
    """Real data looks random (ratio about 1). A logo makes the centre smooth (ratio well below 1)."""
    return f["centre_ratio"] < 0.6


if __name__ == "__main__":
    n, version, match, grid = photo_to_grid(sys.argv[1])
    f = grid_to_features(grid)
    f["finder_match"] = match
    for k, v in f.items():
        print(f"{k:20s} {v:.3f}" if isinstance(v, float) else f"{k:20s} {v}")
    print("\nLogo in the centre?", "LIKELY" if logo_guess(f) else "not likely")