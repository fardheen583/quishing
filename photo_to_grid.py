"""Learning demo: turn a QR crop (image) into a grid of 0/1 modules."""
import sys
import cv2
import numpy as np

FINDER = np.array([[1,1,1,1,1,1,1],[1,0,0,0,0,0,1],[1,0,1,1,1,0,1],[1,0,1,1,1,0,1],
                   [1,0,1,1,1,0,1],[1,0,0,0,0,0,1],[1,1,1,1,1,1,1]])

def sample(gray, n):
    """Cut the image into n x n cells and read the centre of each cell."""
    h, w = gray.shape
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys = ((np.arange(n) + 0.5) * h / n).astype(int)
    xs = ((np.arange(n) + 0.5) * w / n).astype(int)
    return (bw[np.ix_(ys, xs)] < 128).astype(int)      # 1 = black module

def score(grid):
    """How well do the three corner squares look like real finder patterns?"""
    n = len(grid)
    corners = [grid[:7, :7], grid[:7, n-7:], grid[n-7:, :7]]
    return sum((c == FINDER).mean() for c in corners) / 3

def photo_to_grid(path):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit("Could not read " + path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    best = max(range(21, 106, 4), key=lambda n: score(sample(gray, n)))   # versions 1..22
    grid = sample(gray, best)
    return best, (best - 17) // 4, score(grid), grid

if __name__ == "__main__":
    n, version, s, grid = photo_to_grid(sys.argv[1])
    print(f"Grid size: {n} x {n}  (QR version {version}), finder match {s:.2f}")
    print(f"Black modules: {grid.mean():.1%}")
    for row in grid:
        print("".join("█" if c else " " for c in row))