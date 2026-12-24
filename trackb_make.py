"""Track B: make degraded 'photos' of QR codes and rebuild features from them.

usage:  python trackb_make.py urls_full_clean.csv  [N]   ->  trackb_features.csv
For every URL: draw the QR code, apply random photo damage (tilt, blur, noise, light, JPEG,
logo), then run the SAME steps as for a real photo: detect -> warp -> grid -> features.
Nothing is opened; the decoded text is only kept as a string.
"""
import sys
import cv2
import numpy as np
import pandas as pd
import qrcode
from urllib.parse import urlsplit
from grid_to_features import grid_to_features
from photo_to_grid import sample, score

rng = np.random.default_rng(42)
DET = cv2.QRCodeDetector()


def draw(url, logo):
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=4, box_size=8)
    qr.add_data(url)
    qr.make(fit=True)
    img = np.array(qr.make_image().convert("L"))
    if logo:                                   # grey-white square in the centre, 18-22% of the side
        h, w = img.shape
        s = int(w * rng.uniform(0.18, 0.22)); y0, x0 = (h - s) // 2, (w - s) // 2
        img[y0:y0 + s, x0:x0 + s] = 255
        img[y0 + s // 4:y0 + 3 * s // 4, x0 + s // 4:x0 + 3 * s // 4] = rng.integers(40, 140)
    return img


def degrade(img):
    h, w = img.shape
    S = 420
    canvas = np.full((S, S), rng.integers(120, 230), np.uint8)
    canvas = cv2.add(canvas, (np.linspace(0, rng.uniform(0, 40), S)[None, :] * np.ones((S, 1))).astype(np.uint8))
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    base = np.float32([[70, 70], [S - 70, 70], [S - 70, S - 70], [70, S - 70]])
    dst = base + rng.uniform(-35, 35, (4, 2)).astype(np.float32)          # tilt / perspective
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, M, (S, S), borderValue=int(canvas.mean()))
    mask = cv2.warpPerspective(np.full_like(img, 255), M, (S, S))
    out = np.where(mask > 128, warped, canvas).astype(np.float32)
    out = out * rng.uniform(0.6, 1.1) + rng.uniform(-30, 30)               # light
    sig = rng.uniform(0, 2.4)
    if sig > 0.2:
        out = cv2.GaussianBlur(out, (0, 0), sig)                             # blur
    out += rng.normal(0, rng.uniform(0, 18), out.shape)                      # noise
    out = np.clip(out, 0, 255).astype(np.uint8)
    q = int(rng.integers(40, 90))
    out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 0)
    return out, sig, q


def rebuild(gray):
    """detect -> warp to 300x300 -> pixels (69x69) + module grid + decoded text."""
    text, pts, _ = DET.detectAndDecode(gray)
    if pts is None:
        ok, pts = False, None
    pts = None if pts is None else pts.reshape(-1, 2).astype(np.float32)
    if pts is None or len(pts) != 4:
        return None
    dst = np.float32([[0, 0], [299, 0], [299, 299], [0, 299]])
    crop = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(pts, dst), (300, 300))
    best = max(range(21, 106, 4), key=lambda n: score(sample(crop, n)))
    grid = sample(crop, best)
    _, bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pix = (cv2.resize(bw, (69, 69), interpolation=cv2.INTER_AREA) < 128).astype(np.uint8).ravel()
    return text, grid, pix, score(grid), crop


def main(src, n=None):
    df = pd.read_csv(src)
    if n: df = df.sample(int(n), random_state=1)
    rows, pixrows, fail = [], [], 0
    for url, label in zip(df["url"], df["label"]):
        try:
            logo = rng.random() < 0.3
            gray, sig, q = degrade(draw(url, logo))
            r = rebuild(gray)
            if r is None:
                fail += 1; continue
            text, grid, pix, fs, crop = r
            f = grid_to_features(grid)
            f.update(url=url, host=(urlsplit(url).hostname or "").lower(), label=int(label),
                     decoded=int(text == url), decoded_text=text, finder_score=fs,
                     blur_var=cv2.Laplacian(crop, cv2.CV_64F).var(), contrast=float(crop.std()),
                     blur_sigma=sig, jpeg_q=q, has_logo=int(logo))
            rows.append(f); pixrows.append(pix)
        except Exception:
            fail += 1
    out = pd.DataFrame(rows)
    out.to_csv("trackb_features.csv", index=False)
    np.save("trackb_pixels.npy", np.array(pixrows, dtype=np.uint8))
    print(f"{len(out)} rebuilt, {fail} not detected ({fail/(len(out)+fail):.1%}); "
          f"decoded exactly: {out.decoded.mean():.1%}; logo share {out.has_logo.mean():.1%}")
    print(out.groupby("label")[["finder_score", "decoded", "blur_var"]].mean().round(3))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)