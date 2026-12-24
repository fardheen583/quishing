"""Stage 4: urls.csv (url,label) -> features.csv (one row per QR code).

For training we do not need photos: the exact module grid comes straight from the URL.
The SAME grid_to_features() is used later on grids rebuilt from real photos.
"""
import sys
import numpy as np
import pandas as pd
import qrcode
from urllib.parse import urlsplit
from grid_to_features import grid_to_features


def url_to_grid(url):
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=0)
    qr.add_data(url)
    qr.make(fit=True)
    return np.array(qr.get_matrix(), dtype=int)       # 1 = black module


def main(src="urls.csv", dst="features.csv"):
    df = pd.read_csv(src)
    rows, skipped = [], 0
    for url, label in zip(df["url"], df["label"]):
        try:
            f = grid_to_features(url_to_grid(url))
        except Exception:
            skipped += 1
            continue
        f["url"] = url
        f["host"] = (urlsplit(url).hostname or "").lower()
        f["url_len"] = len(url)          # kept only for analysis, NOT used for training
        f["label"] = int(label)
        rows.append(f)
    out = pd.DataFrame(rows)
    out.to_csv(dst, index=False)
    print(f"Wrote {len(out)} rows to {dst} (skipped {skipped}).")
    print(out.groupby("label")[["version", "density", "centre_ratio"]].mean().round(3))


if __name__ == "__main__":
    main(*sys.argv[1:3])