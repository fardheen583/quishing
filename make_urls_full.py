"""Build urls_full.csv (url,label) with FULL URLs from the PhiUSIIL dataset.

PhiUSIIL_Phishing_URL_Dataset.csv has a URL column and a label column
where label 1 = legitimate and 0 = phishing. We flip it so that 1 = phishing (as everywhere else).

Usage: python make_urls_full.py PhiUSIIL_Phishing_URL_Dataset.csv 1000         -> urls_full.csv
       python make_urls_full.py PhiUSIIL_Phishing_URL_Dataset.csv 1000 clean   -> urls_full_clean.csv

"clean" removes formatting differences between the two lists (http/https, www., trailing slash),
so the model cannot use them as shortcuts: every URL becomes  https://host/path?query
"""
import sys
from urllib.parse import urlsplit
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "PhiUSIIL_Phishing_URL_Dataset.csv"
n = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 5000
CLEAN = "clean" in sys.argv
OUT = "urls_full_clean.csv" if CLEAN else "urls_full.csv"


def normalize(u):
    p = urlsplit(u if "://" in u else "//" + u)
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = p.path.rstrip("/")
    return "https://" + host + path + ("?" + p.query if p.query else "")


df = pd.read_csv(src, usecols=lambda c: c.strip().lower() in ("url", "label"))
df.columns = [c.strip().lower() for c in df.columns]
df = df.dropna().drop_duplicates(subset="url")
df["url"] = df["url"].astype(str).str.strip()
if CLEAN:
    df["url"] = df["url"].map(normalize)
    df = df.drop_duplicates(subset="url")
df = df[df["url"].str.len().between(8, 300)]          # keep URLs that fit a QR code comfortably
df["label"] = 1 - df["label"].astype(int)             # 1 = phishing, 0 = legitimate

n = min(n, int((df["label"] == 1).sum()), int((df["label"] == 0).sum()))
out = pd.concat([df[df["label"] == 1].sample(n, random_state=42),
                 df[df["label"] == 0].sample(n, random_state=42)]).sample(frac=1, random_state=42)
out[["url", "label"]].to_csv(OUT, index=False)
print(f"Wrote {OUT}: {n} phishing + {n} legitimate = {len(out)} rows.")
print("Mean URL length  phishing:", round(out[out.label == 1].url.str.len().mean(), 1),
      " legitimate:", round(out[out.label == 0].url.str.len().mean(), 1))
print("Share of URLs with a path or query  phishing:",
      round((out[out.label == 1].url.map(lambda u: urlsplit(u).path not in ("", "/") or bool(urlsplit(u).query))).mean(), 2),
      " legitimate:",
      round((out[out.label == 0].url.map(lambda u: urlsplit(u).path not in ("", "/") or bool(urlsplit(u).query))).mean(), 2))
print(out.head(5).to_string(index=False))