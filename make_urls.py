"""Build urls.csv (url,label) from phish.txt and tranco.csv.

phish.txt  : one phishing URL per line (any form: http://..., https://..., or bare host)
tranco.csv : Tranco list, lines like  1,google.com   (rank,domain; header optional)
Usage: python make_urls.py 1000          -> urls.csv       (legit = Tranco top 100,000)
       python make_urls.py 1000 deep     -> urls_deep.csv  (legit = Tranco rank 100,001 and below)
"""
import csv
import random
import sys
from urllib.parse import urlsplit

random.seed(42)
N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 1000
DEEP = "deep" in sys.argv
OUT = "urls_deep.csv" if DEEP else "urls.csv"


def host_of(text):
    text = text.strip().strip('"').strip()
    if not text:
        return None
    parsed = urlsplit(text if "://" in text else "//" + text)
    host = (parsed.hostname or "").lower().rstrip(".")
    if "." not in host or len(host) > 80:
        return None
    return host


def host_url(host):
    return f"https://{host}/"


# phishing hosts
phish = set()
with open("phish.txt", encoding="utf-8", errors="ignore") as f:
    for line in f:
        h = host_of(line)
        if h:
            phish.add(h)

# legitimate hosts: 100,000 hosts from Tranco (top ranks, or ranks below 100,000 with "deep")
legit = []
with open("tranco.csv", encoding="utf-8", errors="ignore") as f:
    for i, row in enumerate(csv.reader(f)):
        if DEEP and i < 100000:          # skip the famous top 100,000
            continue
        if not row:
            continue
        h = host_of(row[-1])
        if h and h not in phish:
            legit.append(h)
        if len(legit) >= 100000:
            break

phish = sorted(phish)
n = min(N, len(phish), len(legit))
rows = [(host_url(h), 1) for h in random.sample(phish, n)] + \
       [(host_url(h), 0) for h in random.sample(legit, n)]
random.shuffle(rows)

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["url", "label"])
    w.writerows(rows)
print(f"phishing hosts available: {len(phish)}, legitimate: {len(legit)}")
print(f"Wrote {OUT} with {n} phishing + {n} legitimate = {len(rows)} rows.")