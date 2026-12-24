"""Stage 11: paired t-tests for the Day-1 models.
Run after improve2.py and baseline_pixels.py:   python paired_test2.py
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

NEW = sys.argv[1] if len(sys.argv) > 1 else "improve2_features_full_clean.csv"
BASE = sys.argv[2] if len(sys.argv) > 2 else "baseline_folds_urls_full_clean.csv"
REF = "Reference: old ensemble (text XGB + char LR)"
a = pd.read_csv(NEW)
b = pd.read_csv(BASE)
b = b * 100 if b.max().max() <= 1.0 else b
a = a * 100
n = min(len(a), len(b))
a, b = a.iloc[:n], b.iloc[:n]
best = b.mean().idxmax()
print(f"Folds: {n}. Best pixel baseline: {best} ({b[best].mean():.2f}%)\n")
print(f"{'model':46s} {'mean':>6s} {'SD':>5s} {'SE':>5s}")
for c in a.columns:
    print(f"{c:46s} {a[c].mean():6.2f} {a[c].std(ddof=1):5.2f} {a[c].std(ddof=1)/np.sqrt(n):5.2f}")


def test(x, y, label):
    t, p = stats.ttest_rel(x, y)
    d = (x - y)
    print(f"{label:70s} diff {d.mean():+6.2f}  t {t:7.2f}  p {p:.2g}")


print("\nAgainst the best pixel baseline:")
for c in a.columns:
    test(a[c].values, b[best].values, f"{c} vs {best}")
if REF in a.columns:
    print("\nAgainst the previous ensemble:")
    for c in a.columns:
        if c != REF:
            test(a[c].values, a[REF].values, f"{c} vs previous ensemble")