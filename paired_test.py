"""Stage 9: descriptive statistics and paired t-tests on the per-fold accuracies (same 10 folds for every model).

Needs the two files made earlier:
  improve_features_full_clean.csv     (from improve.py)
  baseline_folds_urls_full_clean.csv  (from baseline_pixels.py)
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

IMP = sys.argv[1] if len(sys.argv) > 1 else "improve_features_full_clean.csv"
BASE = sys.argv[2] if len(sys.argv) > 2 else "baseline_folds_urls_full_clean.csv"
imp, base = pd.read_csv(IMP) * 100, pd.read_csv(BASE) * 100
assert len(imp) == len(base), "the two files must have the same number of folds"

print("Descriptive statistics (accuracy %, per fold)")
print(f"{'model':42s} {'N':>3s} {'mean':>7s} {'SD':>6s} {'SE':>6s}")
for name, col in [*[(f"Existing: {c}", base[c]) for c in base.columns], *[(f"Proposed: {c}", imp[c]) for c in imp.columns]]:
    n = len(col)
    print(f"{name:42s} {n:3d} {col.mean():7.2f} {col.std(ddof=1):6.2f} {col.std(ddof=1)/np.sqrt(n):6.2f}")

best_existing = base.mean().idxmax()
print(f"\nBest existing model on these folds: {best_existing} ({base[best_existing].mean():.2f}%)\n")
print("Paired t-tests (proposed minus existing)")
print(f"{'proposed':42s} {'vs':>10s} {'t':>7s} {'df':>3s} {'p-value':>9s} {'mean diff':>10s}")
for c in imp.columns:
    diff = imp[c].values - base[best_existing].values
    t, p = stats.ttest_rel(imp[c].values, base[best_existing].values)
    print(f"{c:42s} {best_existing:>10s} {t:7.2f} {len(diff)-1:3d} {p:9.4f} {diff.mean():10.2f}")
t, p = stats.ttest_rel(imp["Ensemble: text XGBoost + n-gram"].values, imp["URL-text features, tuned XGBoost"].values)
print(f"\nEnsemble vs tuned text XGBoost alone: t = {t:.2f}, p = {p:.4f}")