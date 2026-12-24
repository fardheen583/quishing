"""Stage 7: version-shift test.
Train pixel models on QR codes at the fixed version 13 (69x69).
Test them (a) on version-13 codes of unseen domains (control) and
        (b) on the same kind of URLs made at their NATURAL version, resized to 69x69,
which is what a photographed real code looks like. Split by domain, 5 folds.
"""
import sys
import numpy as np
import pandas as pd
import qrcode
from urllib.parse import urlsplit
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

SRC = sys.argv[1] if len(sys.argv) > 1 else "urls.csv"
df = pd.read_csv(SRC)
S = 69


def matrix(url, version=None):
    qr = qrcode.QRCode(version=version, error_correction=qrcode.constants.ERROR_CORRECT_L, border=0)
    qr.add_data(url)
    qr.make(fit=version is None)
    return np.array(qr.get_matrix(), dtype=np.uint8)


def resize(m, size=S):
    idx = (np.arange(size) * len(m)) // size          # nearest neighbour keeps modules as hard blocks
    return m[np.ix_(idx, idx)]


A, B, y, hosts, vers = [], [], [], [], []
for url, label in zip(df["url"], df["label"]):
    try:
        a = matrix(url, 13)
        nat = matrix(url)
    except Exception:
        continue
    A.append(a.ravel())
    B.append(resize(nat).ravel())
    vers.append(len(nat))
    y.append(int(label))
    hosts.append((urlsplit(url).hostname or "").lower())
A, B, y = np.array(A), np.array(B), np.array(y)
groups = pd.Series(hosts).str.split(".").str[-2:].str.join(".").values
print(f"{len(y)} rows. Natural QR sizes: {dict(pd.Series(vers).value_counts().sort_index())}\n")

MODELS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=500),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0),
    "XGBoost": lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.8, eval_metric="logloss", n_jobs=1),
}
print(f"{'model':20s} {'version 13 (control)':>22s} {'natural version, resized':>26s}")
rows = []
for name, make in MODELS.items():
    ca, cb, aa, ab = [], [], [], []
    for tr, te in GroupKFold(n_splits=5).split(A, y, groups):
        m = make().fit(A[tr], y[tr])
        pa, pb = m.predict_proba(A[te])[:, 1], m.predict_proba(B[te])[:, 1]
        ca.append(accuracy_score(y[te], pa >= 0.5)); cb.append(accuracy_score(y[te], pb >= 0.5))
        aa.append(roc_auc_score(y[te], pa)); ab.append(roc_auc_score(y[te], pb))
    print(f"{name:20s} acc {np.mean(ca)*100:5.2f} AUC {np.mean(aa):.3f}    acc {np.mean(cb)*100:5.2f} AUC {np.mean(ab):.3f}")
    rows.append({"model": name, "acc_v13": np.mean(ca), "auc_v13": np.mean(aa), "acc_natural": np.mean(cb), "auc_natural": np.mean(ab)})
pd.DataFrame(rows).to_csv("version_shift_results.csv", index=False)
print("\nSaved version_shift_results.csv")