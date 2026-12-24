"""Stage 6: the 'existing models' baseline. Raw pixels of a fixed-size QR (version 13, 69x69),
the setting of Trad and Chehab (2025). Same URLs, same split by domain as train_model.py.
"""
import os
import sys
import numpy as np
import pandas as pd
import qrcode
from urllib.parse import urlsplit
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

SRC = sys.argv[1] if len(sys.argv) > 1 else "urls.csv"
df = pd.read_csv(SRC)


def pixels(url):
    qr = qrcode.QRCode(version=13, error_correction=qrcode.constants.ERROR_CORRECT_L, border=0)
    qr.add_data(url)
    qr.make(fit=False)                       # fixed version 13 = 69 x 69
    return np.array(qr.get_matrix(), dtype=np.uint8).ravel()


X, y, hosts, skipped = [], [], [], 0
for url, label in zip(df["url"], df["label"]):
    try:
        X.append(pixels(url))
    except Exception:
        skipped += 1
        continue
    y.append(int(label))
    hosts.append((urlsplit(url).hostname or "").lower())
X, y = np.array(X), np.array(y)
groups = pd.Series(hosts).str.split(".").str[-2:].str.join(".").values
print(f"{len(y)} rows ({skipped} skipped as too long for version 13), {X.shape[1]} pixel features, {len(set(groups))} distinct domains\n")

MODELS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=500),
    "Decision Tree": lambda: DecisionTreeClassifier(max_depth=10, random_state=0),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0),
    "Naive Bayes": lambda: GaussianNB(),
    "XGBoost": lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.8, eval_metric="logloss", n_jobs=1),
}
try:
    from lightgbm import LGBMClassifier
    MODELS["LightGBM"] = lambda: LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1, n_jobs=1)
except ImportError:
    print("(LightGBM not installed; run  pip install lightgbm  to include it)\n")

rows, folds = [], {}
for name, make in MODELS.items():
    r = {"acc": [], "prec": [], "rec": [], "f1": [], "auc": []}
    for tr, te in GroupKFold(n_splits=10).split(X, y, groups):
        m = make().fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        r["acc"].append(accuracy_score(y[te], pred)); r["prec"].append(precision_score(y[te], pred, zero_division=0))
        r["rec"].append(recall_score(y[te], pred)); r["f1"].append(f1_score(y[te], pred)); r["auc"].append(roc_auc_score(y[te], p))
    print(f"{name:20s} acc {np.mean(r['acc'])*100:5.2f} +/- {np.std(r['acc'])*100:4.2f}  prec {np.mean(r['prec']):.3f}  "
          f"rec {np.mean(r['rec']):.3f}  F1 {np.mean(r['f1']):.3f}  AUC {np.mean(r['auc']):.3f}")
    folds[name] = r["acc"]
    rows.append({"model": name, **{k: np.mean(v) for k, v in r.items()}})
base = os.path.basename(SRC).replace(".csv", "")
pd.DataFrame(rows).to_csv(f"baseline_results_{base}.csv", index=False)
pd.DataFrame(folds).to_csv(f"baseline_folds_{base}.csv", index=False)
print(f"\nSaved baseline_results_{base}.csv and baseline_folds_{base}.csv (per-fold accuracies)")