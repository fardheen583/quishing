"""Stage 8: honest improvement. Tuning happens INSIDE each training fold, never on the test fold.

Compares: grid (tuned), URL-text (tuned), character n-gram model, and an ensemble of the text models,
with and without the grid. Same 10 folds, split by domain, as train_model.py.
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

SRC = sys.argv[1] if len(sys.argv) > 1 else "features_full_clean.csv"
df = pd.read_csv(SRC)
sys.argv = [sys.argv[0], SRC]
# reuse the text-feature code from train_model.py without running its experiments
src = open("train_model.py", encoding="utf-8").read().split("def cv(")[0]
exec(compile(src, "train_model_head", "exec"))        # defines df, groups, y, FEATURES, TEXT, text_feats

urls = df["url"].values if "url" in df.columns else df["host"].values
PARAMS = {"n_estimators": [100, 200, 300], "max_depth": [2, 3, 4, 6], "learning_rate": [0.03, 0.05, 0.1],
          "subsample": [0.7, 0.9, 1.0], "colsample_bytree": [0.5, 0.8, 1.0],
          "min_child_weight": [1, 3, 5], "reg_lambda": [1, 5, 10]}


def tuned_xgb(Xtr, ytr, gtr):
    base = XGBClassifier(eval_metric="logloss", n_jobs=1)
    s = RandomizedSearchCV(base, PARAMS, n_iter=8, cv=GroupKFold(3), scoring="roc_auc", random_state=0, n_jobs=1)
    s.fit(Xtr, ytr, groups=gtr)
    return s.best_estimator_


def metrics(res, yte, p):
    pred = (p >= 0.5).astype(int)
    res["acc"].append(accuracy_score(yte, pred)); res["prec"].append(precision_score(yte, pred, zero_division=0))
    res["rec"].append(recall_score(yte, pred)); res["f1"].append(f1_score(yte, pred)); res["auc"].append(roc_auc_score(yte, p))


names = ["Grid features, tuned XGBoost", "URL-text features, tuned XGBoost", "Character n-gram + Logistic Regression",
         "Ensemble: text XGBoost + n-gram", "Ensemble: grid + text XGBoost + n-gram"]
R = {n: {"acc": [], "prec": [], "rec": [], "f1": [], "auc": []} for n in names}
Xg, Xt = df[FEATURES].values, df[TEXT].values

for k, (tr, te) in enumerate(GroupKFold(n_splits=10).split(Xg, y, groups), 1):
    print(f"fold {k}/10", end="\r", flush=True)
    g_tr = groups.values[tr]
    mg = tuned_xgb(Xg[tr], y[tr], g_tr); pg = mg.predict_proba(Xg[te])[:, 1]
    mt = tuned_xgb(Xt[tr], y[tr], g_tr); pt = mt.predict_proba(Xt[te])[:, 1]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True, lowercase=True)
    A = vec.fit_transform(urls[tr]); lr = LogisticRegression(max_iter=1000, C=3.0).fit(A, y[tr])
    pn = lr.predict_proba(vec.transform(urls[te]))[:, 1]
    metrics(R[names[0]], y[te], pg)
    metrics(R[names[1]], y[te], pt)
    metrics(R[names[2]], y[te], pn)
    metrics(R[names[3]], y[te], (pt + pn) / 2)
    metrics(R[names[4]], y[te], (pg + pt + pn) / 3)

print(" " * 20)
for n, r in R.items():
    print(f"{n:42s} acc {np.mean(r['acc'])*100:5.2f} +/- {np.std(r['acc'])*100:4.2f}  prec {np.mean(r['prec']):.3f}  "
          f"rec {np.mean(r['rec']):.3f}  F1 {np.mean(r['f1']):.3f}  AUC {np.mean(r['auc']):.3f}")
OUT = "improve_" + os.path.basename(SRC).replace(".csv", "") + ".csv"
pd.DataFrame({n: r["acc"] for n, r in R.items()}).to_csv(OUT, index=False)
print(f"\nSaved per-fold accuracies to {OUT}")