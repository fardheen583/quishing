"""Cross-dataset test: train on PhiUSIIL (features_full_clean.csv), test on a DIFFERENT source (urls.csv).

usage: python cross_dataset.py features_full_clean.csv urls.csv
Both sides are reduced to the host name (https://host/) so the format cannot be a shortcut, because the
second list contains host names only. Test domains that also occur in the training data are removed.
Models: host-text XGBoost, char n-gram LR, word+char n-gram LR, and the ensemble.
"""
import sys
import numpy as np
import pandas as pd
from urllib.parse import urlsplit
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_union
from xgboost import XGBClassifier

TRAIN, TEST = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], TRAIN]
exec(compile(open("train_model.py", encoding="utf-8").read().split("def cv(")[0], "head", "exec"))  # text_feats

tr = pd.read_csv(TRAIN)[["url", "label"]]
te = pd.read_csv(TEST)[["url", "label"]]


def host_of(u):
    return (urlsplit(u if "://" in u else "//" + u).hostname or "").lower()


for d in (tr, te):
    d["host"] = d["url"].map(host_of)
    d["h"] = "https://" + d["host"] + "/"
reg = lambda h: ".".join(h.split(".")[-2:])
before = len(te)
te = te[~te["host"].map(reg).isin(set(tr["host"].map(reg)))].reset_index(drop=True)
print(f"train {len(tr)} URLs ({tr.label.mean():.0%} phishing) | test {len(te)} of {before} "
      f"({te.label.mean():.0%} phishing) after removing shared domains")

Xtr = pd.DataFrame([text_feats(h) for h in tr["host"]]).values
Xte = pd.DataFrame([text_feats(h) for h in te["host"]]).values
ytr, yte = tr["label"].values, te["label"].values
P = {}
P["Host-text XGBoost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                       colsample_bytree=0.8, eval_metric="logloss", n_jobs=1).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
v = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
P["Char n-gram LR"] = LogisticRegression(max_iter=1000, C=3.0).fit(v.fit_transform(tr["h"]), ytr).predict_proba(v.transform(te["h"]))[:, 1]
u = make_union(TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
               TfidfVectorizer(analyzer="word", token_pattern=r"[A-Za-z0-9]+", min_df=2, sublinear_tf=True))
P["Word+char n-gram LR"] = LogisticRegression(max_iter=1000, C=3.0).fit(u.fit_transform(tr["h"]), ytr).predict_proba(u.transform(te["h"]))[:, 1]
P["Ensemble (XGBoost + char n-gram)"] = (P["Host-text XGBoost"] + P["Char n-gram LR"]) / 2
print()
for n, p in P.items():
    pr = (p >= 0.5).astype(int)
    print(f"{n:34s} acc {accuracy_score(yte, pr)*100:5.2f}  prec {precision_score(yte, pr, zero_division=0):.3f}  "
          f"rec {recall_score(yte, pr):.3f}  AUC {roc_auc_score(yte, p):.3f}")
print("\nShortcut check - always predict the majority class:", f"{max(yte.mean(), 1-yte.mean())*100:.2f}%")