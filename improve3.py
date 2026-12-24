"""Stage 12 (Day 2): host/path models, NB-SVM, SVM 3-6 and a threshold chosen inside each training fold.

Same 10 folds, split by registered domain, as train_model.py and improve.py, so every number is comparable.
Everything that learns (tuning, the stacker) uses ONLY the training part of each fold.

Run:   python improve3.py features_full_clean.csv
Saves: improve3_<name>.csv        per-fold accuracy of every model (for the paired t-test)
       improve3_<name>_summary.csv  mean accuracy / precision / recall / F1 / AUC of every model
"""
import os
import re
import sys
import math
import warnings
from urllib.parse import urlsplit
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin

warnings.filterwarnings("ignore")
try:
    from lightgbm import LGBMClassifier
    HAVE_LGBM = True
except ImportError:
    HAVE_LGBM = False
    print("(LightGBM not installed; run  pip install lightgbm  to include it)")

SRC = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "features_full_clean.csv"
FAST = "--fast" in sys.argv                     # only for a quick test run
sys.argv = [sys.argv[0], SRC]
# reuse df, groups, y, FEATURES, TEXT, text_feats, entropy, WORDS, BRANDS from train_model.py (no experiments run)
head = open("train_model.py", encoding="utf-8").read().split("def cv(")[0]
exec(compile(head, "train_model_head", "exec"))

urls = df["url"].values if "url" in df.columns else df["host"].values


# ---------------------------------------------------------------- new link features
def extra_feats(u):
    s = str(u).lower()
    try:
        p = urlsplit(s if "://" in s else "//" + s)
        host = (p.hostname or "")
        path = p.path
        port = p.port is not None
    except ValueError:
        host, path, port = "", "", False
    labels = host.split(".") if host else [""]
    reg = ".".join(labels[-2:])
    sub = ".".join(labels[:-2])
    n = max(len(s), 1)
    letters = sum(c.isalpha() for c in s)
    digits = sum(c.isdigit() for c in s)
    toks = [t for t in re.split(r"[^a-z0-9]+", s) if t]
    runs = re.findall(r"\d+", s)
    return {
        "x_digit_ratio": digits / n, "x_letter_ratio": letters / n, "x_symbol_ratio": (n - letters - digits) / n,
        "x_tokens": len(toks), "x_max_token": max((len(t) for t in toks), default=0),
        "x_mean_token": float(np.mean([len(t) for t in toks])) if toks else 0.0,
        "x_digit_run": max((len(r) for r in runs), default=0),
        "x_host_vowels": sum(c in "aeiou" for c in host) / max(len(host), 1),
        "x_tld_len": len(labels[-1]), "x_max_label": max((len(l) for l in labels), default=0),
        "x_reg_len": len(reg), "x_reg_hyphens": reg.count("-"), "x_reg_digits": sum(c.isdigit() for c in reg),
        "x_reg_entropy": entropy(reg), "x_sub_len": len(sub), "x_sub_count": len(sub.split(".")) if sub else 0,
        "x_path_depth": path.count("/"), "x_path_dots": path.count("."),
        "x_path_words": sum(w in path for w in WORDS),
        "x_punycode": int("xn--" in host), "x_port": int(port),
        "x_brand_mismatch": int(any(b in s for b in BRANDS) and not any(b in reg for b in BRANDS)),
        "x_brand_in_sub": int(any(b in sub for b in BRANDS)),
        "x_file_ext": int(bool(re.search(r"\.(php|html?|aspx?|exe|apk|zip)$", path))),
    }


E2 = pd.DataFrame([extra_feats(u) for u in urls])
TEXT2 = TEXT + list(E2.columns)
df = pd.concat([df, E2], axis=1)
Xg, Xt, Xt2 = df[FEATURES].values, df[TEXT].values, df[TEXT2].values
print(f"{len(df)} rows, {len(E2.columns)} new link features added to the {len(TEXT)} existing ones\n")


def split_hp(u):
    s = str(u).lower()
    try:
        p = urlsplit(s if "://" in s else "//" + s)
        return (p.hostname or ""), (p.path or "") + ("?" + p.query if p.query else "")
    except ValueError:
        return "", ""


HP = [split_hp(u) for u in urls]
hosts = np.array([h for h, _ in HP], dtype=object)
paths = np.array([p for _, p in HP], dtype=object)

PARAMS = {"n_estimators": [100, 200, 300], "max_depth": [2, 3, 4, 6], "learning_rate": [0.03, 0.05, 0.1],
          "subsample": [0.7, 0.9, 1.0], "colsample_bytree": [0.5, 0.8, 1.0],
          "min_child_weight": [1, 3, 5], "reg_lambda": [1, 5, 10]}
N_ITER = 2 if FAST else 8


def tune_xgb(X, yy, gg):
    s = RandomizedSearchCV(XGBClassifier(eval_metric="logloss", n_jobs=1), PARAMS, n_iter=N_ITER,
                           cv=GroupKFold(3), scoring="roc_auc", random_state=0, n_jobs=1)
    s.fit(X, yy, groups=gg)
    return s.best_params_


class NBSVM(BaseEstimator, ClassifierMixin):
    """Naive-Bayes-weighted logistic regression on binary character n-grams (Wang & Manning, 2012)."""
    def __init__(self, C=4.0):
        self.C = C

    def fit(self, X, yy):
        self.vec_ = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, binary=True, use_idf=False,
                                    norm=None, max_features=300000)
        B = self.vec_.fit_transform(X)
        p = np.asarray(B[yy == 1].sum(0)).ravel() + 1
        q = np.asarray(B[yy == 0].sum(0)).ravel() + 1
        self.r_ = np.log((p / p.sum()) / (q / q.sum()))
        self.lr_ = LogisticRegression(C=self.C, max_iter=1000).fit(B.multiply(self.r_).tocsr(), yy)
        return self

    def predict_proba(self, X):
        return self.lr_.predict_proba(self.vec_.transform(X).multiply(self.r_).tocsr())


def char_lr(rng=(2, 4), C=3.0):
    return make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=rng, min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=1000, C=C))


def char_svm(rng=(3, 6)):
    return make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=rng, min_df=2, sublinear_tf=True,
                                         max_features=400000),
                         CalibratedClassifierCV(LinearSVC(C=0.5), method="sigmoid", cv=3))


def base_predict(name, tr, te, bp):
    """Fit base learner `name` on rows tr, return P(phishing) for rows te."""
    if name == "char LR":
        return char_lr().fit(urls[tr], y[tr]).predict_proba(urls[te])[:, 1]
    if name == "char SVM 3-6":
        return char_svm().fit(urls[tr], y[tr]).predict_proba(urls[te])[:, 1]
    if name == "host LR":
        return char_lr((2, 5)).fit(hosts[tr], y[tr]).predict_proba(hosts[te])[:, 1]
    if name == "path LR":
        return char_lr((2, 5)).fit(paths[tr], y[tr]).predict_proba(paths[te])[:, 1]
    if name == "NB-SVM":
        return NBSVM().fit(urls[tr], y[tr]).predict_proba(urls[te])[:, 1]
    if name == "XGB link features":
        return XGBClassifier(eval_metric="logloss", n_jobs=1, **bp).fit(Xt2[tr], y[tr]).predict_proba(Xt2[te])[:, 1]
    if name == "LightGBM link features":
        m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                           verbose=-1, n_jobs=1)
        return m.fit(Xt2[tr], y[tr]).predict_proba(Xt2[te])[:, 1]
    raise ValueError(name)


BASES = ["XGB link features", "char LR", "char SVM 3-6", "host LR", "path LR", "NB-SVM"] + \
        (["LightGBM link features"] if HAVE_LGBM else [])
SUBSET = ["XGB link features", "char LR", "char SVM 3-6", "NB-SVM"]      # Day-1-like models plus NB-SVM


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def best_threshold(yy, p):
    """Threshold that maximises accuracy on out-of-fold training predictions (never on the test fold)."""
    grid = np.linspace(0.3, 0.7, 41)
    return grid[int(np.argmax([accuracy_score(yy, (p >= t).astype(int)) for t in grid]))]


names = ["Reference: stacked text ensemble (Day 1 style)", "Host-only char LR", "Path-only char LR", "Char SVM 3-6",
         "NB-SVM", "Stack: Day-1 models + NB-SVM", "Stack: all models", "Stack: all models + tuned threshold"]
R = {n: {"acc": [], "prec": [], "rec": [], "f1": [], "auc": []} for n in names}
THR = []


def record(name, yte, p, thr=0.5):
    pred = (p >= thr).astype(int)
    r = R[name]
    r["acc"].append(accuracy_score(yte, pred)); r["prec"].append(precision_score(yte, pred, zero_division=0))
    r["rec"].append(recall_score(yte, pred)); r["f1"].append(f1_score(yte, pred)); r["auc"].append(roc_auc_score(yte, p))


FOLDS = 3 if FAST else 10
for k, (tr, te) in enumerate(GroupKFold(n_splits=FOLDS).split(Xt2, y, groups), 1):
    print(f"fold {k}/{FOLDS} ...", flush=True)
    gtr = groups.values[tr]
    bp = tune_xgb(Xt2[tr], y[tr], gtr)
    P = {b: base_predict(b, tr, te, bp) for b in BASES}
    inner = list(GroupKFold(n_splits=3).split(tr, groups=gtr))
    Z = {b: np.zeros(len(tr)) for b in BASES}
    for itr, ite in inner:
        for b in BASES:
            Z[b][ite] = base_predict(b, tr[itr], tr[ite], bp)

    def stack(bases):
        A = np.column_stack([logit(Z[b]) for b in bases])
        stk = LogisticRegression(C=1.0, max_iter=1000)
        stk.fit(A, y[tr])
        # out-of-fold stacker outputs on the training part, used only to choose the threshold
        oof = np.zeros(len(tr))
        for itr, ite in inner:
            oof[ite] = LogisticRegression(C=1.0, max_iter=1000).fit(A[itr], y[tr][itr]).predict_proba(A[ite])[:, 1]
        return stk.predict_proba(np.column_stack([logit(P[b]) for b in bases]))[:, 1], oof

    p_ref, _ = stack(["XGB link features", "char LR", "char SVM 3-6"] + (["LightGBM link features"] if HAVE_LGBM else []))
    p_sub, _ = stack(SUBSET)
    p_all, oof_all = stack(BASES)
    thr = best_threshold(y[tr], oof_all)
    THR.append(thr)
    record(names[0], y[te], p_ref)
    record(names[1], y[te], P["host LR"])
    record(names[2], y[te], P["path LR"])
    record(names[3], y[te], P["char SVM 3-6"])
    record(names[4], y[te], P["NB-SVM"])
    record(names[5], y[te], p_sub)
    record(names[6], y[te], p_all)
    record(names[7], y[te], p_all, thr)

print()
rows = []
for n, r in R.items():
    print(f"{n:48s} acc {np.mean(r['acc'])*100:5.2f} +/- {np.std(r['acc'])*100:4.2f}  prec {np.mean(r['prec']):.3f}  "
          f"rec {np.mean(r['rec']):.3f}  F1 {np.mean(r['f1']):.3f}  AUC {np.mean(r['auc']):.3f}")
    rows.append({"model": n, **{kk: float(np.mean(v)) for kk, v in r.items()}})
print("thresholds chosen per fold:", np.round(THR, 2))
base = os.path.basename(SRC).replace(".csv", "")
pd.DataFrame({n: r["acc"] for n, r in R.items()}).to_csv(f"improve3_{base}.csv", index=False)
pd.DataFrame(rows).to_csv(f"improve3_{base}_summary.csv", index=False)
print(f"\nSaved improve3_{base}.csv (per-fold accuracy) and improve3_{base}_summary.csv")