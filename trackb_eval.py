"""Track B evaluation: models on degraded 'photos' (trackb_features.csv + trackb_pixels.npy).

Same 10 folds split by domain for every model, so per-fold accuracies can be compared (paired t-test).
Text models read the DECODED text from the photo; if decoding failed they fall back to the grid model.
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

df = pd.read_csv("trackb_features.csv")
pix = np.load("trackb_pixels.npy")
raw = df.copy()
df["decoded_text"] = df["decoded_text"].fillna("").astype(str)
has = (df["decoded_text"].str.len() > 0).values
df["url"] = np.where(has, df["decoded_text"], df["url"])          # text models see only what the photo gave
df["host"] = df["url"].str.extract(r"//([^/]+)")[0].fillna("").str.lower()
df.to_csv("trackb_tmp.csv", index=False)
sys.argv = [sys.argv[0], "trackb_tmp.csv"]
exec(compile(open("train_model.py", encoding="utf-8").read().split("def cv(")[0], "head", "exec"))
# head defines df (with T text columns), groups, y, TEXT, text_feats
QUAL = ["finder_score", "blur_var", "contrast"]
GRID = [c for c in FEATURES if c not in ["decoded", "decoded_text", "blur_sigma", "jpeg_q", "has_logo"] + QUAL]
GRID = [c for c in GRID if c not in TEXT]
PARAMS = {"n_estimators": [100, 200, 300], "max_depth": [2, 3, 4, 6], "learning_rate": [0.03, 0.05, 0.1],
          "subsample": [0.7, 0.9, 1.0], "colsample_bytree": [0.5, 0.8, 1.0], "min_child_weight": [1, 3, 5]}


def tuned(X, yy, g):
    s = RandomizedSearchCV(XGBClassifier(eval_metric="logloss", n_jobs=1), PARAMS, n_iter=8,
                           cv=GroupKFold(3), scoring="roc_auc", random_state=0, n_jobs=1)
    return s.fit(X, yy, groups=g).best_estimator_


def xgb():
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, eval_metric="logloss", n_jobs=1)


names = ["XGBoost, raw pixels (existing)", "XGBoost, grid features", "XGBoost, grid + quality features",
         "Text ensemble (decoded text, grid fallback)"]
R = {n: {"acc": [], "auc": []} for n in names}
Xg, Xq, Xt = df[GRID].values, df[GRID + QUAL].values, df[TEXT].values
urls = df["url"].values
for k, (tr, te) in enumerate(GroupKFold(10).split(Xg, y, groups), 1):
    print(f"fold {k}/10", end="\r", flush=True)
    g = groups.values[tr]
    P = {}
    P[names[0]] = xgb().fit(pix[tr], y[tr]).predict_proba(pix[te])[:, 1]
    pg = tuned(Xg[tr], y[tr], g).predict_proba(Xg[te])[:, 1]
    P[names[1]] = pg
    P[names[2]] = tuned(Xq[tr], y[tr], g).predict_proba(Xq[te])[:, 1]
    trk = has[tr]                                   # train text models on rows whose text was read
    pt = tuned(Xt[tr][trk], y[tr][trk], g[trk]).predict_proba(Xt[te])[:, 1]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
    lr = LogisticRegression(max_iter=1000, C=3.0).fit(vec.fit_transform(urls[tr][trk]), y[tr][trk])
    pn = lr.predict_proba(vec.transform(urls[te]))[:, 1]
    P[names[3]] = np.where(has[te], (pt + pn) / 2, pg)
    for n in names:
        R[n]["acc"].append(accuracy_score(y[te], P[n] >= 0.5)); R[n]["auc"].append(roc_auc_score(y[te], P[n]))

print(" " * 20)
print(f"{len(df)} photos, decoded text for {has.mean():.1%}, has_logo {raw.has_logo.mean():.1%}")
for n in names:
    a = np.array(R[n]["acc"]) * 100
    print(f"{n:46s} acc {a.mean():5.2f} +/- {a.std():4.2f}  AUC {np.mean(R[n]['auc']):.3f}")
base = np.array(R[names[0]]["acc"]); prop = np.array(R[names[3]]["acc"])
t, p = stats.ttest_rel(prop, base)
print(f"\nPaired t-test, text ensemble vs pixel XGBoost: mean diff {100*(prop-base).mean():+.2f}, t = {t:.2f}, df = 9, p = {p:.4g}")
pd.DataFrame({n: R[n]["acc"] for n in names}).to_csv("trackb_folds.csv", index=False)
print("Saved per-fold accuracies to trackb_folds.csv")