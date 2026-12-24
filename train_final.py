
"""Stage 15: train the final link-text ensemble on ALL cleaned URLs and save it for the demo.

Same models and stacking as improve_full.py (tuned XGBoost, LightGBM, character LR, character SVM, logistic stacker).
The stacker learns from out-of-fold probabilities (3 folds split by domain); then every base model is refit on all data.

Run:   python train_final.py                (uses urls_big_clean.csv, writes quish_model.joblib)
       python train_final.py --sample 20000 (quick test)
"""
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from quish_model import feature_row, logit

warnings.filterwarnings("ignore")
try:
    from lightgbm import LGBMClassifier
    HAVE_LGBM = True
except ImportError:
    HAVE_LGBM = False

SAMPLE = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else 0
df = pd.read_csv("urls_big_clean.csv")
if SAMPLE:
    k = SAMPLE // 2
    df = pd.concat([df[df.label == 1].sample(k, random_state=1), df[df.label == 0].sample(k, random_state=1)])
df = df.sample(frac=1, random_state=1).reset_index(drop=True)
df["host"] = df["host"].fillna("")
urls, y = df["url"].values, df["label"].values
groups = df["host"].str.split(".").str[-2:].str.join(".").values
print(f"{len(df)} URLs, {y.mean():.0%} phishing", flush=True)
X = np.array([feature_row(u) for u in urls], dtype=float)

PARAMS = {"n_estimators": [100, 200, 300], "max_depth": [2, 3, 4, 6], "learning_rate": [0.03, 0.05, 0.1],
          "subsample": [0.7, 0.9, 1.0], "colsample_bytree": [0.5, 0.8, 1.0],
          "min_child_weight": [1, 3, 5], "reg_lambda": [1, 5, 10]}
s = RandomizedSearchCV(XGBClassifier(eval_metric="logloss", n_jobs=-1), PARAMS, n_iter=4, cv=GroupKFold(3),
                       scoring="roc_auc", random_state=0, n_jobs=1)
s.fit(X, y, groups=groups)
bp = s.best_params_
print("XGBoost parameters:", bp, flush=True)


def new(name):
    if name == "XGB link features":
        return XGBClassifier(eval_metric="logloss", n_jobs=-1, **bp)
    if name == "LightGBM link features":
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                              colsample_bytree=0.8, verbose=-1, n_jobs=-1)
    if name == "char LR":
        return make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
                             LogisticRegression(max_iter=1000, C=3.0))
    return make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=2, sublinear_tf=True,
                                         max_features=300000),
                         CalibratedClassifierCV(LinearSVC(C=0.5), method="sigmoid", cv=3))


def fit_predict(name, tr, te):
    m = new(name)
    if name in ("XGB link features", "LightGBM link features"):
        return m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return m.fit(urls[tr], y[tr]).predict_proba(urls[te])[:, 1]


BASES = ["XGB link features", "char LR", "char SVM"] + (["LightGBM link features"] if HAVE_LGBM else [])
Z = {b: np.zeros(len(df)) for b in BASES}
for i, (tr, te) in enumerate(GroupKFold(3).split(X, y, groups), 1):
    print(f"out-of-fold round {i}/3 ...", flush=True)
    for b in BASES:
        Z[b][te] = fit_predict(b, tr, te)
stack = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack([logit(Z[b]) for b in BASES]), y)
print("stacker weights:", dict(zip(BASES, np.round(stack.coef_[0], 2))), flush=True)

allrows = np.arange(len(df))
bundle = {"bases": BASES, "stack": stack}
for b in BASES:
    print(f"fitting {b} on all data ...", flush=True)
    m = new(b)
    m.fit(X, y) if b in ("XGB link features", "LightGBM link features") else m.fit(urls, y)
    bundle[{"XGB link features": "xgb", "LightGBM link features": "lgbm",
            "char LR": "char_lr", "char SVM": "char_svm"}[b]] = m
joblib.dump(bundle, "quish_model.joblib", compress=3)
print("Saved quish_model.joblib")