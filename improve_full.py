"""Stage 14: the Day-1 link-text stack on ALL PhiUSIIL URLs (not just the 10,000 sample).

Only URLs are needed here (no QR images, no grid), so the whole dataset can be used.
Cleaning is the same as make_urls_full.py "clean": every URL becomes https://host/path?query
(no www., no trailing slash), labels flipped so 1 = phishing, classes balanced.

Run:
    python improve_full.py                      # builds urls_big_clean.csv (first time), then 10-fold run
    python improve_full.py --sample 40000       # quick run on 20,000 + 20,000 URLs
    python improve_full.py --fast               # 3 folds, tiny tuning (only to test the script)
Saves: improve_full_<n>.csv (per-fold accuracy) and improve_full_<n>_summary.csv
"""
import os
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

warnings.filterwarnings("ignore")
try:
    from lightgbm import LGBMClassifier
    HAVE_LGBM = True
except ImportError:
    HAVE_LGBM = False

FAST = "--fast" in sys.argv
SAMPLE = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else 0
RAW = next((a for a in sys.argv[1:] if a.endswith(".csv")), "PhiUSIIL_Phishing_URL_Dataset.csv")
BIG = "urls_big_clean.csv"


# ------------------------------------------------------------------ build the cleaned full list
def normalize(u):
    p = urlsplit(u if "://" in u else "//" + u)
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = p.path.rstrip("/")
    return "https://" + host + path + ("?" + p.query if p.query else "")


def build():
    d = pd.read_csv(RAW, usecols=lambda c: c.strip().lower() in ("url", "label"))
    d.columns = [c.strip().lower() for c in d.columns]
    d = d.dropna().drop_duplicates(subset="url")
    d["url"] = d["url"].astype(str).str.strip()
    ok = []
    for u in d["url"]:
        try:
            ok.append(normalize(u))
        except ValueError:
            ok.append("")
    d["url"] = ok
    d = d[d["url"] != ""].drop_duplicates(subset="url")
    d = d[d["url"].str.len().between(8, 300)]
    d["label"] = 1 - d["label"].astype(int)                       # 1 = phishing
    n = min(int((d.label == 1).sum()), int((d.label == 0).sum()))
    out = pd.concat([d[d.label == 1].sample(n, random_state=42), d[d.label == 0].sample(n, random_state=42)])
    out = out.sample(frac=1, random_state=42)
    out["host"] = out["url"].map(lambda u: (urlsplit(u).hostname or "").lower())
    out[["url", "host", "label"]].to_csv(BIG, index=False)
    print(f"Built {BIG}: {n} phishing + {n} legitimate = {len(out)} rows")


if not os.path.exists(BIG):
    build()
df = pd.read_csv(BIG)
if SAMPLE:
    k = SAMPLE // 2
    df = pd.concat([df[df.label == 1].sample(k, random_state=1), df[df.label == 0].sample(k, random_state=1)])
    df = df.sample(frac=1, random_state=1).reset_index(drop=True)
df["host"] = df["host"].fillna("")
urls = df["url"].values
y = df["label"].values
groups = df["host"].str.split(".").str[-2:].str.join(".")

# ------------------------------------------------------------------ features (same as train_model.py + improve2.py)
BAD_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "link", "zip", "icu", "cfd", "support", "work"}
BRANDS = ["google", "paypal", "phonepe", "paytm", "gpay", "sbi", "hdfc", "icici", "amazon",
          "microsoft", "apple", "facebook", "instagram", "whatsapp", "npci"]
WORDS = ["login", "signin", "verify", "account", "password", "wallet", "payment", "claim", "urgent", "secure"]


def entropy(s):
    return -sum((s.count(c) / len(s)) * math.log2(s.count(c) / len(s)) for c in set(s)) if s else 0.0


def text_feats(h, u):
    p = urlsplit(u if "://" in u else "//" + u)
    low = u.lower()
    return {
        "t_len": len(h), "t_dots": h.count("."), "t_hyphens": h.count("-"),
        "t_digits": sum(c.isdigit() for c in h), "t_entropy": entropy(h),
        "t_bad_tld": int(h.rsplit(".", 1)[-1] in BAD_TLDS), "t_brand": int(any(b in h for b in BRANDS)),
        "t_words": sum(w in h for w in WORDS), "t_is_ip": int(h.replace(".", "").isdigit()),
        "u_len": len(u), "u_path_len": len(p.path), "u_query_len": len(p.query),
        "u_https": int(p.scheme == "https"), "u_at": u.count("@"), "u_qmark": u.count("?"),
        "u_eq": u.count("="), "u_amp": u.count("&"), "u_pct": u.count("%"), "u_us": u.count("_"),
        "u_slash": u.count("/"), "u_upper": sum(c.isupper() for c in u),
        "u_digits": sum(c.isdigit() for c in u), "u_entropy": entropy(u),
        "u_words": sum(w in low for w in WORDS), "u_subdomains": max(0, h.count(".") - 1),
    }


import re


def extra_feats(u):
    s = str(u).lower()
    try:
        p = urlsplit(s if "://" in s else "//" + s)
        host, path, port = (p.hostname or ""), p.path, p.port is not None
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


print(f"{len(df)} rows, {y.mean():.0%} phishing, {groups.nunique()} distinct domains\nBuilding features ...", flush=True)
T = pd.DataFrame([text_feats(h, u) for h, u in zip(df["host"], urls)])
E2 = pd.DataFrame([extra_feats(u) for u in urls])
Xt = T.values
Xt2 = pd.concat([T, E2], axis=1).values

PARAMS = {"n_estimators": [100, 200, 300], "max_depth": [2, 3, 4, 6], "learning_rate": [0.03, 0.05, 0.1],
          "subsample": [0.7, 0.9, 1.0], "colsample_bytree": [0.5, 0.8, 1.0],
          "min_child_weight": [1, 3, 5], "reg_lambda": [1, 5, 10]}
N_ITER = 2 if FAST else 4


def tune_xgb(X, yy, gg):
    s = RandomizedSearchCV(XGBClassifier(eval_metric="logloss", n_jobs=-1), PARAMS, n_iter=N_ITER,
                           cv=GroupKFold(3), scoring="roc_auc", random_state=0, n_jobs=1)
    s.fit(X, yy, groups=gg)
    return s.best_params_


def char_lr():
    return make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=1000, C=3.0))


def char_svm():
    return make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=2, sublinear_tf=True,
                                         max_features=300000),
                         CalibratedClassifierCV(LinearSVC(C=0.5), method="sigmoid", cv=3))


def base_predict(name, tr, te, bp):
    if name == "char LR":
        return char_lr().fit(urls[tr], y[tr]).predict_proba(urls[te])[:, 1]
    if name == "char SVM":
        return char_svm().fit(urls[tr], y[tr]).predict_proba(urls[te])[:, 1]
    if name == "XGB link features":
        return XGBClassifier(eval_metric="logloss", n_jobs=-1, **bp).fit(Xt2[tr], y[tr]).predict_proba(Xt2[te])[:, 1]
    if name == "LightGBM link features":
        m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                           verbose=-1, n_jobs=-1)
        return m.fit(Xt2[tr], y[tr]).predict_proba(Xt2[te])[:, 1]
    raise ValueError(name)


BASES = ["XGB link features", "char LR", "char SVM"] + (["LightGBM link features"] if HAVE_LGBM else [])


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


names = ["Text XGBoost (old features)", "Previous ensemble (text XGB + char LR)", "XGBoost, old + new link features",
         "Character n-gram LR", "Character n-gram LinearSVM"] + (["LightGBM, old + new link features"] if HAVE_LGBM else []) + \
        ["Average of text models", "Stacked text ensemble"]
R = {n: {"acc": [], "prec": [], "rec": [], "f1": [], "auc": []} for n in names}


def record(name, yte, p):
    pred = (p >= 0.5).astype(int)
    r = R[name]
    r["acc"].append(accuracy_score(yte, pred)); r["prec"].append(precision_score(yte, pred, zero_division=0))
    r["rec"].append(recall_score(yte, pred)); r["f1"].append(f1_score(yte, pred)); r["auc"].append(roc_auc_score(yte, p))


FOLDS = 3 if FAST else 10
for k, (tr, te) in enumerate(GroupKFold(n_splits=FOLDS).split(Xt2, y, groups), 1):
    print(f"fold {k}/{FOLDS} ...", flush=True)
    gtr = groups.values[tr]
    bp_old = tune_xgb(Xt[tr], y[tr], gtr)
    bp = tune_xgb(Xt2[tr], y[tr], gtr)
    old = XGBClassifier(eval_metric="logloss", n_jobs=-1, **bp_old).fit(Xt[tr], y[tr]).predict_proba(Xt[te])[:, 1]
    P = {b: base_predict(b, tr, te, bp) for b in BASES}
    Z = {b: np.zeros(len(tr)) for b in BASES}
    for itr, ite in GroupKFold(n_splits=3).split(tr, groups=gtr):
        for b in BASES:
            Z[b][ite] = base_predict(b, tr[itr], tr[ite], bp)
    stk = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack([logit(Z[b]) for b in BASES]), y[tr])
    p_stack = stk.predict_proba(np.column_stack([logit(P[b]) for b in BASES]))[:, 1]
    record(names[0], y[te], old)
    record(names[1], y[te], (old + P["char LR"]) / 2)
    record(names[2], y[te], P["XGB link features"])
    record(names[3], y[te], P["char LR"])
    record(names[4], y[te], P["char SVM"])
    if HAVE_LGBM:
        record("LightGBM, old + new link features", y[te], P["LightGBM link features"])
    record("Average of text models", y[te], np.mean([P[b] for b in BASES], axis=0))
    record("Stacked text ensemble", y[te], p_stack)

print()
rows = []
for n, r in R.items():
    print(f"{n:42s} acc {np.mean(r['acc'])*100:5.2f} +/- {np.std(r['acc'])*100:4.2f}  prec {np.mean(r['prec']):.3f}  "
          f"rec {np.mean(r['rec']):.3f}  F1 {np.mean(r['f1']):.3f}  AUC {np.mean(r['auc']):.3f}")
    rows.append({"model": n, **{kk: float(np.mean(v)) for kk, v in r.items()}})
tag = str(len(df))
pd.DataFrame({n: r["acc"] for n, r in R.items()}).to_csv(f"improve_full_{tag}.csv", index=False)
pd.DataFrame(rows).to_csv(f"improve_full_{tag}_summary.csv", index=False)
print(f"\nSaved improve_full_{tag}.csv and improve_full_{tag}_summary.csv")