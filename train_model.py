"""Stage 5: train XGBoost on features.csv with a split by website (no leakage).

Prints cross-validated accuracy / precision / recall / F1 / AUC, compares with two
"shortcut" baselines, and shows which features the model uses.
"""
import os
import sys
import math
from urllib.parse import urlsplit
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

SRC = sys.argv[1] if len(sys.argv) > 1 else "features.csv"
df = pd.read_csv(SRC)

# group = registered domain (last two labels), so one site/domain never sits in train AND test
groups = df["host"].str.split(".").str[-2:].str.join(".")
y = df["label"].values

DROP = ["url", "host", "url_len", "label", "size"]            # size repeats version
FEATURES = [c for c in df.columns if c not in DROP]

# ---- text features from the host name / URL (the "content" branch) ----
BAD_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "link", "zip", "icu", "cfd", "support", "work"}
BRANDS = ["google", "paypal", "phonepe", "paytm", "gpay", "sbi", "hdfc", "icici", "amazon",
          "microsoft", "apple", "facebook", "instagram", "whatsapp", "npci"]
WORDS = ["login", "signin", "verify", "account", "password", "wallet", "payment", "claim", "urgent", "secure"]


def entropy(s):
    return -sum((s.count(c) / len(s)) * math.log2(s.count(c) / len(s)) for c in set(s)) if s else 0.0


def text_feats(h, u=None):
    f = {
        "t_len": len(h), "t_dots": h.count("."), "t_hyphens": h.count("-"),
        "t_digits": sum(c.isdigit() for c in h), "t_entropy": entropy(h),
        "t_bad_tld": int(h.rsplit(".", 1)[-1] in BAD_TLDS),
        "t_brand": int(any(b in h for b in BRANDS)),
        "t_words": sum(w in h for w in WORDS),
        "t_is_ip": int(h.replace(".", "").isdigit()),
    }
    if u is not None:                                   # full-URL extras (path, query, symbols)
        p = urlsplit(u if "://" in u else "//" + u)
        low = u.lower()
        f.update({
            "u_len": len(u), "u_path_len": len(p.path), "u_query_len": len(p.query),
            "u_https": int(p.scheme == "https"), "u_at": u.count("@"), "u_qmark": u.count("?"),
            "u_eq": u.count("="), "u_amp": u.count("&"), "u_pct": u.count("%"), "u_us": u.count("_"),
            "u_slash": u.count("/"), "u_upper": sum(c.isupper() for c in u),
            "u_digits": sum(c.isdigit() for c in u), "u_entropy": entropy(u),
            "u_words": sum(w in low for w in WORDS), "u_subdomains": max(0, h.count(".") - 1),
        })
    return f


T = pd.DataFrame([text_feats(h, u) for h, u in zip(df["host"], df["url"])]) if "url" in df.columns \
    else pd.DataFrame([text_feats(h) for h in df["host"]])
df = pd.concat([df, T], axis=1)
TEXT = list(T.columns)


def cv(cols, name, make_model, folds=10):
    X = df[cols].values
    res = {"acc": [], "prec": [], "rec": [], "f1": [], "auc": []}
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        m = make_model()
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        res["acc"].append(accuracy_score(y[te], pred))
        res["prec"].append(precision_score(y[te], pred, zero_division=0))
        res["rec"].append(recall_score(y[te], pred))
        res["f1"].append(f1_score(y[te], pred))
        res["auc"].append(roc_auc_score(y[te], p))
    print(f"{name:34s} acc {np.mean(res['acc'])*100:5.2f} +/- {np.std(res['acc'])*100:4.2f}  "
          f"prec {np.mean(res['prec']):.3f}  rec {np.mean(res['rec']):.3f}  "
          f"F1 {np.mean(res['f1']):.3f}  AUC {np.mean(res['auc']):.3f}")
    return res


def xgb():
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", n_jobs=1)


print(f"{len(df)} rows, {y.mean():.0%} phishing, {groups.nunique()} distinct domains, 10-fold split by domain\n")
full = cv(FEATURES, "XGBoost, all grid features", xgb)
cv(["version"], "XGBoost, version only", xgb)
cv(["url_len"], "XGBoost, URL length only (shortcut)", xgb)
cv(TEXT, "XGBoost, URL-text features", xgb)
both = cv(FEATURES + TEXT, "XGBoost, grid + URL-text", xgb)

# which features matter (fit once on everything, for explanation only)
m = xgb().fit(df[FEATURES + TEXT].values, y)
imp = pd.Series(m.feature_importances_, index=FEATURES + TEXT).sort_values(ascending=False)
print("\nFeature importance:")
print(imp.round(3).to_string())

OUT = "fold_results_" + os.path.basename(SRC).replace(".csv", "") + ".csv"
pd.DataFrame({"fold": range(1, len(full["acc"]) + 1), "grid_acc": full["acc"], "grid_auc": full["auc"],
              "combined_acc": both["acc"], "combined_auc": both["auc"]}).to_csv(OUT, index=False)
print(f"\nSaved {OUT} (used later for the paired t-test).")