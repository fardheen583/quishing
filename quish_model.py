"""Shared link-text model code: used by train_final.py (training) and demo_app.py (prediction).
The feature code is identical to improve_full.py, so the demo sees the same features as the experiments.
"""
import math
import re
from urllib.parse import urlsplit
import numpy as np

BAD_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "link", "zip", "icu", "cfd", "support", "work"}
BRANDS = ["google", "paypal", "phonepe", "paytm", "gpay", "sbi", "hdfc", "icici", "amazon",
          "microsoft", "apple", "facebook", "instagram", "whatsapp", "npci"]
WORDS = ["login", "signin", "verify", "account", "password", "wallet", "payment", "claim", "urgent", "secure"]


def normalize(u):
    """Same cleaning as make_urls_full.py 'clean': https://host/path?query, no www., no trailing slash."""
    u = str(u).strip()
    p = urlsplit(u if "://" in u else "//" + u)
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = p.path.rstrip("/")
    return "https://" + host + path + ("?" + p.query if p.query else "")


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


def feature_row(url):
    """Numeric feature vector (text + extra link features) of one already-normalised URL."""
    host = (urlsplit(url).hostname or "").lower()
    f = text_feats(host, url)
    f.update(extra_feats(url))
    return list(f.values())


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def predict(bundle, link):
    """P(phishing) of one decoded link, plus each base model's probability."""
    url = normalize(link)
    x = np.array([feature_row(url)], dtype=float)
    P = {}
    for name in bundle["bases"]:
        if name == "XGB link features":
            P[name] = float(bundle["xgb"].predict_proba(x)[0, 1])
        elif name == "LightGBM link features":
            P[name] = float(bundle["lgbm"].predict_proba(x)[0, 1])
        elif name == "char LR":
            P[name] = float(bundle["char_lr"].predict_proba([url])[0, 1])
        elif name == "char SVM":
            P[name] = float(bundle["char_svm"].predict_proba([url])[0, 1])
    z = np.array([[logit(P[b]) for b in bundle["bases"]]])
    return float(bundle["stack"].predict_proba(z)[0, 1]), P