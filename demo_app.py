"""Quishing detection demo (Module 6) - run with:  streamlit run demo_app.py

Input : photo upload, browser camera, or a phone IP-camera snapshot.
Output: decoded link, straightened code, rebuilt module grid, features,
        content-risk signals, the trained link-text ensemble's phishing probability
        and a SAFE / SUSPICIOUS / MALICIOUS verdict.
The decoded link is never opened.

The trained ensemble is loaded from quish_model.joblib (made by train_final.py).
If that file is missing, the demo still works with the rule-based signals only.
"""
import math
import os
import re
import ssl
import urllib.request
from urllib.parse import urlparse

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------- trained link-text ensemble
MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quish_model.joblib")


@st.cache_resource(show_spinner=False)
def load_model():
    """Return the trained ensemble bundle, or None if it is not available."""
    try:
        import joblib
        import quish_model                      # noqa: F401  (needed to unpickle and to predict)
        return joblib.load(MODEL_FILE)
    except Exception:
        return None


def model_probability(link):
    """P(phishing) from the trained ensemble and each member's probability, or (None, {})."""
    bundle = load_model()
    if bundle is None:
        return None, {}
    try:
        import quish_model
        return quish_model.predict(bundle, link)
    except Exception:
        return None, {}


# ------------------------------------------------------------------ decoding
WECHAT = None
if hasattr(cv2, "wechat_qrcode_WeChatQRCode"):
    try:
        WECHAT = cv2.wechat_qrcode_WeChatQRCode()
    except Exception:
        WECHAT = None
try:
    from pyzbar import pyzbar
except Exception:
    pyzbar = None


def order_corners(p):
    p = np.array(p, dtype=np.float32).reshape(4, 2)
    s, d = p.sum(axis=1), np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], dtype=np.float32)


def decode_image(img):
    """Return (text, corners or None, decoder name)."""
    if WECHAT is not None:
        texts, pts = WECHAT.detectAndDecode(img)
        if len(texts) and texts[0]:
            return texts[0], pts[0], "WeChat QR decoder"
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = cv2.QRCodeDetector()
    for s in (1.0, 0.6, 0.4):
        g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else gray
        try:
            text, pts, _ = det.detectAndDecode(g)
        except cv2.error:
            continue
        if text:
            return text, (pts.reshape(-1, 2) / s if pts is not None else None), "OpenCV QRCodeDetector"
    if pyzbar is not None:
        for s in (1.0, 0.6, 0.4):
            g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else gray
            for o in pyzbar.decode(g):
                if o.type == "QRCODE":
                    q = np.array([[pt.x, pt.y] for pt in o.polygon], dtype=np.float32) / s
                    return o.data.decode("utf-8", "ignore"), (q if len(q) == 4 else None), "pyzbar"
    return "", None, ""


# ------------------------------------------------------- grid reconstruction
FINDER = np.array([[1, 1, 1, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0, 1], [1, 0, 1, 1, 1, 0, 1],
                   [1, 0, 1, 1, 1, 0, 1], [1, 0, 1, 1, 1, 0, 1], [1, 0, 0, 0, 0, 0, 1],
                   [1, 1, 1, 1, 1, 1, 1]])


def straighten(img, corners, size=1000):
    src = order_corners(corners)
    dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    warp = cv2.warpPerspective(img, m, (size, size), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    gray = cv2.GaussianBlur(cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return warp, binary


def sample_grid(binary, n):
    size = binary.shape[0]
    step = size / n
    c = ((np.arange(n) + 0.5) * step).astype(int)
    r = max(1, int(step * 0.25))
    g = np.zeros((n, n), dtype=np.uint8)
    for i, y in enumerate(c):
        for j, x in enumerate(c):
            patch = binary[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
            g[i, j] = 1 if patch.mean() < 128 else 0  # 1 = black module
    return g


def finder_score(g):
    n = g.shape[0]
    blocks = (g[:7, :7], g[:7, n - 7:], g[n - 7:, :7])
    return float(np.mean([(b == FINDER).mean() for b in blocks]))


def reconstruct(binary):
    best = None
    for n in range(21, 109, 4):
        g = sample_grid(binary, n)
        s = finder_score(g)
        if best is None or s > best[1]:
            best = (n, s, g)
    n, s, g = best
    return g, n, (n - 17) // 4, s


def grid_image(g, scale=8):
    img = np.where(g == 1, 0, 255).astype(np.uint8)
    img = np.pad(img, 2, constant_values=255)
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def transitions(a):
    return int((np.diff(a, axis=1) != 0).sum() + (np.diff(a, axis=0) != 0).sum())


def grid_features(g):
    n = g.shape[0]
    h = n // 2
    q = [g[:h, :h].mean(), g[:h, h:].mean(), g[h:, :h].mean(), g[h:, h:].mean()]
    a, b = int(n * 0.38), int(n * 0.62)
    centre = g[a:b, a:b]
    mask = np.ones(g.shape, dtype=bool)
    mask[a:b, a:b] = False
    t_c = transitions(centre) / centre.size                      # changes per module, centre
    gh = (np.diff(g, axis=1) != 0) & mask[:, 1:] & mask[:, :-1]
    gv = (np.diff(g, axis=0) != 0) & mask[1:, :] & mask[:-1, :]
    t_o = (gh.sum() + gv.sum()) / mask.sum()                     # changes per module, outside centre
    r = t_c / max(t_o, 1e-9)
    return {
        "Modules per side": n,
        "QR version": (n - 17) // 4,
        "Black-module density": round(float(g.mean()), 3),
        "Quarter densities": ", ".join(f"{x:.2f}" for x in q),
        "Centre density": round(float(centre.mean()), 3),
        "Centre / outer transition ratio": round(float(r), 2),
        "Logo-like centre (ratio < 0.6)": "YES" if r < 0.6 else "no",
    }


def sharpness(img):
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


# ---------------------------------------------------------------- link risk
TRUSTED = {"google.com", "gstatic.com", "youtube.com", "youtu.be", "microsoft.com", "apple.com", "wikipedia.org",
           "github.com", "linkedin.com", "amazon.in", "amazon.com", "paytm.com", "phonepe.com",
           "npci.org.in", "sbi.co.in", "hdfcbank.com", "icicibank.com", "annauniv.edu", "ksriet.edu.in",
           "whatsapp.com", "wa.me", "whatsapp.net", "instagram.com", "facebook.com", "fb.com", "twitter.com",
           "x.com", "telegram.org", "t.me", "zoom.us", "play.google.com", "irctc.co.in", "gov.in", "nic.in",
           "wikimedia.org", "wikimedia.in", "mozilla.org", "stackoverflow.com", "medium.com", "quora.com", "reddit.com", "bbc.com", "thehindu.com", "ndtv.com", "indiatoday.in", "sciencedirect.com", "ieee.org", "springer.com", "arxiv.org", "uidai.gov.in", "flipkart.com", "swiggy.com", "zomato.com", "netflix.com", "spotify.com", "openai.com", "anthropic.com"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly", "rb.gy", "qrto.org",
              "me-qr.com", "qr.io", "shorturl.at", "ow.ly", "tiny.cc"}
BAD_TLDS = {"tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "support", "zip", "work", "country", "icu"}
BRANDS = ["paypal", "google", "amazon", "microsoft", "apple", "paytm", "phonepe", "sbi", "hdfc", "icici",
          "netflix", "facebook", "instagram", "whatsapp", "irctc", "upi"]
WORDS = ["login", "verify", "secure", "account", "update", "bank", "confirm", "password", "wallet", "otp", "kyc"]


def in_domain(host, d):
    return host == d or host.endswith("." + d)


def risk_signals(url):
    u = url if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url) else "http://" + url
    p = urlparse(u)
    host = (p.hostname or "").lower()
    rows = []
    trusted = any(in_domain(host, d) for d in TRUSTED)

    def add(name, weight, hit, detail=""):
        rows.append({"Signal": name, "Weight": weight, "Found": "YES" if hit else "no", "Detail": detail})

    add("Plain HTTP (no encryption)", 2, url.lower().startswith("http://"))
    add("User information before host (@)", 3, "@" in (p.netloc or ""))
    add("Numeric IP address as host", 3, bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host)))
    add("Punycode / look-alike domain", 3, "xn--" in host)
    short = any(in_domain(host, d) for d in SHORTENERS)
    add("Redirect / shortener service", 2, short, "destination hidden" if short else "")
    brand = next((b for b in BRANDS if b in host), None)
    add("Brand name in an unrelated domain", 3, bool(brand) and not trusted, brand or "")
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    add("Scam-prone top-level domain", 2, tld in BAD_TLDS, "." + tld if tld in BAD_TLDS else "")
    add("Many subdomains or hyphens", 1, host.count(".") >= 4 or host.count("-") >= 3)
    word = next((w for w in WORDS if w in url.lower()), None)
    add("Sensitive word in link", 1, bool(word) and not trusted, word or "")
    add("Link longer than 100 characters", 1, len(url) > 100 and not trusted, f"{len(url)} characters" + (" (trusted domain, ignored)" if trusted and len(url) > 100 else ""))
    score = sum(r["Weight"] for r in rows if r["Found"] == "YES")
    return rows, score, host, trusted


def is_web_link(text):
    t = text.strip().lower()
    if re.match(r"^https?://", t):
        return True
    # bare domain such as example.com/path (phones assume https for these)
    return bool(re.match(r"^(www\.)?[a-z0-9-]+(\.[a-z0-9-]+)+(/\S*)?$", t))


def payload_kind(text):
    t = text.strip()
    low = t.lower()
    if re.match(r"^\d@[\w+/=,.-]{20,}", t):
        return "WhatsApp Web login code (not a link)"
    if low.startswith("upi://"):
        return "UPI payment string - check the payee name before paying"
    if low.startswith("wifi:"):
        return "Wi-Fi network details"
    if low.startswith(("tel:", "sms:", "smsto:", "mailto:", "geo:", "begin:vcard")):
        return "Contact / phone / mail data"
    return "Plain text (not a web link)"


def verdict(score, logo, trusted):
    if score >= 3:
        return "MALICIOUS", "#c62828", "High-risk link signals found. Do not open this link."
    if score >= 1:
        return "SUSPICIOUS", "#ef6c00", "Some risk signals found. Verify the source before opening."
    note = " The domain is on the trusted list." if trusted else ""
    if logo:
        note += " The code has a logo in the centre, which is common for genuine brand codes."
    return "SAFE", "#2e7d32", "No risk signals found." + note


def combine(label, colour, reason, prob, score, trusted):
    """Raise the rule-based verdict when the trained ensemble is confident the link is phishing.

    p >= 0.5            -> at least SUSPICIOUS
    p >= 0.9 and rules  -> MALICIOUS (at least one rule signal must agree)
    Trusted domains are never raised by the model. The model never lowers a verdict.
    These two cut-offs are demo settings (they were not tuned on a test set).
    """
    if prob is None or trusted:
        return label, colour, reason
    if prob >= 0.9 and score >= 1 and label != "MALICIOUS":
        return "MALICIOUS", "#c62828", "The trained model and the rule signals both flag this link. Do not open it."
    if prob >= 0.5 and label == "SAFE":
        return ("SUSPICIOUS", "#ef6c00",
                "No rule signals, but the trained model rates the link text as likely phishing. Verify the source.")
    return label, colour, reason


# ---------------------------------------------------------------------- UI
st.set_page_config(page_title="Quishing Detection Demo", layout="wide")
st.markdown("<h2 style='margin-bottom:0'>Robust Quishing Detection from Photographed QR Codes</h2>"
            "<div style='color:#666'>K S R Institute for Engineering and Technology - Department of IT - Project Phase I demo</div>",
            unsafe_allow_html=True)
st.divider()

with st.sidebar:
    st.header("Input")
    src = st.radio("Photo source", ["Upload a photo", "Browser camera", "Phone IP camera"])
    img = None
    if src == "Upload a photo":
        f = st.file_uploader("QR code photo", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if f:
            img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    elif src == "Browser camera":
        f = st.camera_input("Take a photo of the QR code")
        if f:
            img = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    else:
        base = st.text_input("IP camera address", "https://192.168.1.4:8080")
        if st.button("Capture frame"):
            try:
                # a phone's own https address has a self-signed certificate, so skip verification for this local camera only
                ctx = ssl._create_unverified_context() if base.lower().startswith("https") else None
                data = urllib.request.urlopen(base.rstrip("/") + "/shot.jpg", timeout=6, context=ctx).read()
                st.session_state["ipframe"] = data
            except Exception as e:
                st.error(f"Could not reach the camera: {e}")
        if "ipframe" in st.session_state:
            img = cv2.imdecode(np.frombuffer(st.session_state["ipframe"], np.uint8), cv2.IMREAD_COLOR)
    st.caption("Decoder: " + ("WeChat + OpenCV + pyzbar" if WECHAT is not None else
                              "OpenCV + pyzbar (install opencv-contrib-python for hard codes)"))

if img is None:
    st.info("Choose a photo source on the left. The decoded link is never opened.")
    st.stop()

text, corners, decoder = decode_image(img)
if not text:
    st.error("No readable QR code found. Move closer so the code fills about half the frame, focus, and avoid screen glare.")
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Input photo", use_container_width=True)
    st.stop()

warp, binary = straighten(img, corners) if corners is not None else (None, None)
web = is_web_link(text)
grid = None
if binary is not None:
    grid, n, ver, fscore = reconstruct(binary)
feats = grid_features(grid) if grid is not None else {}
logo = feats.get("Logo-like centre (ratio < 0.6)") == "YES"
if web:
    rows, score, host, trusted = risk_signals(text)
    label, colour, reason = verdict(score, logo, trusted)
    prob, members = model_probability(text)
    label, colour, reason = combine(label, colour, reason, prob, score, trusted)
else:
    prob, members = None, {}
    rows, score, host, trusted = [], 0, "", False
    label, colour = "NOT A WEB LINK", "#546e7a"
    reason = payload_kind(text) + ". No link analysis applies."

st.markdown(
    f"<div style='background:{colour};color:white;padding:18px 24px;border-radius:10px'>"
    f"<div style='font-size:34px;font-weight:700'>{label}</div>"
    f"<div style='font-size:16px'>{reason}</div>"
    + (f"<div style='font-size:14px;margin-top:6px'>Content-risk score: <b>{score}</b> "
       f"(0 = low, 1-2 = medium, 3 or more = high)</div>" if web else "") + "</div>", unsafe_allow_html=True)
if web:
    if prob is not None:
        st.markdown(f"**Trained ensemble (link text): {prob:.0%} probability of phishing**")
        st.progress(min(max(prob, 0.0), 1.0))
        st.caption("Stacked ensemble of XGBoost, LightGBM, character n-gram LR and character n-gram SVM "
                   "(10-fold cross-validated accuracy 89.04% on 192,320 URLs). Members: " +
                   ", ".join(f"{k} {v:.0%}" for k, v in members.items()))
    else:
        st.caption("Trained ensemble not loaded (quish_model.joblib or quish_model.py missing): rule signals only.")
st.write("")
st.markdown(f"**Decoded link** ({decoder}): `{text}`")
st.caption("The link was not opened. Verdicts are advice only.")

st.subheader("Pipeline")
c1, c2, c3 = st.columns(3)
vis = img.copy()
if corners is not None:
    cv2.polylines(vis, [np.array(corners, dtype=np.int32).reshape(-1, 2)], True, (0, 200, 0), max(2, img.shape[1] // 300))
c1.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption="1. Photograph with detected code", use_container_width=True)
if warp is not None:
    c2.image(cv2.cvtColor(warp, cv2.COLOR_BGR2RGB), caption="2. Perspective-corrected code", use_container_width=True)
    c3.image(grid_image(grid), caption=f"3. Rebuilt module grid ({n} x {n}, version {ver}, finder match {fscore:.0%})",
             use_container_width=True)
else:
    c2.warning("Corner points were not available, so the grid could not be rebuilt.")

left, right = st.columns(2)
with left:
    st.subheader("Structural and image-quality features")
    if feats:
        feats = dict(feats)
        feats["Sharpness (Laplacian variance)"] = round(sharpness(img), 1)
        st.table(pd.DataFrame({"Feature": list(feats.keys()), "Value": [str(v) for v in feats.values()]}))
with right:
    st.subheader("Link analysis (content-risk signals)")
    if rows:
        st.table(pd.DataFrame(rows))
    else:
        st.info("The code does not contain a web link, so the link signals were skipped.")
    st.caption(f"Host: {host or '-'}   |   Link length: {len(text)} characters")