"""Capture or scan an image for QR codes without opening decoded links."""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np


SHORTENERS = {
    "bit.ly", "t.co", "tinyurl.com", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "cutt.ly", "rebrand.ly", "rb.gy",
    "qrto.org", "qr.io", "qrco.de", "me-qr.com", "scan.page", "tiny.cc", "shorturl.at",
}
RISK_WORDS = re.compile(r"(?:login|signin|verify|account|password|wallet|payment|claim|urgent|secure)", re.I)
KNOWN_SCHEMES = {"upi", "tel", "mailto", "sms", "smsto", "wifi", "geo", "intent", "mecard", "bitcoin"}

TRUSTED = {
    "google.com", "youtube.com", "microsoft.com", "office.com", "live.com",
    "apple.com", "amazon.in", "amazon.com", "github.com", "wikipedia.org",
    "whatsapp.com", "instagram.com", "facebook.com", "linkedin.com", "zoom.us",
    "phonepe.com", "paytm.com", "npci.org.in", "gov.in",
}
USER_CONTENT_HOSTS = {"docs.google.com", "forms.google.com", "drive.google.com", "sites.google.com", "forms.gle"}
BRANDS = ["google", "paypal", "phonepe", "paytm", "gpay", "sbi", "hdfc", "icici",
          "amazon", "microsoft", "apple", "facebook", "instagram", "whatsapp", "npci"]
BAD_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "link", "zip", "icu", "cfd", "support", "work"}


def is_trusted(host: str) -> bool:
    """True only if the host IS a trusted domain or a subdomain of one."""
    return any(host == d or host.endswith("." + d) for d in TRUSTED)


def capture_from_camera(output_dir: Path, camera_index: int, url: str | None = None) -> Path:
    """Show the camera feed; press S to save a frame or Q/Esc to cancel."""
    source = url if url else camera_index
    camera = cv2.VideoCapture(source)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera source: {source}")
    print("Camera ready. Click the video window, then press S to capture, or Q/Esc to quit.")
    captured = None
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Could not read a frame from the camera.")
            cv2.imshow("QR scanner - S capture / Q quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                output_dir.mkdir(parents=True, exist_ok=True)
                captured = output_dir / f"capture_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                if not cv2.imwrite(str(captured), frame):
                    raise RuntimeError("Could not save the camera image.")
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    if captured is None:
        raise RuntimeError("Capture cancelled.")
    return captured


def assess_content(payload: str) -> tuple[str, list[str]]:
    """Score URL risk offline. A low score is NOT proof of safety."""
    value = payload.strip()

    # Non-web schemes such as upi:, tel:, mailto:, WIFI:
    match = re.match(r"([a-zA-Z][a-zA-Z0-9+.\-]*):", value)
    if match:
        name = match.group(1).lower()
        has_slashes = value[match.end():].startswith("//")
        if name in KNOWN_SCHEMES or (has_slashes and name not in {"http", "https"}):
            if name == "upi":
                return "REVIEW", ["This QR starts a UPI payment; verify the payee name, UPI ID and amount before approving."]
            return "REVIEW", [f"This QR triggers a {name.upper()} action; verify it before acting."]

    parsed = urlsplit(value if "://" in value else "//" + value)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or "." not in host:
        return "REVIEW", ["Decoded content is not a standard web URL; inspect it manually."]

    score = 0
    reasons: list[str] = []
    notes: list[str] = []
    trusted = is_trusted(host)

    if not scheme:
        notes.append("Bare domain with no https:// (normal; phones assume HTTPS).")
    if scheme == "http":
        score += 2
        reasons.append("Uses plain HTTP (not encrypted).")
    if parsed.username is not None or parsed.password is not None:
        score += 3
        reasons.append("Has user-info before the host, a common deception pattern.")
    if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host):
        score += 3
        reasons.append("Uses a numeric IP address instead of a domain name.")
    if host.startswith("xn--") or ".xn--" in host:
        score += 3
        reasons.append("Punycode domain; check for lookalike characters.")
    if any(host == d or host.endswith("." + d) for d in SHORTENERS):
        score += 2
        reasons.append("Redirect/shortener link: the real destination is hidden and can be changed later.")
    if not trusted:
        brand_hit = next((b for b in BRANDS if b in host), None)
        if brand_hit:
            score += 3
            reasons.append(f"Domain contains '{brand_hit}' but is not the real {brand_hit} domain (possible lookalike).")
        if host.rsplit(".", 1)[-1] in BAD_TLDS:
            score += 2
            reasons.append("Domain ends in a TLD often abused for scams.")
        if host.count(".") >= 4:
            score += 1
            reasons.append("Many subdomains, which can hide the real site.")
        if host.count("-") >= 3:
            score += 1
            reasons.append("Domain has many hyphens.")
        if RISK_WORDS.search(host):
            score += 1
            reasons.append("Domain contains a sensitive-action word (login, verify, secure...).")
        if RISK_WORDS.search(parsed.path + "?" + parsed.query):
            score += 1
            reasons.append("Path or query contains a sensitive-action word.")
        if len(value) > 100:
            score += 1
            reasons.append("URL is unusually long.")

    if trusted and score == 0:
        if host in USER_CONTENT_HOSTS:
            notes.append("Known domain, but anyone can create documents or forms here; check who owns this one before entering data.")
        verdict = f"LOW RISK - known domain ({host})"
    elif score == 0:
        verdict = "LOW RISK - no warning signs (NOT VERIFIED SAFE)"
        notes.append("Unknown domain; reputation was not checked.")
    elif score <= 2:
        verdict = f"MEDIUM RISK (score {score})"
    else:
        verdict = f"HIGH RISK (score {score})"
    return verdict, reasons + notes


def _try_decode(image: np.ndarray) -> list[tuple[np.ndarray, str]]:
    """One decoding attempt on a single image: OpenCV first, then pyzbar."""
    detector = cv2.QRCodeDetector()
    found: list[tuple[np.ndarray, str]] = []
    try:
        ok, decoded, points, _ = detector.detectAndDecodeMulti(image)
    except cv2.error:
        ok, decoded, points = False, (), None
    if ok and points is not None:
        for text, corners in zip(decoded, points):
            corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)
            side = max(
                int(np.linalg.norm(corners[0] - corners[1])),
                int(np.linalg.norm(corners[1] - corners[2])),
                int(np.linalg.norm(corners[2] - corners[3])),
                int(np.linalg.norm(corners[3] - corners[0])),
            )
            if side < 1:
                continue
            target = np.array([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], dtype=np.float32)
            transform = cv2.getPerspectiveTransform(corners, target)
            crop = cv2.warpPerspective(image, transform, (side, side))
            found.append((crop, text or ""))

    # pyzbar can decode some codes missed by OpenCV.
    try:
        from pyzbar.pyzbar import decode

        for item in decode(image):
            rect = item.rect
            x0, y0 = max(0, rect.left), max(0, rect.top)
            x1 = min(image.shape[1], rect.left + rect.width)
            y1 = min(image.shape[0], rect.top + rect.height)
            if x1 <= x0 or y1 <= y0:
                continue
            text = item.data.decode("utf-8", errors="replace")
            if not any(existing_text == text for _, existing_text in found):
                found.append((image[y0:y1, x0:x1].copy(), text))
    except (ImportError, OSError):
        pass
    return found


def find_qrs(image: np.ndarray) -> list[tuple[np.ndarray, str]]:
    """Try the original image, then contrast-boosted, upscaled and thresholded versions."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    boosted = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    up = cv2.resize(boosted, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, otsu = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    variants = [
        image,
        cv2.cvtColor(boosted, cv2.COLOR_GRAY2BGR),
        cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
        cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR),
        cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
    ]
    for variant in variants:
        found = _try_decode(variant)
        if found:
            return found
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture or scan QR codes and score URL risk offline.")
    parser.add_argument("image", nargs="?", help="Image file to scan (PNG/JPG).")
    parser.add_argument("--camera", action="store_true", help="Capture a frame from the PC camera.")
    parser.add_argument("--camera-index", type=int, default=0, help="Camera number (default: 0).")
    parser.add_argument("--url", help="Phone IP webcam stream, e.g. http://192.168.1.7:8080/video")
    parser.add_argument("--output", type=Path, default=Path("scans"), help="Folder for captured image and QR crops (default: scans).")
    args = parser.parse_args()

    use_camera = args.camera or bool(args.url)
    if use_camera == bool(args.image):
        parser.error("Provide an image path, or use --camera / --url (choose exactly one).")
    try:
        image_path = capture_from_camera(args.output, args.camera_index, args.url) if use_camera else Path(args.image)
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")
        codes = find_qrs(image)
        if not codes:
            print(f"No QR code detected in {image_path}.")
            print("Open that saved image: if the QR is small, blurry or glary there, retake it closer, in focus, without glare.")
            return 1
        args.output.mkdir(parents=True, exist_ok=True)
        print(f"Found {len(codes)} QR code(s) in {image_path}.")
        for index, (crop, payload) in enumerate(codes, start=1):
            crop_path = args.output / f"qr_{index}.png"
            cv2.imwrite(str(crop_path), crop)
            print(f"\nQR {index}: cropped image saved to {crop_path}")
            if not payload:
                print("Could not decode this QR. A sticker, blur, glare, or damage may be covering it.")
                continue
            print(f"Decoded content: {payload}")
            verdict, reasons = assess_content(payload)
            print(f"Assessment: {verdict}")
            for reason in reasons:
                print(f"  - {reason}")
        print("\nNo links were opened. A low score does not prove a QR destination is safe.")
        return 0
    except (RuntimeError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())