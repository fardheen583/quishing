"""Live camera / IP-camera capture for the quishing project (robust version).

Run inside the activated venv, in D:\\quishing-project:
    python scan_camera.py --url http://10.74.189.112:8080/video     # phone IP camera
    python scan_camera.py --url http://192.168.1.4:8080/video --once   # scan ONE code, then exit
    python scan_camera.py --cam 1                                   # USB camera number 1
    python scan_camera.py --list                                    # list USB cameras

Keys:  SPACE = analyse the current frame     Q = quit

For hard codes (small dots, logos, screens) this needs the WeChat QR decoder:
    pip uninstall -y opencv-python
    pip install opencv-contrib-python
"""
import argparse
import subprocess
import sys

import cv2
import numpy as np

try:
    from pyzbar import pyzbar
except Exception:
    pyzbar = None

WECHAT = None
if hasattr(cv2, "wechat_qrcode_WeChatQRCode"):
    try:
        WECHAT = cv2.wechat_qrcode_WeChatQRCode()
    except Exception:
        WECHAT = None


def order_corners(p):
    """Return the 4 corners as top-left, top-right, bottom-right, bottom-left."""
    p = np.array(p, dtype=np.float32).reshape(4, 2)
    s = p.sum(axis=1)
    d = np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], dtype=np.float32)


def decode_frame(frame):
    """Try several decoders. Returns (text, corners or None)."""
    if WECHAT is not None:
        texts, pts = WECHAT.detectAndDecode(frame)
        if len(texts) and texts[0]:
            return texts[0], pts[0]
    det = cv2.QRCodeDetector()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for s in (1.0, 0.6, 0.4):
        g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else gray
        try:
            text, pts, _ = det.detectAndDecode(g)
        except cv2.error:
            continue
        if text:
            return text, (pts.reshape(-1, 2) / s if pts is not None else None)
    if pyzbar is not None:
        for s in (1.0, 0.6, 0.4):
            g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s != 1.0 else gray
            for o in pyzbar.decode(g):
                if o.type == "QRCODE":
                    q = np.array([[pt.x, pt.y] for pt in o.polygon], dtype=np.float32) / s
                    return o.data.decode("utf-8", "ignore"), (q if len(q) == 4 else None)
    return "", None


def find_box(frame):
    """Locate a QR code even when it cannot be decoded (for the green box)."""
    if WECHAT is not None:
        _, pts = WECHAT.detectAndDecode(frame)
        if len(pts):
            return pts[0]
    ok, pts = cv2.QRCodeDetector().detect(frame)
    return pts.reshape(-1, 2) if ok and pts is not None else None


def rectify(frame, corners, size=900, margin=100):
    """Straighten the code, add a white border and make it black and white."""
    src = order_corners(corners)
    dst = np.array([[margin, margin], [size + margin, margin],
                    [size + margin, size + margin], [margin, size + margin]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(frame, m, (size + 2 * margin, size + 2 * margin),
                              flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    g = cv2.GaussianBlur(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return b


def open_cam(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    return cap


def list_cameras(max_index=6):
    print("Looking for cameras...")
    for i in range(max_index):
        cap = open_cam(i)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if ok:
            print(f"  camera {i}: works, {frame.shape[1]}x{frame.shape[0]}")


def analyse(frame):
    cv2.imwrite("capture.jpg", frame)
    text, corners = decode_frame(frame)
    if not text:
        print("\nCould not read the code. Move the phone back so the code fills about half the frame,")
        print("tap the screen to focus, and avoid photographing a monitor (moire). Saved capture.jpg.")
        return
    print("\nDecoded link:", text)
    target = "capture.jpg"
    if corners is not None:
        cv2.imwrite("capture_fixed.png", rectify(frame, corners))
        target = "capture_fixed.png"
    print(f"Running scan_qr.py on {target} ...\n")
    subprocess.run([sys.executable, "scan_qr.py", target])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--cam", type=int, default=1)
    ap.add_argument("--url")
    ap.add_argument("--once", action="store_true", help="analyse one code, then quit")
    a = ap.parse_args()
    if a.list:
        list_cameras()
        return
    if WECHAT is None:
        print("Note: WeChat decoder not installed - hard codes may not read.")
        print("      pip uninstall -y opencv-python  then  pip install opencv-contrib-python\n")

    cap = cv2.VideoCapture(a.url) if a.url else open_cam(a.cam)
    if not cap.isOpened():
        print("Could not open the camera / stream.")
        return
    print("Hold the code steady. SPACE = analyse" + (" (once, then the program exits)" if a.once else "") + ", Q = quit.")
    n = 0
    text, box = "", None
    while True:
        ok, frame = cap.read()
        if not ok:
            print("No frame received.")
            break
        n += 1
        if n % 3 == 0:  # decode every 3rd frame to keep the video smooth
            text, corners = decode_frame(frame)
            box = corners if corners is not None else find_box(frame)
        view = frame.copy()
        if box is not None:
            q = np.array(box, dtype=np.int32).reshape(-1, 2)
            cv2.polylines(view, [q], True, (0, 255, 0), 2)
        msg = "READABLE - press SPACE" if text else ("QR found, not readable yet" if box is not None else "No QR in view")
        cv2.putText(view, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if text:
            cv2.putText(view, text[:70], (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.imshow("Camera - SPACE analyse, Q quit", view)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == 32:
            analyse(frame)
            if a.once:
                break
            print("\nReady for the next code (SPACE) or Q to quit.")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()