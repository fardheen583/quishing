import cv2, numpy, pandas, sklearn, xgboost, lightgbm, qrcode
from pyzbar import pyzbar
import tensorflow as tf

print("OpenCV:", cv2.__version__)
print("NumPy:", numpy.__version__)
print("scikit-learn:", sklearn.__version__)
print("XGBoost:", xgboost.__version__)
print("TensorFlow:", tf.__version__)

# End-to-end test: make a QR, decode it
import numpy as np
img = qrcode.make("upi://pay?pa=test@bank&pn=Test").convert("RGB")
decoded = pyzbar.decode(np.array(img))
print("QR decode test:", decoded[0].data.decode() if decoded else "FAILED")