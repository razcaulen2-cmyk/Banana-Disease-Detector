import os
import sys
import base64
import cv2
import numpy as np
import joblib
from skimage.feature import graycomatrix, graycoprops
from scipy.fftpack import fft2

# ===================================
# PROJECT SETUP & GLOBAL CACHING
# ===================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

_MODEL_CACHE = None
_SCALER_CACHE = None

# Database Config
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "R@zcaulen123",
    "database": "SE2_dashboard",
    "connection_timeout": 5,
    "autocommit": True
}


# ===================================
# CACHING & UTILITY FUNCTIONS
# ===================================

def get_cached_model():
    """Load and cache the SVM model."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        try:
            model_path = os.path.join(PROJECT_ROOT, "model", "svm_banana_model.pkl")
            if os.path.exists(model_path):
                print(f"[PERF] Loading model from {model_path}...")
                _MODEL_CACHE = joblib.load(model_path)
                print("[PERF] Model cached in memory.")
        except Exception as e:
            print(f"[PERF] Failed to cache model: {e}")
    return _MODEL_CACHE


def get_cached_scaler():
    """Load and cache the feature scaler."""
    global _SCALER_CACHE
    if _SCALER_CACHE is None:
        try:
            scaler_path = os.path.join(PROJECT_ROOT, "model", "scaler.pkl")
            if os.path.exists(scaler_path):
                print(f"[PERF] Loading scaler from {scaler_path}...")
                _SCALER_CACHE = joblib.load(scaler_path)
                print("[PERF] Scaler cached in memory.")
        except Exception as e:
            print(f"[PERF] Failed to cache scaler: {e}")
    return _SCALER_CACHE


def image_to_base64(img):
    """Convert image to base64 data URI for HTML embedding."""
    _, buffer = cv2.imencode('.png', img)
    image_base64 = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/png;base64,{image_base64}"


def leaf_quality_gate(img):
    """
    Softer gate:
    accepts more real-world leaves
    rejects only extremely bad images
    """

    if img is None:
        return False, "Image missing"

    h, w = img.shape[:2]

    if h < 120 or w < 120:
        return False, "Image too small"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    if blur_score < 18:
        return False, "Too blurry"

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(
        hsv,
        np.array([20, 20, 20]),
        np.array([100, 255, 255])
    )

    green_ratio = np.sum(green_mask > 0) / (h * w)

    if green_ratio < 0.05:
        return False, "Too little leaf area"

    return True, "Accepted"


def extract_glcm_features(gray):
    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]

    return np.array([
        contrast,
        homogeneity,
        energy,
        correlation
    ])


def extract_fft_features(gray):
    fft = fft2(gray)
    magnitude = np.abs(fft)

    return np.array([
        np.mean(magnitude),
        np.std(magnitude),
        np.max(magnitude)
    ])


def extract_hsv_features(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    h_mean = np.mean(hsv[:, :, 0])
    s_mean = np.mean(hsv[:, :, 1])
    v_mean = np.mean(hsv[:, :, 2])

    return np.array([
        h_mean,
        s_mean,
        v_mean
    ])


def extract_shape_features(mask):
    area = np.sum(mask > 0)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    perimeter = 0

    if contours:
        perimeter = cv2.arcLength(contours[0], True)

    return np.array([
        area,
        perimeter
    ])


def extract_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        np.array([20, 20, 20]),
        np.array([100, 255, 255])
    )

    glcm = extract_glcm_features(gray)
    fft = extract_fft_features(gray)
    hsv_features = extract_hsv_features(img)
    shape = extract_shape_features(mask)

    grouped = {
        "glcm": glcm,
        "fft": fft,
        "hsv": hsv_features,
        "shape": shape
    }

    full_vector = np.concatenate([
        glcm,
        fft,
        hsv_features,
        shape
    ])

    return full_vector, grouped, mask