import threading

import cv2
import numpy as np


_KMEANS_LOCK = threading.Lock()


def segment_kmeans(img, k=4):
    if img is None or img.size == 0:
        return img
    if k < 1:
        raise ValueError("k must be at least 1")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    foreground_mask = gray > 8
    if np.count_nonzero(foreground_mask) < 100:
        foreground_mask = np.ones(gray.shape, dtype=bool)

    pixels = np.ascontiguousarray(lab[foreground_mask].astype(np.float32))
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        1.0,
    )
    with _KMEANS_LOCK:
        cv2.setRNGSeed(42)
        _, labels, centers = cv2.kmeans(
            pixels,
            k,
            None,
            criteria,
            5,
            cv2.KMEANS_PP_CENTERS,
        )

    segmented_lab = np.zeros_like(lab)
    segmented_lab[foreground_mask] = np.clip(
        centers[labels.ravel()],
        0,
        255,
    ).astype(np.uint8)
    return cv2.cvtColor(segmented_lab, cv2.COLOR_LAB2BGR)
