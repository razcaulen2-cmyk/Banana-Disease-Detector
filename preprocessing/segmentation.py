import numpy as np
from sklearn.cluster import KMeans


def segment_kmeans(img, k=3):
    """
    K-Means segmentation that avoids clustering the black background.

    This works better after leaf isolation because only the visible leaf
    pixels are clustered, while masked background remains black.
    """
    if img is None or img.size == 0:
        return img

    # Foreground mask: ignore near-black background pixels
    gray = np.mean(img, axis=2).astype(np.uint8)
    fg_mask = gray > 8

    # Fallback: if too little foreground, segment the full image
    if np.count_nonzero(fg_mask) < 100:
        pixel_vals = img.reshape((-1, 3)).astype(np.float32)

        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixel_vals)

        centers = np.uint8(kmeans.cluster_centers_)
        segmented = centers[labels.flatten()]
        return segmented.reshape(img.shape)

    fg_pixels = img[fg_mask].reshape((-1, 3)).astype(np.float32)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(fg_pixels)

    centers = np.uint8(kmeans.cluster_centers_)
    segmented_fg = centers[labels]

    segmented = np.zeros_like(img)
    segmented[fg_mask] = segmented_fg

    return segmented