import cv2
import numpy as np


ALL_FEATURE_GROUPS = [
    "hsv_stats",
    "hsv_hist",
    "lab_stats",
    "lesion_features",
    "lesion_features_raw",
    "lesion_geometry",
    "glcm",
    "color_moments",
    "shape",
    "vegetation_indices",
    "enhanced_glcm",
    "lesion_morphology",
    "color_ratios",
]
PRODUCTION_GROUPS = [group for group in ALL_FEATURE_GROUPS if group != "shape"]
RAW_PRODUCTION_GROUPS = [
    group for group in PRODUCTION_GROUPS if group != "color_ratios"
]
KMEANS_PRODUCTION_GROUPS = [
    group for group in PRODUCTION_GROUPS if group != "lesion_morphology"
]
SVM_PRODUCTION_GROUPS = (
    [f"raw__{group}" for group in RAW_PRODUCTION_GROUPS]
    + [f"kmeans__{group}" for group in KMEANS_PRODUCTION_GROUPS]
)
BASELINE_GROUPS = list(PRODUCTION_GROUPS)
ALL_GROUPS = list(PRODUCTION_GROUPS)

GROUP_WEIGHTS = {
    "hsv_stats": 1.0,
    "hsv_hist": 1.3,           # BOOST: Best single predictor
    "lab_stats": 1.2,          # BOOST: Disease color info
    "lesion_features": 1.5,    # BOOST: Disease detection
    "lesion_features_raw": 1.5,# BOOST: Raw lesion visibility
    "glcm": 1.0,
    "color_moments": 1.2,      # BOOST: Higher-order color stats
    "shape": 1.0,
    "vegetation_indices": 1.8, # BOOST: Health indicator
    "enhanced_glcm": 0.8,      # REDUCE: Low discriminative
    "lesion_morphology": 1.4,  # NEW: Shape-based disease ID
    "color_ratios": 1.6        # BOOST: Disease-specific ratios
}


def _safe_bgr(img):
    if img is None or img.size == 0:
        return np.zeros((224, 224, 3), dtype=np.uint8)
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def _leaf_binary_mask(img):
    img = _safe_bgr(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 8, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def _leaf_interior_mask(img, erosion_size=15):
    mask = _leaf_binary_mask(img)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion_size, erosion_size))
    interior = cv2.erode(mask, kernel, iterations=1)

    if np.sum(interior > 0) < 500:
        interior = mask
    return interior


def _masked_gray_blur(img, use_interior=True):
    img = _safe_bgr(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    mask = _leaf_interior_mask(img) if use_interior else _leaf_binary_mask(img)
    masked = cv2.bitwise_and(gray, gray, mask=mask)
    blurred = cv2.GaussianBlur(masked, (5, 5), 0)
    return blurred, mask


def extract_hsv_features(img):
    img = _safe_bgr(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    return [
        float(np.mean(h)), float(np.std(h)),
        float(np.mean(s)), float(np.std(s)),
        float(np.mean(v)), float(np.std(v))
    ]


def extract_hsv_histogram_features(img, bins=16):
    img = _safe_bgr(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    h_hist = cv2.calcHist([h], [0], None, [bins], [0, 180]).flatten()
    s_hist = cv2.calcHist([s], [0], None, [bins], [0, 256]).flatten()
    v_hist = cv2.calcHist([v], [0], None, [bins], [0, 256]).flatten()

    h_hist = h_hist / (np.sum(h_hist) + 1e-8)
    s_hist = s_hist / (np.sum(s_hist) + 1e-8)
    v_hist = v_hist / (np.sum(v_hist) + 1e-8)

    return np.concatenate([h_hist, s_hist, v_hist]).tolist()


def extract_lab_features(img):
    img = _safe_bgr(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    mask = _leaf_interior_mask(img) > 0
    if not np.any(mask):
        return [0.0] * 12

    values = lab[mask].astype(np.float32)
    features = []
    for channel in range(3):
        channel_values = values[:, channel]
        features.extend([
            float(np.mean(channel_values)),
            float(np.std(channel_values)),
            float(np.percentile(channel_values, 10)),
            float(np.percentile(channel_values, 90)),
        ])
    return features


def extract_lesion_features(img):
    img = _safe_bgr(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    leaf_pixels = _leaf_interior_mask(img) > 0
    if not np.any(leaf_pixels):
        return [0.0] * 10

    hue, saturation, value = cv2.split(hsv)
    # REFINED: Disease-specific lesion detection
    # Sigatoka: Brown lesions (hue 10-30, moderate saturation)
    sigatoka_lesion = (leaf_pixels & 
        ((hue >= 10) & (hue <= 30)) &      # Brown hue range
        ((saturation >= 50) & (saturation <= 180)) &  # Moderate saturation
        ((value >= 80) & (value <= 200))   # Mid-range brightness
    )
    # Pestalotiopsis: Dark necrotic patches
    pestalotiopsis_lesion = (leaf_pixels & 
        (value < 50) &                     # Very dark
        (saturation >= 20)                 # Has color info
    )
    # Use Sigatoka detection primarily
    lesion_mask = (sigatoka_lesion | pestalotiopsis_lesion).astype(np.uint8) * 255
    lesion_mask = cv2.morphologyEx(
        lesion_mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    lesion_pixels = lesion_mask > 0
    leaf_count = max(int(np.count_nonzero(leaf_pixels)), 1)
    lesion_count = int(np.count_nonzero(lesion_pixels))
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(lesion_mask)
    areas = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else np.array([])
    area_ratios = areas / leaf_count if areas.size else np.array([0.0])
    lesion_hue = hue[lesion_pixels].astype(np.float32) if lesion_count else np.array([0.0])
    lesion_sat = saturation[lesion_pixels].astype(np.float32) if lesion_count else np.array([0.0])
    lesion_value = value[lesion_pixels].astype(np.float32) if lesion_count else np.array([0.0])
    return [
        float(lesion_count / leaf_count), float(len(areas)),
        float(np.mean(area_ratios)), float(np.max(area_ratios)),
        float(np.mean(lesion_hue)), float(np.std(lesion_hue)),
        float(np.mean(lesion_sat)), float(np.mean(lesion_value)),
        float(np.std(lesion_value)),
        float(lesion_count / max(img.shape[0] * img.shape[1], 1)),
    ]


def extract_lesion_geometry(img):
    img = _safe_bgr(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    leaf_mask = _leaf_interior_mask(img) > 0
    hue, saturation, value = cv2.split(hsv)
    # REFINED: Disease-specific lesion detection (consistent with extract_lesion_features)
    sigatoka_lesion = (leaf_mask & 
        ((hue >= 10) & (hue <= 30)) &      # Brown hue range
        ((saturation >= 50) & (saturation <= 180)) &  # Moderate saturation
        ((value >= 80) & (value <= 200))   # Mid-range brightness
    )
    pestalotiopsis_lesion = (leaf_mask & 
        (value < 50) &                     # Very dark
        (saturation >= 20)                 # Has color info
    )
    lesion_mask = (sigatoka_lesion | pestalotiopsis_lesion).astype(np.uint8) * 255
    lesion_mask = cv2.morphologyEx(
        lesion_mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    contours, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    measurements = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 4:
            continue
        _, _, width, height = cv2.boundingRect(contour)
        long_side = max(width, height)
        short_side = max(min(width, height), 1)
        angle = cv2.minAreaRect(contour)[-1]
        measurements.append((area, long_side / short_side, angle))

    if not measurements:
        return [0.0] * 8
    values = np.array(measurements, dtype=np.float32)
    return [
        float(len(measurements)), float(np.mean(values[:, 0])),
        float(np.max(values[:, 0])), float(np.mean(values[:, 1])),
        float(np.max(values[:, 1])), float(np.mean(values[:, 2])),
        float(np.std(values[:, 2])),
        float(np.sum(values[:, 0]) / max(np.count_nonzero(leaf_mask), 1)),
    ]


def extract_lesion_morphology(img):
    """
    Extract lesion shape characteristics to distinguish disease types.
    
    Healthy: No lesions (returns zeros)
    Sigatoka: Circular/oval spots (high circularity)
    Pestalotiopsis: Large irregular patches (low circularity)
    Moko: Linear stripes (low aspect ratio)
    """
    img = _safe_bgr(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    leaf_mask = _leaf_interior_mask(img) > 0
    hue, saturation, value = cv2.split(hsv)
    
    # Detect lesions using refined criteria (consistent with extract_lesion_features)
    sigatoka_lesion = (leaf_mask & 
        ((hue >= 10) & (hue <= 30)) &      # Sigatoka brown
        ((saturation >= 50) & (saturation <= 180)) &
        ((value >= 80) & (value <= 200))
    )
    pestalotiopsis_lesion = (leaf_mask & 
        (value < 50) &                     # Dark patches
        (saturation >= 20)
    )
    
    lesion_mask = (sigatoka_lesion | pestalotiopsis_lesion).astype(np.uint8) * 255
    
    lesion_mask = cv2.morphologyEx(
        lesion_mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    
    contours, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return [0.0] * 8  # No lesions
    
    circularity_scores = []
    aspect_ratios = []
    areas = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 4:
            continue
        
        areas.append(area)
        
        # Circularity = 4π×Area / Perimeter²
        # Circle = 1.0, irregular shapes < 1.0
        perimeter = cv2.arcLength(contour, True)
        if perimeter > 0:
            circularity = (4 * np.pi * area) / (perimeter ** 2)
            circularity_scores.append(circularity)
        
        # Aspect ratio
        _, _, width, height = cv2.boundingRect(contour)
        if min(width, height) > 0:
            aspect_ratio = max(width, height) / min(width, height)
            aspect_ratios.append(aspect_ratio)
    
    if len(areas) == 0:
        return [0.0] * 8
    
    features = [
        float(len(areas)),                              # Lesion count
        float(np.mean(areas)),                          # Avg area
        float(np.std(areas) if len(areas) > 1 else 0), # Area variance
        float(np.mean(circularity_scores) if circularity_scores else 0),  # Avg circularity
        float(np.max(circularity_scores) if circularity_scores else 0),   # Max circularity
        float(np.mean(aspect_ratios) if aspect_ratios else 0),            # Avg elongation
        float(np.std(aspect_ratios) if len(aspect_ratios) > 1 else 0),    # Elongation std
        float(np.sum(areas) / np.count_nonzero(leaf_mask)) if np.count_nonzero(leaf_mask) > 0 else 0
    ]
    
    return features


def extract_texture_features(img):
    """Extract basic texture features using OpenCV operations."""
    img = _safe_bgr(img)
    gray, mask = _masked_gray_blur(img, use_interior=True)

    # Apply mask
    gray_masked = gray.copy()
    gray_masked[mask == 0] = 0

    if np.sum(mask > 0) < 100:
        return [0.0] * 6

    # Calculate gradients
    sobelx = cv2.Sobel(gray_masked, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray_masked, cv2.CV_64F, 0, 1, ksize=3)

    # Basic texture measures
    magnitude = np.sqrt(sobelx**2 + sobely**2)
    laplacian = cv2.Laplacian(gray_masked, cv2.CV_64F)

    # Apply mask to calculations
    mag_masked = magnitude[mask > 0]
    lap_masked = laplacian[mask > 0]
    gray_vals = gray_masked[mask > 0]

    if len(mag_masked) > 0:
        features = [
            np.mean(mag_masked),      # Mean gradient magnitude (contrast)
            np.std(mag_masked),       # Std gradient magnitude (dissimilarity)
            np.mean(lap_masked),      # Mean Laplacian (homogeneity measure)
            np.var(lap_masked),       # Laplacian variance (energy)
            np.corrcoef(gray_vals, mag_masked)[0,1] if len(gray_vals) > 1 else 0,  # Correlation
            np.mean(np.abs(lap_masked))  # ASM-like measure
        ]
    else:
        features = [0.0] * 6

    return features


def extract_color_moments(img):
    img = _safe_bgr(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    channels = cv2.split(hsv)

    moments = []
    for ch in channels:
        ch = ch.astype(np.float32)
        mean = np.mean(ch)
        variance = np.var(ch)
        third = np.mean((ch - mean) ** 3)
        fourth = np.mean((ch - mean) ** 4)

        moments.extend([
            float(mean),
            float(variance),
            float(third),
            float(fourth)
        ])

    return moments


def extract_shape_features(img):
    img = _safe_bgr(img)
    mask = _leaf_binary_mask(img)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return [0.0] * 6

    cnt = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)

    x, y, w, h = cv2.boundingRect(cnt)
    rect_area = float(w * h) if w > 0 and h > 0 else 1.0

    aspect_ratio = float(w) / float(h) if h > 0 else 0.0
    extent = float(area) / rect_area if rect_area > 0 else 0.0
    compactness = float((perimeter ** 2) / (4 * np.pi * area)) if area > 0 else 0.0
    circularity = float((4 * np.pi * area) / (perimeter ** 2)) if perimeter > 0 else 0.0

    return [
        float(area),
        float(perimeter),
        float(compactness),
        float(aspect_ratio),
        float(extent),
        float(circularity)
    ]


def extract_fft_features(img):
    img = _safe_bgr(img)
    gray, _ = _masked_gray_blur(img, use_interior=True)
    gray = gray.astype(np.float32)

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.log(np.abs(fshift) + 1.0)

    mean_mag = float(np.mean(magnitude))
    std_mag = float(np.std(magnitude))
    max_mag = float(np.max(magnitude))
    high_freq_count = float(np.sum(magnitude > mean_mag))

    return [mean_mag, std_mag, max_mag, high_freq_count]


def extract_vegetation_indices(img):
    """Extract vegetation indices commonly used in plant health assessment."""
    img = _safe_bgr(img)
    # Convert to float for calculations
    img_float = img.astype(np.float32) / 255.0

    # Split channels
    b, g, r = cv2.split(img_float)

    # Avoid division by zero
    r = np.where(r == 0, 1e-8, r)
    b = np.where(b == 0, 1e-8, b)
    g = np.where(g == 0, 1e-8, g)

    # Normalized Difference Vegetation Index (NDVI) - adapted for RGB
    ndvi = (g - r) / (g + r + 1e-8)

    # Green Normalized Difference Vegetation Index (GNDVI)
    gndvi = (g - r) / (g + r + 1e-8)

    # Red-Green Ratio
    rg_ratio = r / (g + 1e-8)

    # Blue-Green Ratio
    bg_ratio = b / (g + 1e-8)

    # Excess Green Index
    exg = 2 * g - r - b

    # Excess Red Index
    exr = 1.4 * r - g

    # Color Index of Vegetation Extraction (CIVE)
    cive = 0.441 * r - 0.811 * g + 0.385 * b + 18.78745

    # Get mask for leaf pixels only
    mask = _leaf_interior_mask(img) > 0

    if np.sum(mask) > 0:
        # Calculate statistics only on leaf pixels
        features = [
            np.mean(ndvi[mask]),
            np.std(ndvi[mask]),
            np.mean(gndvi[mask]),
            np.std(gndvi[mask]),
            np.mean(rg_ratio[mask]),
            np.std(rg_ratio[mask]),
            np.mean(bg_ratio[mask]),
            np.std(bg_ratio[mask]),
            np.mean(exg[mask]),
            np.std(exg[mask]),
            np.mean(exr[mask]),
            np.std(exr[mask]),
            np.mean(cive[mask]),
            np.std(cive[mask])
        ]
    else:
        features = [0.0] * 14

    return features


def extract_enhanced_glcm_features(img):
    """Extract enhanced texture features using basic statistical measures."""
    img = _safe_bgr(img)
    gray, mask = _masked_gray_blur(img, use_interior=True)

    # Ensure we have valid pixels
    if np.sum(mask > 0) < 100:
        return [0.0] * 12

    # Use only masked region
    gray_masked = gray.copy()
    gray_masked[mask == 0] = 0

    # Calculate basic texture statistics
    if gray_masked.max() > 0:
        # Normalize
        gray_norm = (gray_masked / gray_masked.max() * 255).astype(np.uint8)

        # Calculate gradients in different directions
        sobelx = cv2.Sobel(gray_norm, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray_norm, cv2.CV_64F, 0, 1, ksize=3)

        # Magnitude and direction
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        direction = np.arctan2(sobely, sobelx)

        # Apply mask
        magnitude_masked = magnitude[mask > 0]
        direction_masked = direction[mask > 0]

        if len(magnitude_masked) > 0:
            features = [
                np.mean(magnitude_masked),
                np.std(magnitude_masked),
                np.mean(direction_masked),
                np.std(direction_masked),
                np.mean(gray_norm[mask > 0]),
                np.std(gray_norm[mask > 0]),
                # Additional texture measures
                cv2.Laplacian(gray_norm, cv2.CV_64F).var(),  # Laplacian variance
                np.mean(np.abs(sobelx[mask > 0])),  # Mean horizontal gradient
                np.mean(np.abs(sobely[mask > 0])),  # Mean vertical gradient
                np.corrcoef(gray_norm[mask > 0], magnitude[mask > 0])[0,1] if len(magnitude_masked) > 1 else 0,
                np.corrcoef(gray_norm[mask > 0], direction[mask > 0])[0,1] if len(direction_masked) > 1 else 0,
                len(magnitude_masked) / np.sum(mask > 0)  # Texture density
            ]
        else:
            features = [0.0] * 12
    else:
        features = [0.0] * 12

    return features


def extract_edge_features(img):
    """Extract edge-based features for leaf texture analysis."""
    img = _safe_bgr(img)
    gray, mask = _masked_gray_blur(img, use_interior=True)

    # Apply Canny edge detection
    edges = cv2.Canny(gray, 50, 150)

    # Apply mask to focus on leaf only
    edges_masked = cv2.bitwise_and(edges, edges, mask=mask)

    # Calculate edge density
    total_pixels = np.sum(mask > 0)
    edge_pixels = np.sum(edges_masked > 0)

    if total_pixels > 0:
        edge_density = edge_pixels / total_pixels
    else:
        edge_density = 0.0

    # Edge statistics
    edge_stats = []
    if edge_pixels > 0:
        # Find contours of edges
        contours, _ = cv2.findContours(edges_masked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            # Edge contour statistics
            areas = [cv2.contourArea(cnt) for cnt in contours if cv2.contourArea(cnt) > 0]
            perimeters = [cv2.arcLength(cnt, True) for cnt in contours if cv2.arcLength(cnt, True) > 0]

            if areas:
                edge_stats = [
                    edge_density,
                    np.mean(areas),
                    np.std(areas) if len(areas) > 1 else 0,
                    np.max(areas),
                    len(areas),  # number of edge segments
                    np.mean(perimeters) if perimeters else 0,
                    np.std(perimeters) if len(perimeters) > 1 else 0
                ]
            else:
                edge_stats = [edge_density, 0, 0, 0, 0, 0, 0]
        else:
            edge_stats = [edge_density, 0, 0, 0, 0, 0, 0]
    else:
        edge_stats = [0.0] * 7

    return edge_stats


def extract_color_ratios(img):
    """Extract color ratio features that indicate plant health."""
    img = _safe_bgr(img)
    mask = _leaf_interior_mask(img) > 0

    if np.sum(mask) == 0:
        return [0.0] * 12

    # Get leaf pixels only
    leaf_pixels = img[mask]

    # Convert to float
    leaf_pixels = leaf_pixels.astype(np.float32) / 255.0

    if leaf_pixels.ndim != 2 or leaf_pixels.shape[1] != 3:
        return [0.0] * 12

    # Split channels
    b = leaf_pixels[:, 0]
    g = leaf_pixels[:, 1]
    r = leaf_pixels[:, 2]

    # Avoid division by zero
    r = np.where(r == 0, 1e-8, r)
    g = np.where(g == 0, 1e-8, g)
    b = np.where(b == 0, 1e-8, b)

    # Color ratios
    rg_ratio = r / g
    rb_ratio = r / b
    gb_ratio = g / b

    gr_ratio = g / r
    br_ratio = b / r
    bg_ratio = b / g

    # Statistics for each ratio
    features = []
    for ratio in [rg_ratio, rb_ratio, gb_ratio, gr_ratio, br_ratio, bg_ratio]:
        features.extend([
            np.mean(ratio),
            np.std(ratio),
        ])

    return features


def extract_grouped_features(img):
    if img is None or img.size == 0:
        return {
            "hsv_stats": [0.0] * 6,
            "hsv_hist": [0.0] * 48,
            "lab_stats": [0.0] * 12,
            "lesion_features": [0.0] * 10,
            "lesion_features_raw": [0.0] * 10,
            "lesion_geometry": [0.0] * 8,
            "glcm": [0.0] * 6,
            "color_moments": [0.0] * 12,
            "shape": [0.0] * 6,
            "vegetation_indices": [0.0] * 14,
            "enhanced_glcm": [0.0] * 12,
            "lesion_morphology": [0.0] * 8,
            "color_ratios": [0.0] * 12,
        }

    return {
        "hsv_stats": extract_hsv_features(img),
        "hsv_hist": extract_hsv_histogram_features(img, bins=16),
        "lab_stats": extract_lab_features(img),
        "lesion_features": extract_lesion_features(img),
        "lesion_features_raw": extract_lesion_features(img),
        "lesion_geometry": extract_lesion_geometry(img),
        "glcm": extract_texture_features(img),
        "color_moments": extract_color_moments(img),
        "shape": extract_shape_features(img),
        "vegetation_indices": extract_vegetation_indices(img),
        "enhanced_glcm": extract_enhanced_glcm_features(img),
        "lesion_morphology": extract_lesion_morphology(img),
        "color_ratios": extract_color_ratios(img),
    }


def extract_svm_feature_groups(preprocessed_img, kmeans_img):
    raw_features = extract_grouped_features(preprocessed_img)
    kmeans_features = extract_grouped_features(kmeans_img)
    kmeans_features["lesion_features_raw"] = raw_features["lesion_features"]
    kmeans_features["lesion_geometry"] = raw_features["lesion_geometry"]

    combined = {
        f"raw__{group}": raw_features[group]
        for group in RAW_PRODUCTION_GROUPS
    }
    combined.update({
        f"kmeans__{group}": kmeans_features[group]
        for group in KMEANS_PRODUCTION_GROUPS
    })
    return combined


def resolve_feature_groups(grouped_features, selected_groups):
    resolved_groups = list(selected_groups)
    if resolved_groups and all("__" not in group for group in resolved_groups):
        resolved_groups = [
            f"{view}__{group}"
            for view in ("raw", "kmeans")
            for group in resolved_groups
            if f"{view}__{group}" in grouped_features
        ]
    missing_groups = [
        group for group in resolved_groups if group not in grouped_features
    ]
    if missing_groups:
        raise KeyError(f"Feature groups are missing: {', '.join(missing_groups)}")
    return resolved_groups


def feature_weights_for_groups(grouped_features, selected_groups):
    weights = []
    for group in resolve_feature_groups(grouped_features, selected_groups):
        _, separator, base_group = group.partition("__")
        weight = GROUP_WEIGHTS.get(base_group if separator else group, 1.0)
        weights.extend([weight] * np.asarray(grouped_features[group]).size)
    return np.asarray(weights, dtype=np.float64)


def combine_feature_groups(grouped_features, selected_groups):
    features = []
    for group in resolve_feature_groups(grouped_features, selected_groups):
        values = np.array(grouped_features[group], dtype=np.float32)
        features.extend(values.tolist())
    return features


def extract_features_by_groups(img, selected_groups):
    grouped = extract_grouped_features(img)
    return combine_feature_groups(grouped, selected_groups)


def extract_baseline_features(img):
    return extract_features_by_groups(img, BASELINE_GROUPS)


def extract_advanced_features(img):
    return extract_features_by_groups(img, ALL_GROUPS)