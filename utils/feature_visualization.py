"""
Feature visualization utilities for generating visual summaries of extracted features.
Creates HSV histograms, GLCM heatmaps, vegetation masks, edge maps, FFT previews, and feature charts.
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os


def _ensure_bgr(img):
    """Ensure image is in BGR format."""
    if img is None:
        return np.zeros((224, 224, 3), dtype=np.uint8)
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def _leaf_binary_mask(img):
    """Create binary mask of leaf."""
    img = _ensure_bgr(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 8, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def _leaf_interior_mask(img, erosion_size=15):
    """Create interior mask of leaf."""
    mask = _leaf_binary_mask(img)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion_size, erosion_size))
    interior = cv2.erode(mask, kernel, iterations=1)
    if np.sum(interior > 0) < 500:
        interior = mask
    return interior


def generate_hsv_histogram_visual(img, base_name):
    """Generate HSV histogram visualization."""
    img = _ensure_bgr(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), tight_layout=True)
    fig.suptitle(f'HSV Histograms - {base_name}', fontsize=10, fontweight='bold')
    
    # Hue histogram
    hist_h = cv2.calcHist([h], [0], None, [180], [0, 180])
    axes[0].plot(hist_h, color='red', linewidth=1)
    axes[0].fill_between(range(len(hist_h)), hist_h.flatten(), alpha=0.3, color='red')
    axes[0].set_title('Hue', fontsize=9)
    axes[0].set_xlabel('Bin')
    axes[0].set_ylabel('Count')
    axes[0].grid(True, alpha=0.3)
    
    # Saturation histogram
    hist_s = cv2.calcHist([s], [0], None, [256], [0, 256])
    axes[1].plot(hist_s, color='green', linewidth=1)
    axes[1].fill_between(range(len(hist_s)), hist_s.flatten(), alpha=0.3, color='green')
    axes[1].set_title('Saturation', fontsize=9)
    axes[1].set_xlabel('Bin')
    axes[1].set_ylabel('Count')
    axes[1].grid(True, alpha=0.3)
    
    # Value histogram
    hist_v = cv2.calcHist([v], [0], None, [256], [0, 256])
    axes[2].plot(hist_v, color='blue', linewidth=1)
    axes[2].fill_between(range(len(hist_v)), hist_v.flatten(), alpha=0.3, color='blue')
    axes[2].set_title('Value', fontsize=9)
    axes[2].set_xlabel('Bin')
    axes[2].set_ylabel('Count')
    axes[2].grid(True, alpha=0.3)
    
    return fig


def generate_glcm_heatmap_visual(img, base_name):
    """Generate GLCM texture heatmap visualization."""
    img = _ensure_bgr(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = _leaf_interior_mask(img)
    
    # Calculate gradient magnitude for texture visualization
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobelx**2 + sobely**2)
    
    # Normalize for visualization
    magnitude_norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), tight_layout=True)
    fig.suptitle(f'Texture Analysis (GLCM-like) - {base_name}', fontsize=10, fontweight='bold')
    
    # Texture magnitude heatmap
    im1 = axes[0].imshow(magnitude_norm, cmap='hot')
    axes[0].set_title('Gradient Magnitude Heatmap', fontsize=9)
    axes[0].axis('off')
    plt.colorbar(im1, ax=axes[0], label='Magnitude')
    
    # Direction heatmap
    direction = np.arctan2(sobely, sobelx)
    direction_norm = cv2.normalize(direction, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    im2 = axes[1].imshow(direction_norm, cmap='hsv')
    axes[1].set_title('Gradient Direction Heatmap', fontsize=9)
    axes[1].axis('off')
    plt.colorbar(im2, ax=axes[1], label='Direction (rad)')
    
    return fig


def generate_vegetation_mask_visual(img, base_name):
    """Generate vegetation mask and indices visualization."""
    img = _ensure_bgr(img)
    img_float = img.astype(np.float32) / 255.0
    b, g, r = cv2.split(img_float)
    
    # Avoid division by zero
    r = np.where(r == 0, 1e-8, r)
    g = np.where(g == 0, 1e-8, g)
    b = np.where(b == 0, 1e-8, b)
    
    # Calculate vegetation indices
    ndvi = (g - r) / (g + r + 1e-8)
    exg = 2 * g - r - b
    
    # Get mask
    mask = _leaf_interior_mask(img) > 0
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), tight_layout=True)
    fig.suptitle(f'Vegetation Indices - {base_name}', fontsize=10, fontweight='bold')
    
    # Binary mask
    axes[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0, 0].contour(mask, colors='red', linewidths=2)
    axes[0, 0].set_title('Leaf Mask Overlay', fontsize=9)
    axes[0, 0].axis('off')
    
    # NDVI
    im1 = axes[0, 1].imshow(ndvi, cmap='RdYlGn', vmin=-1, vmax=1)
    axes[0, 1].set_title('NDVI (Normalized Difference Vegetation Index)', fontsize=9)
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1])
    
    # Excess Green
    im2 = axes[1, 0].imshow(exg, cmap='RdYlGn')
    axes[1, 0].set_title('Excess Green Index (ExG)', fontsize=9)
    axes[1, 0].axis('off')
    plt.colorbar(im2, ax=axes[1, 0])
    
    # Vegetation mask (high values indicate vegetation)
    vegetation_mask = (ndvi > 0.1).astype(np.uint8) * 255
    im3 = axes[1, 1].imshow(vegetation_mask, cmap='Greens')
    axes[1, 1].set_title('Vegetation Mask (NDVI > 0.1)', fontsize=9)
    axes[1, 1].axis('off')
    plt.colorbar(im3, ax=axes[1, 1])
    
    return fig


def generate_edge_map_visual(img, base_name):
    """Generate edge detection maps visualization."""
    img = _ensure_bgr(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = _leaf_interior_mask(img)
    
    # Different edge detection methods
    canny = cv2.Canny(gray, 50, 150)
    canny_masked = cv2.bitwise_and(canny, canny, mask=mask)
    
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel_norm = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    sobel_masked = cv2.bitwise_and(sobel_norm, sobel_norm, mask=mask)
    
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_abs = np.abs(laplacian)
    laplacian_norm = cv2.normalize(laplacian_abs, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    laplacian_masked = cv2.bitwise_and(laplacian_norm, laplacian_norm, mask=mask)
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), tight_layout=True)
    fig.suptitle(f'Edge Detection Analysis - {base_name}', fontsize=10, fontweight='bold')
    
    # Original with mask
    axes[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0, 0].contour(mask, colors='lime', linewidths=2)
    axes[0, 0].set_title('Original with Mask', fontsize=9)
    axes[0, 0].axis('off')
    
    # Canny edges
    axes[0, 1].imshow(canny_masked, cmap='gray')
    axes[0, 1].set_title('Canny Edge Detection', fontsize=9)
    axes[0, 1].axis('off')
    
    # Sobel
    axes[1, 0].imshow(sobel_masked, cmap='gray')
    axes[1, 0].set_title('Sobel Edge Detection', fontsize=9)
    axes[1, 0].axis('off')
    
    # Laplacian
    axes[1, 1].imshow(laplacian_masked, cmap='gray')
    axes[1, 1].set_title('Laplacian Edge Detection', fontsize=9)
    axes[1, 1].axis('off')
    
    return fig


def generate_fft_preview_visual(img, base_name):
    """Generate FFT frequency spectrum visualization."""
    img = _ensure_bgr(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask = _leaf_interior_mask(img)
    
    # Apply mask
    gray_masked = gray.copy()
    gray_masked[mask == 0] = 0
    
    # FFT
    f = np.fft.fft2(gray_masked)
    fshift = np.fft.fftshift(f)
    magnitude = np.log(np.abs(fshift) + 1.0)
    phase = np.angle(fshift)
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), tight_layout=True)
    fig.suptitle(f'FFT (Frequency Domain) Analysis - {base_name}', fontsize=10, fontweight='bold')
    
    # Original image
    axes[0, 0].imshow(gray_masked, cmap='gray')
    axes[0, 0].set_title('Original Image', fontsize=9)
    axes[0, 0].axis('off')
    
    # Magnitude spectrum
    im1 = axes[0, 1].imshow(magnitude, cmap='hot')
    axes[0, 1].set_title('Magnitude Spectrum (Log Scale)', fontsize=9)
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1])
    
    # Phase spectrum
    im2 = axes[1, 0].imshow(phase, cmap='hsv')
    axes[1, 0].set_title('Phase Spectrum', fontsize=9)
    axes[1, 0].axis('off')
    plt.colorbar(im2, ax=axes[1, 0])
    
    # 1D magnitude profile (radial)
    center = np.array(magnitude.shape) / 2
    y_profile = magnitude[int(center[0]), :]
    axes[1, 1].plot(y_profile, linewidth=1, color='blue')
    axes[1, 1].fill_between(range(len(y_profile)), y_profile, alpha=0.3, color='blue')
    axes[1, 1].set_title('Radial Magnitude Profile', fontsize=9)
    axes[1, 1].set_xlabel('Frequency')
    axes[1, 1].set_ylabel('Magnitude')
    axes[1, 1].grid(True, alpha=0.3)
    
    return fig


def generate_feature_chart_visual(grouped_features, base_name, class_name):
    """Generate feature value bar charts visualization."""
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f'Feature Summary - {class_name}/{base_name}', fontsize=12, fontweight='bold')
    
    gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.3)
    
    feature_groups = list(grouped_features.keys())
    colors = plt.cm.tab20(np.linspace(0, 1, len(feature_groups)))
    
    for idx, (group_name, values) in enumerate(grouped_features.items()):
        row = idx // 3
        col = idx % 3
        
        if row >= 3:
            break
        
        ax = fig.add_subplot(gs[row, col])
        
        # Ensure values are arrays
        if isinstance(values, (int, float)):
            values = [values]
        elif isinstance(values, np.ndarray):
            values = values.flatten()
        elif not isinstance(values, list):
            values = list(values)
        
        # Limit to first 10 values for display
        display_values = values[:10]
        display_indices = range(len(display_values))
        
        bars = ax.bar(display_indices, display_values, color=colors[idx], alpha=0.7, edgecolor='black', linewidth=0.5)
        ax.set_title(f'{group_name} ({len(values)} features)', fontsize=8, fontweight='bold')
        ax.set_xlabel('Feature Index', fontsize=7)
        ax.set_ylabel('Value', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.2, axis='y')
        
        # Add value labels on bars
        if len(display_values) <= 5:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}',
                       ha='center', va='bottom', fontsize=6)
    
    plt.subplots_adjust(hspace=0.4, wspace=0.3)
    return fig


def save_all_feature_visuals(path_prefix, grouped_features, img, base_name, class_name):
    """
    Save all 6 feature visualization types for comprehensive feature analysis.
    
    Generates:
    1. HSV histogram plot (color distributions)
    2. GLCM heatmap (texture analysis)
    3. Vegetation mask visual (NDVI, ExG, leaf boundary)
    4. Edge detection maps (Canny, Sobel, Laplacian)
    5. FFT spectrum preview (frequency domain)
    6. Feature bar charts (all feature groups)
    
    Args:
        path_prefix: Directory prefix for saving (e.g., "training_artifacts/healthy/feature_visuals")
        grouped_features: Dictionary of feature groups
        img: Image used for feature extraction
        base_name: Base filename (e.g., "h1_aug0")
        class_name: Class name (e.g., "healthy")
    """
    os.makedirs(path_prefix, exist_ok=True)
    
    saved_files = []
    
    try:
        # 1. HSV Histogram
        fig = generate_hsv_histogram_visual(img, base_name)
        hsv_path = os.path.join(path_prefix, f"{base_name}_hsv_histogram.jpg")
        fig.savefig(hsv_path, dpi=100)
        plt.close(fig)
        saved_files.append(hsv_path)
    except Exception as e:
        print(f"Warning: Could not save HSV histogram for {base_name}: {e}")
    
    try:
        # 2. GLCM Heatmap
        fig = generate_glcm_heatmap_visual(img, base_name)
        glcm_path = os.path.join(path_prefix, f"{base_name}_glcm_heatmap.jpg")
        fig.savefig(glcm_path, dpi=100)
        plt.close(fig)
        saved_files.append(glcm_path)
    except Exception as e:
        print(f"Warning: Could not save GLCM heatmap for {base_name}: {e}")
    
    try:
        # 3. Vegetation Mask
        fig = generate_vegetation_mask_visual(img, base_name)
        veg_path = os.path.join(path_prefix, f"{base_name}_vegetation_mask.jpg")
        fig.savefig(veg_path, dpi=100)
        plt.close(fig)
        saved_files.append(veg_path)
    except Exception as e:
        print(f"Warning: Could not save vegetation mask for {base_name}: {e}")
    
    try:
        # 4. Edge Maps
        fig = generate_edge_map_visual(img, base_name)
        edge_path = os.path.join(path_prefix, f"{base_name}_edge_map.jpg")
        fig.savefig(edge_path, dpi=100)
        plt.close(fig)
        saved_files.append(edge_path)
    except Exception as e:
        print(f"Warning: Could not save edge map for {base_name}: {e}")
    
    try:
        # 5. FFT Spectrum
        fig = generate_fft_preview_visual(img, base_name)
        fft_path = os.path.join(path_prefix, f"{base_name}_fft_spectrum.jpg")
        fig.savefig(fft_path, dpi=100)
        plt.close(fig)
        saved_files.append(fft_path)
    except Exception as e:
        print(f"Warning: Could not save FFT spectrum for {base_name}: {e}")
    
    try:
        # 6. Feature Bar Charts
        fig = generate_feature_chart_visual(grouped_features, base_name, class_name)
        chart_path = os.path.join(path_prefix, f"{base_name}_feature_chart.jpg")
        fig.savefig(chart_path, dpi=100)
        plt.close(fig)
        saved_files.append(chart_path)
    except Exception as e:
        print(f"Warning: Could not save feature chart for {base_name}: {e}")
    
    return saved_files
