import cv2
import numpy as np


def detect_and_isolate_leaf(img):
    """
    Detect and isolate the banana leaf using HSV masking.
    Returns:
        isolated_leaf, detected(bool), best_contour
    """
    if img is None or img.size == 0:
        return img, False, None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Broad banana leaf-related color ranges
    green_mask = cv2.inRange(hsv, (20, 25, 25), (95, 255, 255))
    yellow_mask = cv2.inRange(hsv, (10, 20, 30), (40, 255, 255))
    brown_mask_1 = cv2.inRange(hsv, (0, 20, 20), (20, 255, 220))
    brown_mask_2 = cv2.inRange(hsv, (160, 20, 20), (179, 255, 220))

    mask = cv2.bitwise_or(green_mask, yellow_mask)
    mask = cv2.bitwise_or(mask, brown_mask_1)
    mask = cv2.bitwise_or(mask, brown_mask_2)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return img, False, None

    img_h, img_w = img.shape[:2]
    img_area = img_h * img_w

    best_contour = None
    best_score = -1

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.03:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        rect_area = w * h
        if rect_area == 0:
            continue

        fill_ratio = area / float(rect_area)
        aspect_ratio = max(w, h) / float(max(1, min(w, h)))

        score = area

        if aspect_ratio >= 1.4:
            score *= 1.4

        if fill_ratio >= 0.35:
            score *= 1.2

        if score > best_score:
            best_score = score
            best_contour = cnt

    if best_contour is None:
        return img, False, None

    clean_mask = np.zeros_like(mask)
    cv2.drawContours(clean_mask, [best_contour], -1, 255, -1)
    clean_mask = cv2.GaussianBlur(clean_mask, (11, 11), 0)

    isolated = cv2.bitwise_and(img, img, mask=clean_mask)

    return isolated, True, best_contour


def draw_isolated_leaf_preview(original_img, isolated_img, contour):
    """
    Draw contour and bounding box preview for UI.
    """
    if original_img is None:
        return original_img

    preview = original_img.copy()

    if contour is not None:
        cv2.drawContours(preview, [contour], -1, (0, 255, 0), 4)

        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(preview, (x, y), (x + w, y + h), (255, 120, 0), 3)

        label = "BANANA LEAF DETECTED"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)

        label_x = x
        label_y = max(35, y - 12)

        cv2.rectangle(
            preview,
            (label_x, label_y - th - 12),
            (label_x + tw + 16, label_y + 6),
            (0, 140, 255),
            -1
        )

        cv2.putText(
            preview,
            label,
            (label_x + 8, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

    return preview


def preprocess_image(img):
    """
    Standard preprocessing.
    """
    if img is None or img.size == 0:
        return img

    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge((lightness, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def enhance_image_contrast(img):
    if img is None or img.size == 0:
        return img

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)

    lab_enhanced = cv2.merge([l_enhanced, a, b])
    enhanced_img = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    return enhanced_img


def remove_background_noise(img):
    if img is None or img.size == 0:
        return img

    return cv2.bilateralFilter(img, 9, 75, 75)