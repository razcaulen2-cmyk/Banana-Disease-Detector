import os
import sys
import cv2
import json
import hashlib
import joblib
import random
import shutil
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from features.hsv_features import (
    ALL_FEATURE_GROUPS,
    PRODUCTION_GROUPS,
    SVM_PRODUCTION_GROUPS,
    extract_svm_feature_groups,
    combine_feature_groups
)
from features.scaling import FeatureWeightedScaler
from features.hsv_features import feature_weights_for_groups
from preprocessing.image_preprocessing import preprocess_image, detect_and_isolate_leaf
from preprocessing.segmentation import segment_kmeans
from utils.feature_visualization import save_all_feature_visuals
from utils.dataset_classes import (
    canonical_class_name,
    discover_dataset_classes,
    display_class_name,
)


DEFAULT_DATASET_PATH = "data/dataset"
RANDOM_STATE = 42
PRODUCTION_SVM_PARAMETERS = {
    "kernel": "rbf",
    "C": 5.0,
    "gamma": "scale",
    "class_weight": {
        0: 1.05,
        1: 1.10,
        2: 1.10,
        3: 1.00,
        4: 1.15,
        5: 1.15,
    },
}
STAGE_SVM_PARAMETERS = {
    "kernel": "rbf",
    "C": 5.0,
    "gamma": "scale",
    "class_weight": "balanced",
}

ABLATION_CONFIGS = {
    "hsv_histogram_only": ["hsv_hist"],
    "glcm_only": ["glcm"],
    "vegetation_indices_only": ["vegetation_indices"],
    "hsv_lab": ["hsv_stats", "hsv_hist", "lab_stats"],
    "hsv_lesion": ["hsv_stats", "hsv_hist", "lesion_features", "lesion_features_raw", "lesion_geometry"],
    "hsv_lab_lesion": ["hsv_stats", "hsv_hist", "lab_stats", "lesion_features", "lesion_features_raw", "lesion_geometry"],
    "all_features": list(ALL_FEATURE_GROUPS),
    "production_features": list(PRODUCTION_GROUPS),
    "svm_production_features": list(SVM_PRODUCTION_GROUPS),
}

AUGMENTATION_LIMITS = {
    "healthy": 4,
    "sigatoka": 4,
    "pestalotiopsis": 4,
    "default": 3,
}


def augment_image(img, class_name=None):
    """Return a compact, realistic augmentation set instead of exploding the dataset."""
    rows, cols = img.shape[:2]
    class_key = (class_name or "").lower()
    limit = AUGMENTATION_LIMITS.get(class_key, AUGMENTATION_LIMITS["default"])
    augmented = []

    def add_variation(transform):
        if transform is not None:
            augmented.append(transform)

    # Always keep the original and a horizontal flip; add only the most useful variants.
    add_variation(img)
    add_variation(cv2.flip(img, 1))

    if class_key == "healthy":
        matrix = cv2.getRotationMatrix2D((cols / 2, rows / 2), 8, 1.0)
        add_variation(cv2.warpAffine(img, matrix, (cols, rows), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv_bright = hsv.copy()
        hsv_bright[:, :, 2] = np.clip(hsv_bright[:, :, 2] + 10, 0, 255)
        add_variation(cv2.cvtColor(hsv_bright.astype(np.uint8), cv2.COLOR_HSV2BGR))

    elif class_key == "sigatoka":
        for angle in (-10, 10):
            matrix = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1.0)
            add_variation(cv2.warpAffine(img, matrix, (cols, rows), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))

        contrast_enhanced = cv2.convertScaleAbs(img, alpha=1.25, beta=4)
        add_variation(contrast_enhanced)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv_boost = hsv.copy()
        hsv_boost[:, :, 1] = np.clip(hsv_boost[:, :, 1] * 1.18, 0, 255)
        add_variation(cv2.cvtColor(hsv_boost.astype(np.uint8), cv2.COLOR_HSV2BGR))

    else:
        for angle in (-10, 10):
            matrix = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1.0)
            add_variation(cv2.warpAffine(img, matrix, (cols, rows), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv_dark = hsv.copy()
        hsv_dark[:, :, 2] = np.clip(hsv_dark[:, :, 2] - 12, 0, 255)
        add_variation(cv2.cvtColor(hsv_dark.astype(np.uint8), cv2.COLOR_HSV2BGR))

        if class_key == "pestalotiopsis":
            contrast_enhanced = cv2.convertScaleAbs(img, alpha=1.18, beta=2)
            add_variation(contrast_enhanced)

    # Keep the final augmentation set compact and reproducible.
    return augmented[:limit]


def ensure_artifact_dirs(base_dir, labels):
    subfolders = [
        "original",
        "augmented",
        "preprocessed",
        "segmented",
        "feature_visuals",
        "feature_vectors"
    ]

    for label in labels:
        for sub in subfolders:
            os.makedirs(os.path.join(base_dir, label, sub), exist_ok=True)


def _to_json_serializable(value):
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    if isinstance(value, (np.float32, np.float64, np.int32, np.int64, np.integer, np.floating)):
        return float(value)
    if isinstance(value, list):
        return [_to_json_serializable(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_json_serializable(v) for k, v in value.items()}
    return value


def save_feature_vector_json(path, grouped_features):
    serializable = {}
    for key, value in grouped_features.items():
        serializable[key] = _to_json_serializable(value)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=4)


def _ensure_bgr(img):
    if img is None:
        return None
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def save_feature_visual_summary(
    path,
    class_name,
    base_name,
    original_img,
    augmented_img,
    preprocessed_img,
    segmented_img,
    grouped_features
):
    """
    Creates an actual image file inside feature_visuals.
    """
    try:
        canvas_h = 760
        canvas_w = 1280
        canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)

        thumb_w = 280
        thumb_h = 180

        def prep_thumb(img):
            if img is None:
                return np.full((thumb_h, thumb_w, 3), 220, dtype=np.uint8)
            img = _ensure_bgr(img)
            return cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)

        original_thumb = prep_thumb(original_img)
        augmented_thumb = prep_thumb(augmented_img)
        preprocessed_thumb = prep_thumb(preprocessed_img)
        segmented_thumb = prep_thumb(segmented_img)

        canvas[50:50 + thumb_h, 40:40 + thumb_w] = original_thumb
        canvas[50:50 + thumb_h, 360:360 + thumb_w] = augmented_thumb
        canvas[280:280 + thumb_h, 40:40 + thumb_w] = preprocessed_thumb
        canvas[280:280 + thumb_h, 360:360 + thumb_w] = segmented_thumb

        cv2.putText(canvas, "Original", (40, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
        cv2.putText(canvas, "Augmented", (360, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
        cv2.putText(canvas, "Preprocessed", (40, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
        cv2.putText(canvas, "Segmented", (360, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)

        cv2.rectangle(canvas, (690, 40), (1235, 705), (255, 255, 255), -1)
        cv2.rectangle(canvas, (690, 40), (1235, 705), (185, 185, 185), 2)

        cv2.putText(canvas, f"Class: {class_name}", (720, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 90, 40), 2)
        cv2.putText(canvas, f"Sample: {base_name}", (720, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 2)
        cv2.putText(canvas, "Feature Groups", (720, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)

        y = 200
        for group_name, values in grouped_features.items():
            if y > 660:
                break

            if isinstance(values, np.ndarray):
                feature_count = values.size
                preview_vals = values.flatten()[:3]
                preview_txt = ", ".join([f"{float(v):.3f}" for v in preview_vals])
            elif isinstance(values, list):
                feature_count = len(values)
                preview_txt = ", ".join([f"{float(v):.3f}" for v in values[:3]]) if values else "empty"
            else:
                feature_count = 1
                preview_txt = str(values)

            line1 = f"{group_name} ({feature_count})"
            line2 = f"sample: {preview_txt}"

            cv2.putText(canvas, line1, (720, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 2)
            y += 26
            cv2.putText(canvas, line2, (735, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (95, 95, 95), 1)
            y += 34

        cv2.imwrite(path, canvas)

    except Exception as e:
        print(f"Could not save feature visual for {base_name}: {e}")


def save_training_artifacts(
    artifact_root,
    class_name,
    base_name,
    original_img,
    augmented_img,
    preprocessed_img,
    segmented_img,
    grouped_features,
    save_feature_visuals=True
):
    class_dir = os.path.join(artifact_root, class_name)

    original_path = os.path.join(class_dir, "original", f"{base_name}.jpg")
    augmented_path = os.path.join(class_dir, "augmented", f"{base_name}.jpg")
    preprocessed_path = os.path.join(class_dir, "preprocessed", f"{base_name}.jpg")
    segmented_path = os.path.join(class_dir, "segmented", f"{base_name}.jpg")

    cv2.imwrite(original_path, original_img)
    cv2.imwrite(augmented_path, augmented_img)
    cv2.imwrite(preprocessed_path, preprocessed_img)
    cv2.imwrite(segmented_path, segmented_img)

    vector_json_path = os.path.join(class_dir, "feature_vectors", f"{base_name}.json")
    save_feature_vector_json(vector_json_path, grouped_features)

    if save_feature_visuals:
        feature_visuals_dir = os.path.join(class_dir, "feature_visuals")
        save_all_feature_visuals(
            feature_visuals_dir,
            grouped_features,
            segmented_img,
            base_name,
            class_name
        )


def collect_original_image_paths(dataset_path, logger=print, max_samples_per_class=120, random_state=RANDOM_STATE):
    random.seed(random_state)
    labels = {
        class_name: label
        for label, class_name in enumerate(discover_dataset_classes(dataset_path))
    }
    samples = []

    for class_name, label in labels.items():
        folder = os.path.join(dataset_path, class_name)
        if not os.path.isdir(folder):
            logger(f"Missing folder: {folder} (skipping)")
            continue

        files = [
            f for f in os.listdir(folder)
            if os.path.isfile(os.path.join(folder, f))
        ]

        if len(files) > max_samples_per_class:
            files = random.sample(files, max_samples_per_class)

        logger(f"{class_name}: using {len(files)} original files")

        for file in files:
            samples.append((os.path.join(folder, file), label, class_name))

    if len(samples) == 0:
        raise ValueError("No dataset images found.")

    return samples


def collect_correction_image_paths(correction_path, class_names):
    if not os.path.isdir(correction_path):
        return []

    labels = {class_name: label for label, class_name in enumerate(class_names)}
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    samples = []
    for folder_name in sorted(os.listdir(correction_path)):
        folder_path = os.path.join(correction_path, folder_name)
        if not os.path.isdir(folder_path):
            continue

        class_name = canonical_class_name(folder_name)
        if class_name not in labels:
            raise ValueError(
                f"Unknown correction class folder '{folder_name}' in {correction_path}."
            )

        for filename in sorted(os.listdir(folder_path)):
            image_path = os.path.join(folder_path, filename)
            extension = os.path.splitext(filename)[1].lower()
            if os.path.isfile(image_path) and extension in image_extensions:
                samples.append((image_path, labels[class_name], class_name))

    return samples


def compute_leaf_quality_metrics(isolated_leaf):
    """
    Softer gate than before:
    - allows more valid leaves through
    - still rejects extremely weak inputs
    """
    if isolated_leaf is None or isolated_leaf.size == 0:
        return {
            "leaf_area_ratio": 0.0,
            "green_ratio": 0.0,
            "mean_brightness": 0.0,
            "blur_score": 0.0
        }

    h, w = isolated_leaf.shape[:2]
    total_pixels = max(h * w, 1)

    gray = cv2.cvtColor(isolated_leaf, cv2.COLOR_BGR2GRAY)
    non_black_mask = gray > 10
    leaf_pixels = int(np.count_nonzero(non_black_mask))
    leaf_area_ratio = leaf_pixels / total_pixels

    hsv = cv2.cvtColor(isolated_leaf, cv2.COLOR_BGR2HSV)
    hch = hsv[:, :, 0]
    sch = hsv[:, :, 1]
    vch = hsv[:, :, 2]

    green_mask = (
        (hch >= 20) & (hch <= 100) &
        (sch >= 20) &
        (vch >= 20) &
        non_black_mask
    )
    green_pixels = int(np.count_nonzero(green_mask))
    green_ratio = green_pixels / max(leaf_pixels, 1)

    mean_brightness = float(vch[non_black_mask].mean()) if leaf_pixels > 0 else 0.0
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    return {
        "leaf_area_ratio": float(leaf_area_ratio),
        "green_ratio": float(green_ratio),
        "mean_brightness": float(mean_brightness),
        "blur_score": float(blur_score)
    }


def process_image_to_grouped_features(img):
    isolated_leaf, leaf_detected, _ = detect_and_isolate_leaf(img)
    if not leaf_detected or isolated_leaf is None:
        return None, None, None

    quality = compute_leaf_quality_metrics(isolated_leaf)

    # softer than the previous strict version
    if quality["leaf_area_ratio"] < 0.04:
        return None, None, None

    if quality["blur_score"] < 8:
        return None, None, None

    img_p = preprocess_image(isolated_leaf)
    seg = segment_kmeans(img_p)
    grouped = extract_svm_feature_groups(img_p, seg)
    return img_p, seg, grouped


def split_original_samples(samples, random_state=RANDOM_STATE):
    labels = np.asarray([sample[1] for sample in samples], dtype=np.int64)
    content_hashes = []
    for image_path, _, _ in samples:
        with open(image_path, "rb") as image_file:
            content_hashes.append(hashlib.sha256(image_file.read()).hexdigest())

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state,
    )
    train_indices, test_indices = next(
        splitter.split(np.zeros(len(samples)), labels, content_hashes)
    )
    return (
        [samples[index] for index in train_indices],
        [samples[index] for index in test_indices],
    )


def build_split_feature_banks(
    dataset_path,
    artifact_root,
    logger=print,
    progress_callback=None,
    progress_start=0.0,
    progress_end=0.60,
    random_state=RANDOM_STATE,
    correction_path=None,
):
    random.seed(random_state)
    samples = collect_original_image_paths(dataset_path, logger=logger, random_state=random_state)
    train_samples, test_samples = split_original_samples(samples, random_state)
    class_names = discover_dataset_classes(dataset_path)
    unique_classes = np.unique([sample[1] for sample in samples])
    if len(unique_classes) < 2:
        raise ValueError("Need at least two dataset classes.")
    if correction_path is None:
        correction_path = os.path.join(
            os.path.dirname(os.path.abspath(dataset_path)),
            "corrections",
        )
    correction_samples = collect_correction_image_paths(correction_path, class_names)
    if correction_samples:
        logger(
            f"Using {len(correction_samples)} labeled correction images in training only."
        )

    train_grouped_bank = []
    y_train = []

    test_grouped_bank = []
    y_test = []

    total_steps = len(train_samples) + len(test_samples)
    processed_steps = 0

    for img_path, label, class_name in train_samples:
        if progress_callback:
            raw = processed_steps / max(total_steps, 1)
            scaled = progress_start + (raw * (progress_end - progress_start))
            progress_callback("Processing training images...", scaled)

        processed_steps += 1

        try:
            img = cv2.imread(img_path)
            if img is None:
                continue

            augmented_images = augment_image(img, class_name)

            for aug_idx, aug in enumerate(augmented_images):
                try:
                    img_p, seg, grouped = process_image_to_grouped_features(aug)
                    if grouped is None:
                        continue

                    train_grouped_bank.append(grouped)
                    y_train.append(label)

                    base_name = f"{os.path.splitext(os.path.basename(img_path))[0]}_aug{aug_idx}"
                    save_training_artifacts(
                        artifact_root=artifact_root,
                        class_name=class_name,
                        base_name=base_name,
                        original_img=img,
                        augmented_img=aug,
                        preprocessed_img=img_p,
                        segmented_img=seg,
                        grouped_features=grouped,
                        save_feature_visuals=False
                    )

                    if progress_callback:
                        inner_progress = raw + ((aug_idx + 1) / max(len(augmented_images), 1)) * (progress_end - raw)
                        progress_callback("Processing augmented images...", inner_progress)

                except Exception as inner_e:
                    logger(f"Skipped augmented training sample in {img_path}: {inner_e}")
                    continue

        except Exception as e:
            logger(f"Skipped training file {img_path}: {e}")
            continue

    for img_path, label, class_name in correction_samples:
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Could not read correction image: {img_path}")

        img_p, seg, grouped = process_image_to_grouped_features(img)
        if grouped is None:
            raise ValueError(
                f"Correction image failed leaf preprocessing: {img_path}"
            )

        train_grouped_bank.append(grouped)
        y_train.append(label)
        base_name = f"correction_{os.path.splitext(os.path.basename(img_path))[0]}"
        save_training_artifacts(
            artifact_root=artifact_root,
            class_name=class_name,
            base_name=base_name,
            original_img=img,
            augmented_img=img,
            preprocessed_img=img_p,
            segmented_img=seg,
            grouped_features=grouped,
            save_feature_visuals=False,
        )

    for img_path, label, _ in test_samples:
        if progress_callback:
            raw = processed_steps / max(total_steps, 1)
            scaled = progress_start + (raw * (progress_end - progress_start))
            progress_callback("Processing testing images...", scaled)

        processed_steps += 1

        try:
            img = cv2.imread(img_path)
            if img is None:
                continue

            _, _, grouped = process_image_to_grouped_features(img)
            if grouped is None:
                continue

            test_grouped_bank.append(grouped)
            y_test.append(label)

        except Exception as e:
            logger(f"Skipped testing file {img_path}: {e}")
            continue

    if len(train_grouped_bank) == 0:
        raise ValueError("No usable training samples were produced.")
    if len(test_grouped_bank) == 0:
        raise ValueError("No usable testing samples were produced.")

    if progress_callback:
        progress_callback("Finished feature extraction.", progress_end)

    split_info = {
        "original_total": len(samples),
        "original_train_count": len(train_samples),
        "original_test_count": len(test_samples),
        "augmented_train_count": len(train_grouped_bank),
        "test_count": len(test_grouped_bank),
        "correction_count": len(correction_samples),
    }

    return (
        train_grouped_bank,
        np.array(y_train, dtype=np.int64),
        test_grouped_bank,
        np.array(y_test, dtype=np.int64),
        split_info
    )


def build_matrix_from_bank(grouped_bank, selected_groups):
    if not grouped_bank:
        raise ValueError("Cannot build a feature matrix from an empty feature bank.")

    if selected_groups and all("__" not in group for group in selected_groups):
        selected_groups = [
            f"{view}__{group}"
            for view in ("raw", "kmeans")
            for group in selected_groups
            if f"{view}__{group}" in grouped_bank[0]
        ]
    if not selected_groups:
        raise ValueError("No requested feature groups are available.")

    X = []
    for grouped in grouped_bank:
        X.append(combine_feature_groups(grouped, selected_groups))
    return np.array(X, dtype=np.float32)


def evaluate_repeated_stratified_cv(
    X, y, class_names, n_splits=5, n_repeats=2, feature_weights=None
):
    """Evaluate a feature matrix without changing the production SVM."""
    splitter = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=RANDOM_STATE
    )
    scores = []
    for train_indices, test_indices in splitter.split(X, y):
        _, _, metrics = train_single_variant(
            X[train_indices],
            X[test_indices],
            y[train_indices],
            y[test_indices],
            class_names,
            feature_weights=feature_weights,
        )
        scores.append({"accuracy": metrics["accuracy"], "f1_score": metrics["f1_score"]})

    accuracies = [score["accuracy"] for score in scores]
    f1_scores = [score["f1_score"] for score in scores]
    return {
        "folds": len(scores),
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies)),
        "f1_mean": float(np.mean(f1_scores)),
        "f1_std": float(np.std(f1_scores)),
        "scores": scores,
    }


def train_single_variant(
    X_train, X_test, y_train, y_test, class_names, feature_weights=None
):
    if feature_weights is None:
        feature_weights = np.ones(X_train.shape[1], dtype=np.float64)
    scaler = FeatureWeightedScaler(tuple(feature_weights))
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    base = SVC(
        random_state=42,
        **PRODUCTION_SVM_PARAMETERS,
    )

    clf = CalibratedClassifierCV(
        estimator=base,
        method="sigmoid",
        cv=3,
        ensemble=False,
    )
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    metrics = calculate_classification_metrics(y_test, y_pred, class_names)
    return clf, scaler, metrics


def calculate_classification_metrics(y_true, y_pred, class_names):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    class_labels = sorted(np.unique(np.concatenate((y_true, y_pred))))
    per_class_precision, per_class_recall, per_class_f1, per_class_support = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=None,
        labels=class_labels,
        zero_division=0
    )
    display_names = [display_class_name(class_names[label]) for label in class_labels]

    metrics = {
        "per_class_metrics": {
            str(label): {
                "class": class_name,
                "precision": float(precision_value),
                "recall": float(recall_value),
                "f1_score": float(f1_value),
                "support": int(support_value)
            }
            for label, class_name, precision_value, recall_value, f1_value, support_value in zip(
                class_labels, display_names, per_class_precision, per_class_recall,
                per_class_f1, per_class_support
            )
        },
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=class_labels,
            target_names=display_names,
            output_dict=False,
            zero_division=0
        )
    }

    return metrics


def train_stage_models(
    X_train,
    X_test,
    y_train,
    y_test,
    class_names,
    logger=print,
    feature_weights=None,
):
    """Train a two-stage pipeline optimized for weak-class separation.

    Stage 1: Healthy vs disease gate
    Stage 2: Disease-only classifier for the non-healthy classes
    """
    healthy_idx = class_names.index("healthy") if "healthy" in class_names else None
    if healthy_idx is None:
        logger("Healthy class not found; skipping stage training")
        return None, None, None, None

    healthy_train = (y_train == healthy_idx).astype(np.int64)
    healthy_test = (y_test == healthy_idx).astype(np.int64)
    if len(np.unique(healthy_train)) < 2:
        logger("Healthy gate cannot be trained because healthy label is missing from train split")
        return None, None, None, None

    if feature_weights is None:
        feature_weights = np.ones(X_train.shape[1], dtype=np.float64)
    gate_scaler = FeatureWeightedScaler(tuple(feature_weights))
    gate_X_train = gate_scaler.fit_transform(X_train)
    gate_X_test = gate_scaler.transform(X_test)

    gate_model = SVC(
        random_state=42,
        **STAGE_SVM_PARAMETERS,
    )
    gate_model = CalibratedClassifierCV(
        estimator=gate_model,
        method="sigmoid",
        cv=3,
        ensemble=False,
    )
    gate_model.fit(gate_X_train, healthy_train)
    gate_pred = gate_model.predict(gate_X_test)
    gate_accuracy = accuracy_score(healthy_test, gate_pred)

    disease_mask_train = y_train != healthy_idx
    disease_mask_test = y_test != healthy_idx
    if np.count_nonzero(disease_mask_train) < 2 or np.count_nonzero(disease_mask_test) < 1:
        logger("Disease-only stage cannot be trained; not enough non-healthy samples")
        return gate_model, gate_scaler, None, None

    disease_X_train = X_train[disease_mask_train]
    disease_y_train = y_train[disease_mask_train]
    disease_X_test = X_test[disease_mask_test]
    disease_y_test = y_test[disease_mask_test]

    disease_scaler = FeatureWeightedScaler(tuple(feature_weights))
    disease_X_train_s = disease_scaler.fit_transform(disease_X_train)
    disease_X_test_s = disease_scaler.transform(disease_X_test)

    disease_model = SVC(
        random_state=42,
        **STAGE_SVM_PARAMETERS,
    )
    disease_model = CalibratedClassifierCV(
        estimator=disease_model,
        method="sigmoid",
        cv=3,
        ensemble=False,
    )
    disease_model.fit(disease_X_train_s, disease_y_train)
    disease_pred = disease_model.predict(disease_X_test_s)
    disease_accuracy = accuracy_score(disease_y_test, disease_pred)

    logger(f"Healthy gate accuracy={gate_accuracy:.4f}, disease stage accuracy={disease_accuracy:.4f}")
    return gate_model, gate_scaler, disease_model, disease_scaler


def train_production_model(
    dataset_path=DEFAULT_DATASET_PATH,
    out_dir="model",
    model_name="svm_banana_model.pkl",
    scaler_name="scaler.pkl",
    logger=print,
    progress_callback=None,
):
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    os.makedirs(out_dir, exist_ok=True)

    model_path = os.path.join(out_dir, model_name)
    scaler_path = os.path.join(out_dir, scaler_name)

    artifact_root = os.path.join(out_dir, "training_artifacts")
    if os.path.exists(artifact_root):
        try:
            shutil.rmtree(artifact_root)
        except OSError:
            pass
    class_names = discover_dataset_classes(dataset_path)
    if len(class_names) < 2:
        raise ValueError("Need at least two dataset class folders.")
    ensure_artifact_dirs(artifact_root, class_names)

    if progress_callback:
        progress_callback("Collecting and splitting original images (80/20)...", 0.0)

    (
        train_grouped_bank,
        y_train,
        test_grouped_bank,
        y_test,
        split_info
    ) = build_split_feature_banks(
        dataset_path,
        artifact_root=artifact_root,
        logger=logger,
        progress_callback=progress_callback,
        progress_start=0.0,
        progress_end=0.60
    )

    if len(train_grouped_bank) < 10:
        raise ValueError("Not enough training samples after preprocessing.")
    if len(test_grouped_bank) < 3:
        raise ValueError("Not enough testing samples after preprocessing.")

    if progress_callback:
        progress_callback("Building production feature matrices...", 0.70)

    X_train = build_matrix_from_bank(train_grouped_bank, ABLATION_CONFIGS["svm_production_features"])
    X_test = build_matrix_from_bank(test_grouped_bank, ABLATION_CONFIGS["svm_production_features"])
    feature_weights = feature_weights_for_groups(
        train_grouped_bank[0],
        ABLATION_CONFIGS["svm_production_features"],
    )

    if progress_callback:
        progress_callback("Training production model...", 0.82)

    clf, scaler, metrics = train_single_variant(
        X_train,
        X_test,
        y_train,
        y_test,
        class_names,
        feature_weights=feature_weights,
    )

    gate_model, gate_scaler, disease_model, disease_scaler = train_stage_models(
        X_train,
        X_test,
        y_train,
        y_test,
        class_names,
        logger=logger,
        feature_weights=feature_weights,
    )
    stage_metrics = None
    if all(
        component is not None
        for component in (gate_model, gate_scaler, disease_model, disease_scaler)
    ):
        from model.inference import predict_with_stage_models

        stage_models = {
            "healthy_gate_model": gate_model,
            "healthy_gate_scaler": gate_scaler,
            "disease_model": disease_model,
            "disease_scaler": disease_scaler,
        }
        stage_predictions = [
            predict_with_stage_models(
                features.reshape(1, -1),
                class_names,
                clf,
                scaler,
                stage_models,
            )["class_index"]
            for features in X_test
        ]
        stage_metrics = calculate_classification_metrics(
            y_test,
            np.asarray(stage_predictions, dtype=np.int64),
            class_names,
        )

    if progress_callback:
        progress_callback("Saving model and scaler...", 0.95)

    joblib.dump(clf, model_path)
    joblib.dump(scaler, scaler_path)

    if gate_model is not None and gate_scaler is not None:
        joblib.dump(gate_model, os.path.join(out_dir, "healthy_gate_model.pkl"))
        joblib.dump(gate_scaler, os.path.join(out_dir, "healthy_gate_scaler.pkl"))
    if disease_model is not None and disease_scaler is not None:
        joblib.dump(disease_model, os.path.join(out_dir, "disease_classifier_model.pkl"))
        joblib.dump(disease_scaler, os.path.join(out_dir, "disease_classifier_scaler.pkl"))

    if progress_callback:
        progress_callback("Training complete!", 1.0)

    deployed_metrics = stage_metrics if stage_metrics is not None else metrics
    result = {
        "mode": "training",
        "model_path": model_path,
        "scaler_path": scaler_path,
        "accuracy": deployed_metrics["accuracy"],
        "precision": deployed_metrics["precision"],
        "recall": deployed_metrics["recall"],
        "f1_score": deployed_metrics["f1_score"],
        "confusion_matrix": deployed_metrics["confusion_matrix"],
        "classification_report": deployed_metrics["classification_report"],
        "per_class_metrics": deployed_metrics["per_class_metrics"],
        "multiclass_svm_metrics": metrics,
        "sample_count": int(split_info["augmented_train_count"] + split_info["test_count"]),
        "feature_count": int(X_train.shape[1]),
        "original_total": int(split_info["original_total"]),
        "original_train_count": int(split_info["original_train_count"]),
        "original_test_count": int(split_info["original_test_count"]),
        "augmented_train_count": int(split_info["augmented_train_count"]),
        "test_count": int(split_info["test_count"]),
        "correction_count": int(split_info["correction_count"]),
        "artifact_root": artifact_root,
        "class_names": class_names,
        "two_stage_ready": gate_model is not None and disease_model is not None,
    }
    return result


def run_ablation_study(
    dataset_path=DEFAULT_DATASET_PATH,
    out_dir="model",
    ablation_name="ablation_results.json",
    logger=print,
    progress_callback=None,
):
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    os.makedirs(out_dir, exist_ok=True)

    model_path = os.path.join(out_dir, "svm_banana_model.pkl")
    scaler_path = os.path.join(out_dir, "scaler.pkl")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("Please train the model first before running ablation study.")

    ablation_path = os.path.join(out_dir, ablation_name)

    artifact_root = os.path.join(out_dir, "training_artifacts")
    ensure_artifact_dirs(artifact_root, discover_dataset_classes(dataset_path))

    if progress_callback:
        progress_callback("Preparing 80/20 ablation dataset...", 0.0)

    (
        train_grouped_bank,
        y_train,
        test_grouped_bank,
        y_test,
        split_info
    ) = build_split_feature_banks(
        dataset_path,
        artifact_root=artifact_root,
        logger=logger,
        progress_callback=progress_callback,
        progress_start=0.0,
        progress_end=0.40
    )

    if progress_callback:
        progress_callback("Running ablation variants...", 0.45)

    ablation_results = {}
    variant_names = list(ABLATION_CONFIGS.keys())
    total_variants = len(variant_names)

    for i, variant_name in enumerate(variant_names):
        selected_groups = ABLATION_CONFIGS[variant_name]

        start = 0.45
        end = 0.95
        variant_progress = start + ((i / total_variants) * (end - start))
        if progress_callback:
            progress_callback(f"Training variant: {variant_name}", variant_progress)

        X_train = build_matrix_from_bank(train_grouped_bank, selected_groups)
        X_test = build_matrix_from_bank(test_grouped_bank, selected_groups)
        feature_weights = feature_weights_for_groups(
            train_grouped_bank[0],
            selected_groups,
        )

        clf, scaler, metrics = train_single_variant(
            X_train, X_test, y_train, y_test,
            discover_dataset_classes(dataset_path),
            feature_weights=feature_weights,
        )

        ablation_results[variant_name] = {
            "groups": selected_groups,
            "feature_count": int(X_train.shape[1]),
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "confusion_matrix": metrics["confusion_matrix"],
            "classification_report": metrics["classification_report"],
            "original_train_count": int(split_info["original_train_count"]),
            "original_test_count": int(split_info["original_test_count"]),
            "augmented_train_count": int(split_info["augmented_train_count"]),
            "test_count": int(split_info["test_count"]),
        }

        logger(f"{variant_name} -> accuracy={metrics['accuracy']:.4f}, f1={metrics['f1_score']:.4f}")

    best_variant = max(ablation_results.items(), key=lambda x: x[1]["f1_score"])

    summary = {
        "best_variant_name": best_variant[0],
        "best_variant_f1": best_variant[1]["f1_score"],
        "original_total": int(split_info["original_total"]),
        "original_train_count": int(split_info["original_train_count"]),
        "original_test_count": int(split_info["original_test_count"]),
        "augmented_train_count": int(split_info["augmented_train_count"]),
        "test_count": int(split_info["test_count"]),
        "variants": ablation_results
    }

    with open(ablation_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    return {
        "mode": "ablation",
        "ablation_path": ablation_path,
        "best_variant_name": summary["best_variant_name"],
        "best_variant_f1": summary["best_variant_f1"],
        "variants": ablation_results,
        "original_total": summary["original_total"],
        "original_train_count": summary["original_train_count"],
        "original_test_count": summary["original_test_count"],
        "augmented_train_count": summary["augmented_train_count"],
        "test_count": summary["test_count"],
    }