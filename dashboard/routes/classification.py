import os

import cv2
import numpy as np
from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import login_required

from model.inference import load_stage_models, predict_with_stage_models
from utils.dataset_classes import discover_dataset_classes


def compute_leaf_quality_metrics(isolated_leaf):
    if isolated_leaf is None or isolated_leaf.size == 0:
        return {"leaf_area_ratio": 0.0, "green_ratio": 0.0, "mean_brightness": 0.0, "blur_score": 0.0}

    height, width = isolated_leaf.shape[:2]
    non_black_mask = cv2.cvtColor(isolated_leaf, cv2.COLOR_BGR2GRAY) > 10
    leaf_pixels = int(np.count_nonzero(non_black_mask))
    gray = cv2.cvtColor(isolated_leaf, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(isolated_leaf, cv2.COLOR_BGR2HSV)
    green_mask = ((hsv[:, :, 0] >= 20) & (hsv[:, :, 0] <= 100) &
                  (hsv[:, :, 1] >= 20) & (hsv[:, :, 2] >= 20) & non_black_mask)
    return {
        "leaf_area_ratio": float(leaf_pixels / max(height * width, 1)),
        "green_ratio": float(np.count_nonzero(green_mask) / max(leaf_pixels, 1)),
        "mean_brightness": float(hsv[:, :, 2][non_black_mask].mean()) if leaf_pixels else 0.0,
        "blur_score": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def create_classification_blueprint(
    get_cached_model,
    get_cached_scaler,
    image_to_base64,
):
    classification_api = Blueprint("classification", __name__)

    @classification_api.route("/classification", methods=["GET", "POST"])
    @login_required
    def index():
        from preprocessing.image_preprocessing import (
            detect_and_isolate_leaf,
            draw_isolated_leaf_preview,
            preprocess_image,
        )
        from preprocessing.segmentation import segment_kmeans
        import features.hsv_features as hsv_features_module

        result = None
        processing_images = {}
        leaf_detected = None
        model = get_cached_model()
        scaler = get_cached_scaler()

        if model is None or scaler is None:
            flash("Model/scaler not found. Train first.", "error")
            return redirect(url_for("home.index"))

        if request.method == "POST":
            if "file" not in request.files:
                flash("No file uploaded. Please choose an image to classify.", "error")
                return redirect(request.url)

            file = request.files["file"]
            if file.filename == "":
                flash("No file selected.", "error")
                return redirect(request.url)

            img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), 1)
            if img is None:
                flash("The uploaded image could not be read. Please try another file.", "error")
                return redirect(request.url)

            isolated_leaf, leaf_detected, leaf_contour = detect_and_isolate_leaf(img)
            processing_images["original"] = image_to_base64(img)

            if not leaf_detected or isolated_leaf is None:
                flash("No banana leaf could be detected from the uploaded image. Please upload a clearer banana leaf photo.", "warning")
                return render_template("classification.html", result=None, processing_images=processing_images, leaf_detected=False)

            quality = compute_leaf_quality_metrics(isolated_leaf)
            if quality["leaf_area_ratio"] < 0.05:
                flash("Leaf region is too small or unclear. Please retake the image closer to the leaf.", "warning")
                return render_template("classification.html", result=None, processing_images=processing_images, leaf_detected=False)

            detected_preview = draw_isolated_leaf_preview(img, isolated_leaf, leaf_contour)
            pre = preprocess_image(isolated_leaf)
            seg = segment_kmeans(pre)
            veg_feats = hsv_features_module.extract_vegetation_indices(seg)
            healthy_index_flag = veg_feats[0] > 0.05 and veg_feats[2] > 0.05
            grouped_features = hsv_features_module.extract_svm_feature_groups(pre, seg)
            feats_1d = hsv_features_module.combine_feature_groups(
                grouped_features, hsv_features_module.SVM_PRODUCTION_GROUPS
            )
            features = np.array(feats_1d, dtype=np.float32).reshape(1, -1)

            expected_features = getattr(scaler, "n_features_in_", None)
            if expected_features is None and hasattr(scaler, "mean_"):
                expected_features = scaler.mean_.shape[0]
            if expected_features is not None and features.shape[1] != expected_features:
                flash(f"Feature mismatch detected: model expects {expected_features} features, but extracted {features.shape[1]} features. Please retrain the model.", "error")
                return render_template("classification.html", result=None, processing_images=processing_images, leaf_detected=True)

            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            class_names = discover_dataset_classes(os.path.join(project_root, "data", "dataset"))
            stage_models = load_stage_models(project_root)
            prediction_result = predict_with_stage_models(
                features,
                class_names,
                model,
                scaler,
                stage_models,
            )

            result = {
                "prediction": prediction_result["label"],
                "confidence": prediction_result["confidence"],
                "features_count": len(feats_1d),
                "top_probs": prediction_result["top_probs"],
                "healthy_index_flag": healthy_index_flag,
                "raw_prediction": prediction_result["raw_prediction"],
            }
            processing_images = {
                "original": image_to_base64(img),
                "detected_leaf": image_to_base64(detected_preview),
                "preprocessed": image_to_base64(pre),
                "segmented": image_to_base64(seg),
            }

        return render_template("classification.html", result=result, processing_images=processing_images, leaf_detected=leaf_detected)

    return classification_api
