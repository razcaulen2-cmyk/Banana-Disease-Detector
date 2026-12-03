import os

import cv2
import joblib
import numpy as np
from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import login_required

from utils.dataset_classes import discover_dataset_classes, display_class_name


def _load_stage_models(project_root):
    gate_model = None
    gate_scaler = None
    disease_model = None
    disease_scaler = None

    gate_model_path = os.path.join(project_root, "model", "healthy_gate_model.pkl")
    gate_scaler_path = os.path.join(project_root, "model", "healthy_gate_scaler.pkl")
    disease_model_path = os.path.join(project_root, "model", "disease_classifier_model.pkl")
    disease_scaler_path = os.path.join(project_root, "model", "disease_classifier_scaler.pkl")

    if os.path.exists(gate_model_path) and os.path.exists(gate_scaler_path):
        gate_model = joblib.load(gate_model_path)
        gate_scaler = joblib.load(gate_scaler_path)
    if os.path.exists(disease_model_path) and os.path.exists(disease_scaler_path):
        disease_model = joblib.load(disease_model_path)
        disease_scaler = joblib.load(disease_scaler_path)

    return gate_model, gate_scaler, disease_model, disease_scaler


def _predict_with_stage_models(features, class_names, model, scaler, project_root):
    gate_model, gate_scaler, disease_model, disease_scaler = _load_stage_models(project_root)
    if gate_model is not None and gate_scaler is not None:
        gate_scaled = gate_scaler.transform(features)
        gate_probs = gate_model.predict_proba(gate_scaled)[0]
        healthy_index = np.where(gate_model.classes_ == 1)[0]
        healthy_conf = float(gate_probs[healthy_index[0]]) if len(healthy_index) else 0.0
        if healthy_conf >= 0.55:
            return "Healthy", float(healthy_conf * 100.0), "Healthy", [("Healthy", float(healthy_conf * 100.0))]
        if disease_model is not None and disease_scaler is not None:
            disease_scaled = disease_scaler.transform(features)
            pred_idx = int(disease_model.predict(disease_scaled)[0])
            disease_label = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
            disease_conf = 0.0
            if hasattr(disease_model, "predict_proba"):
                probs = disease_model.predict_proba(disease_scaled)[0]
                disease_conf = float(np.max(probs) * 100.0)
            return disease_label, disease_conf, disease_label, [(disease_label, disease_conf)]

    raw_pred = int(model.predict(scaler.transform(features))[0])
    raw_label = class_names[raw_pred] if raw_pred < len(class_names) else str(raw_pred)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(scaler.transform(features))[0]
        confidence = float(np.max(probs) * 100.0)
        return raw_label, confidence, raw_label, [(raw_label, confidence)]
    return raw_label, 0.0, raw_label, [(raw_label, 0.0)]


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
            grouped_features = hsv_features_module.extract_grouped_features(seg)
            raw_groups = hsv_features_module.extract_grouped_features(pre)
            grouped_features["lesion_features_raw"] = raw_groups["lesion_features"]
            grouped_features["lesion_geometry"] = raw_groups["lesion_geometry"]
            feats_1d = hsv_features_module.combine_feature_groups(
                grouped_features, hsv_features_module.ALL_GROUPS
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
            model_classes = getattr(model, "classes_", np.arange(len(class_names)))
            label_map = {
                int(label): display_class_name(class_names[int(label)])
                for label in model_classes
                if int(label) < len(class_names)
            }
            raw_prediction, confidence, raw_prediction_label, top_probs = _predict_with_stage_models(
                features,
                class_names,
                model,
                scaler,
                project_root,
            )
            prediction = raw_prediction
            healthy_override_reason = None
            if hasattr(model, "predict_proba"):
                features_scaled = scaler.transform(features)
                proba = model.predict_proba(features_scaled)[0]
                class_probs = {
                    label_map[int(label)]: float(probability * 100.0)
                    for label, probability in zip(model_classes, proba)
                    if int(label) in label_map
                }
                top_probs = sorted(class_probs.items(), key=lambda item: item[1], reverse=True)
                if top_probs:
                    top_label, top_conf = top_probs[0]
                    second_conf = top_probs[1][1] if len(top_probs) > 1 else 0.0
                    confidence = float(top_conf)
                    prediction = "Uncertain" if top_conf < 70.0 or top_conf - second_conf < 5.0 else top_label

                healthy_prob = class_probs.get("Healthy", 0.0)
                healthy_evidence = sum((
                    veg_feats[0] > 0.18,
                    veg_feats[2] > 0.18,
                    veg_feats[8] > 0.05,
                    healthy_prob > 35.0,
                ))
                if "Healthy" in class_probs and prediction not in ["Healthy", "Uncertain"] and healthy_evidence >= 3:
                    prediction = "Healthy"
                    confidence = max(confidence or 0.0, healthy_prob)
                    healthy_override_reason = "strong vegetation signal"
                    flash("Healthy leaf indicators are strong; overriding the classification to Healthy.", "info")

            raw_prediction = raw_prediction_label

            result = {
                "prediction": prediction,
                "confidence": confidence,
                "features_count": len(feats_1d),
                "top_probs": top_probs,
                "healthy_index_flag": healthy_index_flag,
                "raw_prediction": raw_prediction,
                "healthy_override_reason": healthy_override_reason,
            }
            processing_images = {
                "original": image_to_base64(img),
                "detected_leaf": image_to_base64(detected_preview),
                "preprocessed": image_to_base64(pre),
                "segmented": image_to_base64(seg),
            }

        return render_template("classification.html", result=result, processing_images=processing_images, leaf_detected=leaf_detected)

    return classification_api
