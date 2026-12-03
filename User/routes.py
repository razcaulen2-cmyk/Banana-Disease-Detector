import base64
import os

import cv2
import joblib
import numpy as np
import mysql.connector
import features.hsv_features as hsv_features_module
from flask import flash, redirect, render_template, request, url_for

from .common import DB_CONFIG, get_cached_model, get_cached_scaler, image_to_base64
from preprocessing.image_preprocessing import (
    draw_isolated_leaf_preview,
    detect_and_isolate_leaf,
    preprocess_image,
)
from preprocessing.segmentation import segment_kmeans
from . import user_bp
from utils.dataset_classes import discover_dataset_classes, display_class_name

GUEST_USER_ID = 1


def compute_leaf_quality_metrics(isolated_leaf):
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
        (hch >= 25) & (hch <= 95) &
        (sch >= 35) &
        (vch >= 30) &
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


@user_bp.route('/')
def landing():
    return render_template('user_home.html')


@user_bp.route('/user')
def user():
    return redirect(url_for('user_bp.classification'))


@user_bp.route('/classification')
def classification():
    history = get_history()
    return render_template(
        'user_classification.html',
        history=history,
        result=None,
        processing_images=None,
        leaf_detected=None,
    )


@user_bp.route('/diseases')
def diseases():
    return render_template('user_disease.html')


@user_bp.route('/about')
def about():
    return render_template('user_about.html')


@user_bp.route('/user_classify', methods=['POST'])
def user_classify():
    model = get_cached_model()
    scaler = get_cached_scaler()

    if not model or not scaler:
        flash('Model/scaler not found. Train first.', 'error')
        return redirect(url_for('user_bp.classification'))

    processing_images = {}

    if 'file' not in request.files or request.files['file'].filename == '':
        flash('No file uploaded. Please choose an image to classify.', 'error')
        return redirect(url_for('user_bp.classification'))

    file = request.files['file']
    try:
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError('Could not read image')
    except Exception:
        flash('The uploaded image could not be read. Please try another file.', 'error')
        return redirect(url_for('user_bp.classification'))

    isolated_leaf, leaf_detected, leaf_contour = detect_and_isolate_leaf(img)
    processing_images['original'] = image_to_base64(img)

    if not leaf_detected or isolated_leaf is None:
        flash(
            'No banana leaf could be detected from the uploaded image. Please upload a clearer banana leaf photo.',
            'warning',
        )
        history = get_history()
        return render_template(
            'user_classification.html',
            result=None,
            processing_images=processing_images,
            leaf_detected=False,
            history=history,
        )

    quality = compute_leaf_quality_metrics(isolated_leaf)

    if quality["leaf_area_ratio"] < 0.12:
        flash('Leaf region is too small or unclear. Please retake the image closer to the leaf.', 'warning')
        history = get_history()
        return render_template(
            'user_classification.html',
            result=None,
            processing_images=processing_images,
            leaf_detected=False,
            history=history,
        )

    if quality["blur_score"] < 40:
        flash('Image is too blurry for reliable prediction. Please retake a clearer photo.', 'warning')
        history = get_history()
        return render_template(
            'user_classification.html',
            result=None,
            processing_images=processing_images,
            leaf_detected=False,
            history=history,
        )

    detected_preview = draw_isolated_leaf_preview(img, isolated_leaf, leaf_contour)

    pre = preprocess_image(isolated_leaf)
    seg = segment_kmeans(pre)

    veg_feats = hsv_features_module.extract_vegetation_indices(seg)
    healthy_index_flag = veg_feats[0] > 0.05 and veg_feats[2] > 0.05

    feats_1d = hsv_features_module.extract_features_by_groups(
        seg,
        hsv_features_module.ALL_GROUPS,
    )
    features = np.array(feats_1d, dtype=np.float32).reshape(1, -1)

    class_names = discover_dataset_classes(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'dataset'))
    model_classes = getattr(model, 'classes_', np.arange(len(class_names)))
    label_map = {
        int(label): display_class_name(class_names[int(label)])
        for label in model_classes
        if int(label) < len(class_names)
    }

    expected_features = None
    if hasattr(scaler, 'n_features_in_'):
        expected_features = scaler.n_features_in_
    elif hasattr(scaler, 'mean_'):
        expected_features = scaler.mean_.shape[0]

    if expected_features is not None and features.shape[1] != expected_features:
        flash(
            f'Model expects {expected_features} features, but extracted {features.shape[1]}. Please retrain the model.',
            'error',
        )
        history = get_history()
        return render_template(
            'user_classification.html',
            result=None,
            processing_images=processing_images,
            leaf_detected=True,
            history=history,
        )

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    raw_prediction, confidence, raw_prediction_label, top_probs = _predict_with_stage_models(
        features,
        class_names,
        model,
        scaler,
        project_root,
    )
    prediction = raw_prediction
    healthy_override_reason = None

    if hasattr(model, 'predict_proba'):
        features_scaled = scaler.transform(features)
        proba = model.predict_proba(features_scaled)[0]
        class_probs = {
            label_map[int(label)]: float(probability * 100.0)
            for label, probability in zip(model_classes, proba)
            if int(label) in label_map
        }
        healthy_prob = class_probs.get('Healthy', 0.0)
        top_probs = sorted(class_probs.items(), key=lambda x: x[1], reverse=True)

        top_label, top_conf = top_probs[0]
        second_label, second_conf = top_probs[1]
        confidence = float(top_conf)

        strong_ndvi = veg_feats[0] > 0.18
        strong_gndvi = veg_feats[2] > 0.18
        strong_exg = veg_feats[8] > 0.05
        strong_healthy_prob = healthy_prob > 35.0
        healthy_evidence = (
            int(strong_ndvi)
            + int(strong_gndvi)
            + int(strong_exg)
            + int(strong_healthy_prob)
        )

        if top_conf < 70.0:
            prediction = 'Uncertain'
        else:
            prediction = top_label

        if 'Healthy' in class_probs and prediction not in ['Healthy', 'Uncertain'] and healthy_evidence >= 3:
            prediction = 'Healthy'
            confidence = max(confidence, healthy_prob)
            healthy_override_reason = 'strong vegetation signal'

    raw_prediction = raw_prediction_label

    result = {
        'prediction': prediction,
        'confidence': confidence,
        'features_count': len(feats_1d),
        'top_probs': top_probs,
        'healthy_index_flag': healthy_index_flag,
        'raw_prediction': raw_prediction,
        'healthy_override_reason': healthy_override_reason,
    }

    processing_images = {
        'original': image_to_base64(img),
        'detected_leaf': image_to_base64(detected_preview),
        'preprocessed': image_to_base64(pre),
        'segmented': image_to_base64(seg),
    }

    conn = mysql.connector.connect(**DB_CONFIG)
    cursor = conn.cursor()
    cursor.execute(
        'INSERT INTO classifications (user_id, prediction, confidence, image_data) VALUES (%s, %s, %s, %s)',
        (
            GUEST_USER_ID,
            result['prediction'],
            result['confidence'],
            processing_images.get('original', ''),
        ),
    )
    conn.commit()

    # Keep only the latest 5 classification history entries for this user.
    cursor.execute(
        'SELECT id FROM classifications WHERE user_id = %s ORDER BY created_at DESC LIMIT 5',
        (GUEST_USER_ID,),
    )
    keep_ids = [row[0] for row in cursor.fetchall()]
    if keep_ids:
        placeholders = ','.join(['%s'] * len(keep_ids))
        delete_query = f'DELETE FROM classifications WHERE user_id = %s AND id NOT IN ({placeholders})'
        cursor.execute(delete_query, tuple([GUEST_USER_ID] + keep_ids))
        conn.commit()

    cursor.close()
    conn.close()

    history = get_history()
    return render_template(
        'user_classification.html',
        result=result,
        processing_images=processing_images,
        leaf_detected=leaf_detected,
        history=history,
    )


def get_history():
    conn = mysql.connector.connect(**DB_CONFIG)
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        'SELECT * FROM classifications WHERE user_id = %s ORDER BY created_at DESC LIMIT 5',
        (GUEST_USER_ID,),
    )
    history = cursor.fetchall()
    cursor.close()
    conn.close()
    return history