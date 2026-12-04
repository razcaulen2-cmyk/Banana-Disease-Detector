#!/usr/bin/env python
"""Evaluate the trained model on the duplicate-safe holdout."""

import os

import cv2
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from features.hsv_features import SVM_PRODUCTION_GROUPS, combine_feature_groups
from model.inference import load_stage_models, predict_with_stage_models
from model.train_model import (
    collect_original_image_paths,
    process_image_to_grouped_features,
    split_original_samples,
)
from utils.dataset_classes import discover_dataset_classes


MODEL_PATH = os.path.join("model", "svm_banana_model.pkl")
SCALER_PATH = os.path.join("model", "scaler.pkl")
DATASET_PATH = os.path.join("data", "dataset")


def main():
    print("=" * 70)
    print("TESTING NEWLY TRAINED MODEL")
    print("=" * 70)

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    stage_models = load_stage_models(os.path.abspath("."))
    class_names = discover_dataset_classes(DATASET_PATH)
    samples = collect_original_image_paths(DATASET_PATH, logger=lambda _: None)
    _, test_samples = split_original_samples(samples)

    X_test = []
    y_test = []
    for image_path, label, _ in test_samples:
        image = cv2.imread(image_path)
        if image is None:
            continue

        _, _, grouped_features = process_image_to_grouped_features(image)
        if grouped_features is None:
            continue

        X_test.append(combine_feature_groups(grouped_features, SVM_PRODUCTION_GROUPS))
        y_test.append(label)

    if not X_test:
        raise RuntimeError("No usable holdout images were available for evaluation.")

    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.int64)
    expected_features = getattr(scaler, "n_features_in_", None)
    if expected_features is not None and X_test.shape[1] != expected_features:
        raise ValueError(
            f"Model expects {expected_features} features, but evaluation extracted "
            f"{X_test.shape[1]}."
        )

    predictions = np.asarray([
        predict_with_stage_models(
            features.reshape(1, -1),
            class_names,
            model,
            scaler,
            stage_models,
        )["class_index"]
        for features in X_test
    ])
    print(f"Holdout images: {len(y_test)}")
    print(f"Feature count: {X_test.shape[1]}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions, average='weighted', zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_test, predictions, average='weighted', zero_division=0):.4f}")
    print(f"F1 score: {f1_score(y_test, predictions, average='weighted', zero_division=0):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=list(range(len(class_names)))))
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    ))


if __name__ == "__main__":
    main()
