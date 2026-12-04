import logging
import os
import joblib
import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from features.hsv_features import SVM_PRODUCTION_GROUPS, combine_feature_groups
from model.train_model import (
    collect_original_image_paths,
    process_image_to_grouped_features,
    split_original_samples,
)
from model.inference import load_stage_models, predict_with_stage_models
from utils.dataset_classes import discover_dataset_classes, display_class_name

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


def build_features(dataset_path):
    X, y = [], []
    samples = collect_original_image_paths(dataset_path, logger=lambda _: None)
    _, test_samples = split_original_samples(samples)

    for img_path, label, _ in test_samples:
        img = cv2.imread(img_path)
        if img is None:
            continue
        _, _, grouped_features = process_image_to_grouped_features(img)
        if grouped_features is None:
            continue
        X.append(combine_feature_groups(grouped_features, SVM_PRODUCTION_GROUPS))
        y.append(label)

    if not X:
        raise ValueError("No usable holdout images were available for evaluation.")
    return np.array(X), np.array(y)


def main():
    try:
        logging.info('Building features from dataset...')
        dataset_path = os.path.join('data', 'dataset')
        X, y = build_features(dataset_path)
        logging.info('Built features: X shape=%s, y shape=%s', getattr(X, 'shape', None), getattr(y, 'shape', None))

        scaler = joblib.load(os.path.join('model', 'scaler.pkl'))
        svm = joblib.load(os.path.join('model', 'svm_banana_model.pkl'))
        stage_models = load_stage_models(os.path.abspath("."))
        class_names = discover_dataset_classes(dataset_path)
        y_pred = np.asarray([
            predict_with_stage_models(
                features.reshape(1, -1),
                class_names,
                svm,
                scaler,
                stage_models,
            )["class_index"]
            for features in X
        ])

        logging.info('Accuracy: %0.6f', accuracy_score(y, y_pred))
        display_names = [
            display_class_name(class_name)
            for class_name in class_names
        ]
        logging.info('\nClassification Report:\n%s', classification_report(y, y_pred, target_names=display_names))
        logging.info('\nConfusion Matrix:\n%s', confusion_matrix(y, y_pred))

    except Exception as e:
        logging.exception('Evaluation failed: %s', e)


if __name__ == '__main__':
    main()
