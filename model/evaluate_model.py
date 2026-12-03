import logging
import os
import joblib
import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from preprocessing.image_preprocessing import preprocess_image
from preprocessing.segmentation import segment_kmeans
from features.hsv_features import extract_advanced_features
from utils.dataset_classes import discover_dataset_classes, display_class_name

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


def build_features(dataset_path):
    X, y = [], []
    LABELS = {
        class_name: label
        for label, class_name in enumerate(discover_dataset_classes(dataset_path))
    }

    for class_name, label in LABELS.items():
        folder = os.path.join(dataset_path, class_name)
        if not os.path.isdir(folder):
            continue
        for file in os.listdir(folder):
            img_path = os.path.join(folder, file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img_p = preprocess_image(img)
            img_s = segment_kmeans(img_p)
            hsv = extract_advanced_features(img_s)
            X.append(hsv)
            y.append(label)

    return np.array(X), np.array(y)


def main():
    try:
        logging.info('Building features from dataset...')
        X, y = build_features('data/dataset')
        logging.info('Built features: X shape=%s, y shape=%s', getattr(X, 'shape', None), getattr(y, 'shape', None))

        scaler = joblib.load('scaler.pkl')
        svm = joblib.load('svm_banana_model.pkl')

        Xs = scaler.transform(X)
        y_pred = svm.predict(Xs)

        logging.info('Accuracy: %0.6f', accuracy_score(y, y_pred))
        class_names = [
            display_class_name(class_name)
            for class_name in discover_dataset_classes('data/dataset')
        ]
        logging.info('\nClassification Report:\n%s', classification_report(y, y_pred, target_names=class_names))
        logging.info('\nConfusion Matrix:\n%s', confusion_matrix(y, y_pred))

    except Exception as e:
        logging.exception('Evaluation failed: %s', e)


if __name__ == '__main__':
    main()
