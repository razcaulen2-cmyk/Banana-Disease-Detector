import os
import cv2
import numpy as np

from preprocessing.image_preprocessing import preprocess_image
from preprocessing.segmentation import segment_kmeans
from features.hsv_features import extract_hsv_features
from utils.dataset_classes import class_label_map

LABELS = None

def load_dataset(dataset_path):
    X, y = [], []
    labels = class_label_map(dataset_path)

    for class_name, label in labels.items():
        folder = os.path.join(dataset_path, class_name)

        if not os.path.isdir(folder):
            continue

        for file in os.listdir(folder):
            img_path = os.path.join(folder, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            img = preprocess_image(img)
            img = segment_kmeans(img)
            features = extract_hsv_features(img)

            X.append(features)
            y.append(label)

    return np.array(X), np.array(y)
import os
import cv2
import numpy as np

from preprocessing.image_preprocessing import preprocess_image
from preprocessing.segmentation import segment_kmeans
from features.hsv_features import extract_hsv_features

LABELS = None

def load_dataset(dataset_path):
    X, y = [], []
    labels = class_label_map(dataset_path)

    for class_name, label in labels.items():
        folder = os.path.join(dataset_path, class_name)

        for file in os.listdir(folder):
            img_path = os.path.join(folder, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            img = preprocess_image(img)
            img = segment_kmeans(img)
            features = extract_hsv_features(img)

            X.append(features)
            y.append(label)

    return np.array(X), np.array(y)
