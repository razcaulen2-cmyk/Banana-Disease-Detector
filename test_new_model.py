#!/usr/bin/env python
"""Test the newly trained model to verify accuracy"""

import sys
import os
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from features.hsv_features import extract_grouped_features
from model.train_model import ABLATION_CONFIGS
from utils.dataset_classes import discover_dataset_classes

print("=" * 70)
print("TESTING NEWLY TRAINED MODEL")
print("=" * 70)

# Load model and scaler
print("\nLoading model and scaler...")
model = joblib.load("model/svm_banana_model.pkl")
scaler = joblib.load("model/scaler.pkl")
print("✓ Model and scaler loaded")

# Discover classes
dataset_path = "data/dataset"
class_names = sorted(discover_dataset_classes(dataset_path))
print(f"\nClasses found: {class_names}")

# Load test images manually
print("\nLoading test images...")
y_test = []
test_images = []

for class_name in class_names:
    class_path = os.path.join(dataset_path, class_name)
    if os.path.isdir(class_path):
        class_idx = class_names.index(class_name)
        for img_file in os.listdir(class_path):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(class_path, img_file)
                img = cv2.imread(img_path)
                if img is not None:
                    test_images.append(img)
                    y_test.append(class_idx)

y_test = np.array(y_test, dtype=np.int64)
print(f"✓ Loaded {len(test_images)} test images")
print(f"  Class distribution: {np.bincount(y_test)}")

# Extract features
print("\nExtracting features...")
grouped_features_list = []
for idx, img in enumerate(test_images):
    if idx % 10 == 0:
        print(f"  [{idx:3d}/{len(test_images)}] Extracting...", end="\r")
    grouped = extract_grouped_features(img)
    # Combine features using all_features config
    feature_list = []
    for group_name in ABLATION_CONFIGS["all_features"]:
        if group_name in grouped:
            if isinstance(grouped[group_name], (list, np.ndarray)):
                feature_list.extend(grouped[group_name])
    grouped_features_list.append(feature_list)

print(f"  ✓ Extracted features for {len(grouped_features_list)} images")
print(f"  Feature vector length: {len(grouped_features_list[0])}")

# Prepare feature matrix
X_test = np.array(grouped_features_list, dtype=np.float32)
print(f"  Feature matrix shape: {X_test.shape}")

# Scale features
X_test_scaled = scaler.transform(X_test)

# Make predictions
print("\nMaking predictions...")
y_pred = model.predict(X_test_scaled)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)
print(f"\nOverall Metrics:")
print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1 Score:  {f1:.4f}")

# Per-class metrics
print(f"\nPer-class F1 Scores:")
cm = confusion_matrix(y_test, y_pred)
for i, class_name in enumerate(class_names):
    class_f1 = f1_score(y_test, y_pred, labels=[i], average='weighted', zero_division=0)
    support = np.sum(y_test == i)
    print(f"  {class_name:15s}: F1={class_f1:.4f} (support={int(support)})")

print(f"\nConfusion Matrix:")
print(cm)

print(f"\nClassification Report:")
report = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)
print(report)

print("=" * 70)
