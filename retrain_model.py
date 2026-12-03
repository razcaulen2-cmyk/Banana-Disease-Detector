#!/usr/bin/env python
"""Retrain the model with new patches applied"""

import sys
import os
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.train_model import train_production_model

print("=" * 70)
print("RETRAINING MODEL WITH PATCHES APPLIED")
print("=" * 70)
print("\nPatches being applied:")
print("  PATCH 1: SVM Tuning (C=10.0, gamma=0.01)")
print("  PATCH 2: Lesion Detection Fix (disease-specific hue ranges)")
print("  PATCH 3: Feature Weights Optimization (12 GROUP_WEIGHTS tuned)")
print("  PATCH 4: Class-Specific Augmentation (3 strategies)")
print("  PATCH 5: Lesion Morphology Features (new 8-feature group)")
print("\nStarting training...")
print("-" * 70)

def progress_callback(message, progress):
    print(f"[{progress*100:5.1f}%] {message}")

try:
    result = train_production_model(
        dataset_path="data/dataset",
        out_dir="model",
        logger=print,
        progress_callback=progress_callback
    )
    
    print("-" * 70)
    print("\n✓ MODEL TRAINING COMPLETE")
    print("\nResults:")
    print(f"  Model saved to: {result['model_path']}")
    print(f"  Scaler saved to: {result['scaler_path']}")
    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:  {result['accuracy']:.2%}")
    print(f"  Precision: {result['precision']:.4f}")
    print(f"  Recall:    {result['recall']:.4f}")
    print(f"  F1 Score:  {result['f1_score']:.4f}")
    print(f"\nDataset Metrics:")
    print(f"  Original total:       {result['original_total']}")
    print(f"  Original train:       {result['original_train_count']}")
    print(f"  Original test:        {result['original_test_count']}")
    print(f"  Augmented train:      {result['augmented_train_count']}")
    print(f"  Features extracted:   {result['feature_count']}")
    
    print(f"\nPer-class F1 scores:")
    for label_key, metrics_dict in result['per_class_metrics'].items():
        class_name = metrics_dict.get('class', label_key)
        print(f"  {class_name:15s}: F1={metrics_dict.get('f1_score', 0):.4f}")
        
except Exception as e:
    print(f"\n✗ ERROR: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)
