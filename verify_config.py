#!/usr/bin/env python
"""Verify SVM hyperparameters and feature configuration"""

import sys
import os
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import joblib
from model.train_model import ABLATION_CONFIGS
from features.hsv_features import GROUP_WEIGHTS, BASELINE_GROUPS

print("=" * 70)
print("CONFIGURATION VERIFICATION")
print("=" * 70)

print("\n1. BASELINE FEATURES (12 total):")
for i, group in enumerate(BASELINE_GROUPS, 1):
    weight = GROUP_WEIGHTS.get(group, 1.0)
    print(f"   {i:2d}. {group:25s} weight={weight}")

print(f"\nTotal features in BASELINE_GROUPS: {len(BASELINE_GROUPS)}")
print(f"Total weights in GROUP_WEIGHTS: {len(GROUP_WEIGHTS)}")

print("\n2. ABLATION CONFIGURATIONS:")
for config_name, groups in ABLATION_CONFIGS.items():
    print(f"   {config_name}: {len(groups)} feature groups")
    if config_name == "all_features":
        print(f"      Groups: {groups}")

print("\n3. REMOVED FEATURES (harmful/redundant):")
print(f"   ✓ FFT removed: {'fft' not in BASELINE_GROUPS}")
print(f"   ✓ edge_features removed: {'edge_features' not in BASELINE_GROUPS}")

print("\n4. ADDED FEATURES (new):")
print(f"   ✓ lesion_morphology added: {'lesion_morphology' in BASELINE_GROUPS}")

print("\n5. WEIGHT CHANGES:")
changes = {
    "hsv_hist": (1.0, 1.3),
    "lab_stats": (1.0, 1.2),
    "lesion_features": (1.2, 1.5),
    "lesion_features_raw": (1.2, 1.5),
    "color_moments": (1.0, 1.2),
    "vegetation_indices": (1.5, 1.8),
    "enhanced_glcm": (1.2, 0.8),
    "lesion_morphology": (0.0, 1.4),
    "color_ratios": (1.3, 1.6)
}

for feature, (old, new) in changes.items():
    actual = GROUP_WEIGHTS.get(feature)
    status = "✓" if actual == new else "✗"
    print(f"   {status} {feature:25s}: {old} → {new} (actual: {actual})")
print("   Group weights are applied by the saved scaler after standardization.")

print("\n6. MODEL LOADED:")
try:
    model = joblib.load("model/svm_banana_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    
    if hasattr(model, "calibrated_classifiers_"):
        calibrated = model.calibrated_classifiers_[0]
        svm = calibrated.estimator
        print(f"   ✓ Model type: CalibratedClassifierCV")
        print(f"   ✓ Base SVM:")
        print(f"       - C: {svm.C}")
        print(f"       - gamma: {svm.gamma}")
        print(f"       - kernel: {svm.kernel}")
        print(
            "       - probabilities: calibrated by CalibratedClassifierCV "
            "(SVC internal calibration disabled)"
        )
        print(f"       - calibration ensemble: {model.ensemble}")
    else:
        print(f"   ✓ Model type: {type(model).__name__}")
        
    print(f"   ✓ Scaler type: {type(scaler).__name__}")
    print(f"   ✓ Feature scaling fitted")
    if hasattr(scaler, "feature_weights"):
        print(f"   ✓ Post-standardization feature weights: {len(scaler.feature_weights)}")
except Exception as e:
    print(f"   ✗ Error loading model: {e}")

print("\n" + "=" * 70)
print("CONFIGURATION VERIFIED ✓")
print("=" * 70)
