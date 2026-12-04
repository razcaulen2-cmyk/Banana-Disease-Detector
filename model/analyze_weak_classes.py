"""
Analyze confusions between weak classes (Healthy vs Sigatoka)
"""
import json
import os
import numpy as np
from pathlib import Path

def analyze_feature_vectors():
    """
    Compare feature vectors from Healthy and Sigatoka classes
    to understand why they're being confused.
    """
    artifact_root = "training_artifacts"
    
    healthy_features = []
    sigatoka_features = []
    
    # Collect feature vectors
    for class_name, target_list in [("healthy", healthy_features), ("sigatoka", sigatoka_features)]:
        vectors_dir = os.path.join(artifact_root, class_name, "feature_vectors")
        if not os.path.isdir(vectors_dir):
            print(f"⚠️  No feature vectors found for {class_name}")
            continue
            
        for file in os.listdir(vectors_dir)[:20]:  # Sample first 20
            try:
                with open(os.path.join(vectors_dir, file), 'r') as f:
                    vectors = json.load(f)
                    target_list.append(vectors)
            except:
                pass
    
    if not healthy_features or not sigatoka_features:
        print("❌ Insufficient feature data")
        return
    
    print(f"✅ Loaded {len(healthy_features)} Healthy and {len(sigatoka_features)} Sigatoka vectors\n")
    
    # Compare key feature groups
    key_groups = [
        "hsv_stats",
        "hsv_hist", 
        "lesion_features",
        "vegetation_indices",
        "color_ratios",
        "color_moments"
    ]
    
    print("=" * 80)
    print("FEATURE GROUP COMPARISON: Healthy vs Sigatoka")
    print("=" * 80)
    
    for group in key_groups:
        if group not in healthy_features[0]:
            continue
            
        healthy_vals = [np.array(h[group], dtype=float).flatten() for h in healthy_features if group in h]
        sigatoka_vals = [np.array(s[group], dtype=float).flatten() for s in sigatoka_features if group in s]
        
        if not healthy_vals or not sigatoka_vals:
            continue
        
        healthy_arr = np.concatenate(healthy_vals) if healthy_vals else np.array([])
        sigatoka_arr = np.concatenate(sigatoka_vals) if sigatoka_vals else np.array([])
        
        print(f"\n📊 {group.upper()}")
        print(f"   Healthy:   μ={np.mean(healthy_arr):.4f}, σ={np.std(healthy_arr):.4f}")
        print(f"   Sigatoka:  μ={np.mean(sigatoka_arr):.4f}, σ={np.std(sigatoka_arr):.4f}")
        
        # Check overlap
        h_range = f"[{np.min(healthy_arr):.3f}, {np.max(healthy_arr):.3f}]"
        s_range = f"[{np.min(sigatoka_arr):.3f}, {np.max(sigatoka_arr):.3f}]"
        print(f"   Ranges: Healthy {h_range}, Sigatoka {s_range}")
        
        # Calculate separation score (higher = better)
        separation = abs(np.mean(healthy_arr) - np.mean(sigatoka_arr)) / (np.std(healthy_arr) + np.std(sigatoka_arr) + 1e-6)
        status = "✓ GOOD" if separation > 0.3 else "⚠️  WEAK"
        print(f"   Separation Score: {separation:.3f} {status}")


def analyze_confusion_matrix():
    """
    Extract insights from the confusion matrix
    """
    print("\n" + "=" * 80)
    print("CONFUSION MATRIX ANALYSIS")
    print("=" * 80)
    
    with open("latest_training_result.json", 'r') as f:
        results = json.load(f)
    
    # Map class indices
    classes = results["class_names"]
    cm = np.array(results["confusion_matrix"])
    
    # Find Healthy (1) and Sigatoka (5) rows
    healthy_idx = 1
    sigatoka_idx = 5
    
    print(f"\n🔴 HEALTHY CLASS (index {healthy_idx}):")
    healthy_row = cm[healthy_idx]
    print(f"   Total samples: {np.sum(healthy_row)}")
    print(f"   Correct predictions: {healthy_row[healthy_idx]}")
    print(f"   Misclassified as: ", end="")
    for i, count in enumerate(healthy_row):
        if i != healthy_idx and count > 0:
            print(f"{classes[i]}({count}) ", end="")
    print()
    
    print(f"\n🔴 SIGATOKA CLASS (index {sigatoka_idx}):")
    sigatoka_row = cm[sigatoka_idx]
    print(f"   Total samples: {np.sum(sigatoka_row)}")
    print(f"   Correct predictions: {sigatoka_row[sigatoka_idx]}")
    print(f"   Misclassified as: ", end="")
    for i, count in enumerate(sigatoka_row):
        if i != sigatoka_idx and count > 0:
            print(f"{classes[i]}({count}) ", end="")
    print()
    
    print(f"\n🔄 Cross-confusion:")
    print(f"   Healthy → Sigatoka: {cm[healthy_idx][sigatoka_idx]} samples")
    print(f"   Sigatoka → Healthy: {cm[sigatoka_idx][healthy_idx]} samples")
    

def print_recommendations():
    """
    Print actionable recommendations
    """
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS TO REACH 90% ACCURACY")
    print("=" * 80)
    
    with open("ablation_results.json", 'r') as f:
        ablation = json.load(f)
    
    print("\n1️⃣  FEATURE ENGINEERING (Priority: HIGH)")
    print("   Current: 81.67% accuracy, need +8.33%")
    print("   Focus: Healthy ↔ Sigatoka confusion (60-63% F1 each)")
    print("   ")
    print("   Actions:")
    print("   • Enhance lesion detection threshold tuning")
    print("     - Current: hue <= 35 & saturation >= 45")
    print("     - Test: More specific hue ranges for Sigatoka (10-30 vs 0-35)")
    print("   • Add disease progression features")
    print("     - Track lesion density gradients (center→edge)")
    print("     - Extract lesion connectivity patterns")
    print("   • Improve edge features")
    print("     - Edge features alone: 34% F1 (very weak)")
    print("     - Combine with lesion boundary analysis")
    
    print("\n2️⃣  DATA AUGMENTATION (Priority: HIGH)")
    print("   Current: 9 augmentations per sample (sigatoka gets extra noise)")
    print("   Problem: Healthy and Sigatoka visual patterns might be too similar")
    print("   ")
    print("   Actions:")
    print("   • Targeted augmentation for weak classes:")
    print("     - Healthy: Preserve perfect green (no lesions)")
    print("     - Sigatoka: Exaggerate lesion visibility")
    print("   • Increase sample diversity:")
    print("     - More rotation angles: ±12, ±20, ±30 degrees")
    print("     - Controlled saturation shifts for symptom clarity")
    
    print("\n3️⃣  MODEL TUNING (Priority: MEDIUM)")
    print("   Current SVM: kernel=rbf, C=1.0, class_weight='balanced'")
    print("   Already using balanced weights, but classes still confused")
    print("   ")
    print("   Actions:")
    print("   • Increase C parameter (1.0 → 5.0) for harder margins")
    print("   • Test kernel: polynomial (degree 3) for non-linear separation")
    print("   • Calibrate SVC decision scores with CalibratedClassifierCV")
    print("   • Consider class_weight='balanced_subsample'")
    
    print("\n4️⃣  FEATURE SELECTION (Priority: MEDIUM)")
    best_ablation = ablation["best_variant_name"]
    worst_groups = ["fft_only", "edge_features_only", "glcm_only"]
    
    print(f"   Best model: {best_ablation} (81.67% F1)")
    print(f"   Weak groups (all <35% F1): FFT, Edge Features, GLCM")
    print("   ")
    print("   Actions:")
    print("   • Keep current feature set (163 features)")
    print("   • BUT focus on improving lesion-specific features:")
    print("     - Increase lesion_features weight (1.2 → 1.5)")
    print("     - Increase color_ratios weight (1.3 → 1.6)")
    
    print("\n5️⃣  VALIDATION STRATEGY (Priority: MEDIUM)")
    print("   Current: 60 test samples (10 per class) - very small")
    print("   ")
    print("   Actions:")
    print("   • Use 5-fold cross-validation on full dataset")
    print("   • Monitor per-class metrics separately")
    print("   • Test on 15-20 samples per class if possible")
    
    print("\n" + "=" * 80)
    print("EXPECTED IMPACT")
    print("=" * 80)
    print("✓ Better lesion detection:     60% → 75% F1 (+3 points overall)")
    print("✓ Improved augmentation:       75% → 85% F1 (+2 points overall)")
    print("✓ SVM tuning + features:       85% → 90%+ F1 (+2-3 points overall)")
    print("─" * 80)
    print("✅ Total expected gain: 81.67% → 90%+ accuracy\n")


if __name__ == "__main__":
    os.chdir("model")
    
    try:
        analyze_feature_vectors()
    except Exception as e:
        print(f"⚠️  Could not analyze feature vectors: {e}")
    
    try:
        analyze_confusion_matrix()
    except Exception as e:
        print(f"⚠️  Could not analyze confusion matrix: {e}")
    
    try:
        print_recommendations()
    except Exception as e:
        print(f"⚠️  Error in recommendations: {e}")
