#!/usr/bin/env python
"""Test the lesion morphology feature extraction"""

import sys
import os
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
from features.hsv_features import extract_lesion_morphology, extract_grouped_features

# Test with a simple image
test_img_path = "data/dataset/healthy/h1.jpg"

if os.path.exists(test_img_path):
    print("Testing lesion morphology feature extraction...")
    img = cv2.imread(test_img_path)
    
    if img is not None:
        print(f"✓ Image loaded: {test_img_path}")
        print(f"  Shape: {img.shape}")
        
        # Test morphology feature directly
        morph_features = extract_lesion_morphology(img)
        print(f"\n✓ Morphology features extracted: {len(morph_features)} values")
        print(f"  Values: {morph_features}")
        
        # Test grouped features
        grouped = extract_grouped_features(img)
        print(f"\n✓ Grouped features extracted:")
        for group_name, values in grouped.items():
            if isinstance(values, list):
                print(f"  {group_name}: {len(values)} values")
            else:
                print(f"  {group_name}: unknown format")
        
        # Check that morphology is in there
        if "lesion_morphology" in grouped:
            print(f"\n✓ lesion_morphology is in grouped features: {len(grouped['lesion_morphology'])} values")
            print(f"  Sample values: {grouped['lesion_morphology']}")
        else:
            print("\n✗ ERROR: lesion_morphology NOT in grouped features!")
    else:
        print(f"✗ Could not load image: {test_img_path}")
else:
    print(f"✗ Test image not found: {test_img_path}")
