#!/usr/bin/env python
"""Retrain and promote the K-Means/SVM model using the project dataset."""

import os
import sys


PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dashboard.services.model import clear_model_cache, save_training_results
from model.train_model import train_production_model


def progress_callback(message, progress):
    print(f"[{progress * 100:5.1f}%] {message}", flush=True)


def main():
    result = train_production_model(
        dataset_path=os.path.join(PROJECT_ROOT, "data", "dataset"),
        out_dir=os.path.join(PROJECT_ROOT, "model"),
        progress_callback=progress_callback,
    )
    save_training_results(result)
    clear_model_cache()

    print("\nK-Means/SVM training complete.")
    print(f"Accuracy: {result['accuracy']:.2%}")
    print(f"Weighted F1: {result['f1_score']:.4f}")
    print(f"Features: {result['feature_count']}")
    print(f"Training corrections: {result['correction_count']}")
    print("Per-class F1:")
    for metrics in result["per_class_metrics"].values():
        print(f"  {metrics['class']:15s} {metrics['f1_score']:.4f}")


if __name__ == "__main__":
    main()
