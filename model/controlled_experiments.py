#!/usr/bin/env python
"""Run controlled, source-aware experiments without changing the production model."""

import json
import hashlib
import os
import random
import shutil
import sys
from datetime import datetime

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from features.hsv_features import (
    combine_feature_groups,
    extract_grouped_features,
    feature_weights_for_groups,
)
from features.scaling import FeatureWeightedScaler
from model.train_model import (
    ABLATION_CONFIGS,
    augment_image,
    collect_original_image_paths,
    compute_leaf_quality_metrics,
    detect_and_isolate_leaf,
    preprocess_image,
    segment_kmeans,
    split_original_samples,
)
from utils.dataset_classes import discover_dataset_classes, display_class_name


RANDOM_STATE = 42
BASELINE_GROUPS = ABLATION_CONFIGS["production_features"]
EXPERIMENT_DIR = os.path.join("model", "experiments")


def extract_features(image, use_kmeans):
    max_dimension = max(image.shape[:2])
    if max_dimension > 1024:
        scale = 1024 / max_dimension
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    isolated_leaf, leaf_detected, _ = detect_and_isolate_leaf(image)
    if not leaf_detected or isolated_leaf is None:
        return None

    quality = compute_leaf_quality_metrics(isolated_leaf)
    if quality["leaf_area_ratio"] < 0.04 or quality["blur_score"] < 8:
        return None

    preprocessed = preprocess_image(isolated_leaf)
    analyzed = segment_kmeans(preprocessed) if use_kmeans else preprocessed
    grouped = extract_grouped_features(analyzed)
    raw_grouped = extract_grouped_features(preprocessed)
    grouped["lesion_features_raw"] = raw_grouped["lesion_features"]
    grouped["lesion_geometry"] = raw_grouped["lesion_geometry"]
    return grouped


def build_records(paths, use_kmeans, augment_training):
    records = []
    for image_path, label, class_name in paths:
        image = cv2.imread(image_path)
        if image is None:
            continue
        images = augment_image(image, class_name) if augment_training else [image]
        for augmentation_index, augmented in enumerate(images):
            grouped = extract_features(augmented, use_kmeans)
            if grouped is not None:
                records.append({
                    "source": image_path,
                    "label": int(label),
                    "class_name": class_name,
                    "augmentation_index": augmentation_index,
                    "features": grouped,
                })
    return records


def matrix(records, groups):
    return np.asarray([
        combine_feature_groups(record["features"], groups)
        for record in records
    ], dtype=np.float32)


def metrics(y_true, predictions, class_names):
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, predictions, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
        "classification_report": classification_report(
            y_true,
            predictions,
            labels=list(range(len(class_names))),
            target_names=[display_class_name(name) for name in class_names],
            output_dict=True,
            zero_division=0,
        ),
    }


def evaluate_holdout(train_records, test_records, groups, class_names, svm_options):
    X_train = matrix(train_records, groups)
    X_test = matrix(test_records, groups)
    y_train = np.asarray([record["label"] for record in train_records])
    y_test = np.asarray([record["label"] for record in test_records])
    model = Pipeline([
        (
            "scaler",
            FeatureWeightedScaler(
                tuple(feature_weights_for_groups(train_records[0]["features"], groups))
            ),
        ),
        ("svm", SVC(random_state=RANDOM_STATE, **svm_options)),
    ])
    model.fit(X_train, y_train)
    return metrics(y_test, model.predict(X_test), class_names)


def source_cv(records, groups, class_names, svm_options, repeats=2):
    original_records = [record for record in records if record["augmentation_index"] == 0]
    X = matrix(original_records, groups)
    y = np.asarray([record["label"] for record in original_records])
    content_groups = []
    for record in original_records:
        with open(record["source"], "rb") as image_file:
            content_groups.append(hashlib.sha256(image_file.read()).hexdigest())
    scores = []
    for repeat in range(repeats):
        repeat_splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=RANDOM_STATE + repeat
        )
        for train_indices, test_indices in repeat_splitter.split(X, y, content_groups):
            model = Pipeline([
                (
                    "scaler",
                    FeatureWeightedScaler(
                        tuple(feature_weights_for_groups(
                            original_records[0]["features"], groups
                        ))
                    ),
                ),
                ("svm", SVC(random_state=RANDOM_STATE, **svm_options)),
            ])
            model.fit(X[train_indices], y[train_indices])
            fold_metrics = metrics(y[test_indices], model.predict(X[test_indices]), class_names)
            scores.append({
                "accuracy": fold_metrics["accuracy"],
                "macro_f1": fold_metrics["macro_f1"],
                "weighted_f1": fold_metrics["weighted_f1"],
            })
    return {
        "folds": len(scores),
        "accuracy_mean": float(np.mean([score["accuracy"] for score in scores])),
        "accuracy_std": float(np.std([score["accuracy"] for score in scores])),
        "macro_f1_mean": float(np.mean([score["macro_f1"] for score in scores])),
        "macro_f1_std": float(np.std([score["macro_f1"] for score in scores])),
        "scores": scores,
    }


def tune_svm(train_records, groups):
    original_records = [record for record in train_records if record["augmentation_index"] == 0]
    X = matrix(original_records, groups)
    y = np.asarray([record["label"] for record in original_records])
    content_groups = []
    for record in original_records:
        with open(record["source"], "rb") as image_file:
            content_groups.append(hashlib.sha256(image_file.read()).hexdigest())
    search = GridSearchCV(
        Pipeline([
            (
                "scaler",
                FeatureWeightedScaler(
                    tuple(feature_weights_for_groups(
                        original_records[0]["features"], groups
                    ))
                ),
            ),
            ("svm", SVC(random_state=RANDOM_STATE)),
        ]),
        {
            "svm__C": [1, 5, 10, 25, 50],
            "svm__gamma": ["scale", 0.001, 0.01, 0.05],
            "svm__kernel": ["rbf", "linear"],
            "svm__class_weight": [None, "balanced"],
        },
        scoring="f1_macro",
        cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y, groups=content_groups)
    return {
        "best_params": search.best_params_,
        "best_cv_macro_f1": float(search.best_score_),
    }


def weak_class_report(test_records, groups, class_names, svm_options):
    X_train = matrix(test_records["train"], groups)
    X_test = matrix(test_records["test"], groups)
    y_train = np.asarray([record["label"] for record in test_records["train"]])
    y_test = np.asarray([record["label"] for record in test_records["test"]])
    model = Pipeline([
        (
            "scaler",
            FeatureWeightedScaler(
                tuple(feature_weights_for_groups(
                    test_records["train"][0]["features"], groups
                ))
            ),
        ),
        ("svm", SVC(random_state=RANDOM_STATE, **svm_options)),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    confusion = confusion_matrix(y_test, predictions, labels=list(range(len(class_names))))
    weak_indices = [class_names.index(name) for name in ("healthy", "sigatoka")]
    return {
        "weak_classes": {
            class_names[index]: {
                "correct": int(confusion[index, index]),
                "support": int(confusion[index].sum()),
                "predicted_as": {
                    class_names[target]: int(confusion[index, target])
                    for target in range(len(class_names))
                    if target != index and confusion[index, target] > 0
                },
            }
            for index in weak_indices
        },
        "holdout_metrics": metrics(y_test, predictions, class_names),
    }


def archive_current_results():
    archive_path = os.path.join(EXPERIMENT_DIR, "archive", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(archive_path, exist_ok=True)
    archived = []
    for filename in ("latest_training_result.json", "ablation_results.json"):
        source = os.path.join("model", filename)
        if os.path.exists(source):
            destination = os.path.join(archive_path, filename)
            shutil.copy2(source, destination)
            archived.append(destination)
    return archived


def main():
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    os.makedirs(EXPERIMENT_DIR, exist_ok=True)
    archived = archive_current_results()
    dataset_path = "data/dataset"
    class_names = discover_dataset_classes(dataset_path)
    samples = collect_original_image_paths(dataset_path, random_state=RANDOM_STATE)
    train_samples, test_samples = split_original_samples(samples, RANDOM_STATE)

    print("Building source-aware feature banks...")
    results = {
        "random_state": RANDOM_STATE,
        "class_names": class_names,
        "original_train_count": len(train_samples),
        "original_test_count": len(test_samples),
        "archived_results": archived,
        "baseline_groups": BASELINE_GROUPS,
        "segmentation_comparison": {},
        "class_weight_comparison": {},
        "feature_selection": {},
    }

    banks = {}
    for mode_name, use_kmeans in (("kmeans", True), ("no_segmentation", False)):
        print(f"  Extracting {mode_name}...")
        banks[mode_name] = {
            "train": build_records(train_samples, use_kmeans, augment_training=False),
            "test": build_records(test_samples, use_kmeans, augment_training=False),
        }
        baseline_options = {"kernel": "rbf", "C": 10.0, "gamma": 0.01, "class_weight": "balanced"}
        results["segmentation_comparison"][mode_name] = {
            "train_records": len(banks[mode_name]["train"]),
            "test_records": len(banks[mode_name]["test"]),
            "holdout": evaluate_holdout(
                banks[mode_name]["train"], banks[mode_name]["test"], BASELINE_GROUPS, class_names, baseline_options
            ),
            "source_cv": source_cv(            banks[mode_name]["train"], BASELINE_GROUPS, class_names, baseline_options),
        }

    selected_mode = max(
        results["segmentation_comparison"],
        key=lambda name: results["segmentation_comparison"][name]["source_cv"]["macro_f1_mean"],
    )
    selected_bank = banks[selected_mode]
    baseline_options = {"kernel": "rbf", "C": 10.0, "gamma": 0.01, "class_weight": "balanced"}

    for class_weight in (None, "balanced"):
        options = dict(baseline_options)
        options["class_weight"] = class_weight
        results["class_weight_comparison"][str(class_weight)] = source_cv(
            selected_bank["train"], BASELINE_GROUPS, class_names, options
        )

    print("Tuning SVM on original training images...")
    results["svm_tuning"] = tune_svm(selected_bank["train"], BASELINE_GROUPS)
    best_params = results["svm_tuning"]["best_params"]
    best_options = {
        key.replace("svm__", ""): value
        for key, value in best_params.items()
    }
    candidate_groups = {
        name: groups
        for name, groups in ABLATION_CONFIGS.items()
        if name != "svm_production_features"
    }
    candidate_groups["baseline_production"] = BASELINE_GROUPS
    for name, groups in candidate_groups.items():
        results["feature_selection"][name] = {
            "feature_count": int(matrix(selected_bank["train"], groups).shape[1]),
            "source_cv": source_cv(
                selected_bank["train"], groups, class_names, best_options
            ),
        }

    selected_features = max(
        results["feature_selection"],
        key=lambda name: results["feature_selection"][name]["source_cv"]["macro_f1_mean"],
    )
    selected_groups = candidate_groups[selected_features]
    results["selected_feature_config"] = selected_features
    results["selected_holdout"] = evaluate_holdout(
        selected_bank["train"],
        selected_bank["test"],
        selected_groups,
        class_names,
        best_options,
    )
    results["weak_class_inspection"] = weak_class_report(
        {"train": selected_bank["train"], "test": selected_bank["test"]},
        selected_groups,
        class_names,
        best_options,
    )

    output_path = os.path.join(EXPERIMENT_DIR, "controlled_experiment_results.json")
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=2)
    print(f"Results saved to {output_path}")
    print(json.dumps({
        "selected_segmentation": selected_mode,
        "selected_feature_config": selected_features,
        "tuned_parameters": best_params,
        "selected_holdout_accuracy": results["selected_holdout"]["accuracy"],
        "selected_holdout_macro_f1": results["selected_holdout"]["macro_f1"],
    }, indent=2))


if __name__ == "__main__":
    main()