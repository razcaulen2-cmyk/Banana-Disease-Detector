#!/usr/bin/env python
"""Nested, source-grouped comparison of K-means, Quickshift, and raw features."""

import hashlib
import itertools
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from skimage.segmentation import quickshift

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from features.hsv_features import (
    KMEANS_PRODUCTION_GROUPS,
    RAW_PRODUCTION_GROUPS,
    combine_feature_groups,
    extract_grouped_features,
    feature_weights_for_groups,
)
from features.scaling import FeatureWeightedScaler
from model.train_model import (
    collect_original_image_paths,
    compute_leaf_quality_metrics,
    detect_and_isolate_leaf,
    preprocess_image,
    segment_kmeans,
)
from utils.dataset_classes import display_class_name, discover_dataset_classes


DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "dataset")
RESULT_PATH = os.path.join(
    PROJECT_ROOT,
    "model",
    "experiments",
    "segmentation_replacement_results.json",
)
RANDOM_STATE = 42
OUTER_FOLDS = 5
OUTER_REPEATS = 2
INNER_FOLDS = 3
SVM_PARAMETER_GRID = {
    "C": [1, 10],
    "gamma": ["scale", 0.01],
    "class_weight": [None, "balanced"],
}
QUICKSHIFT_CONFIGS = {
    "ratio_0p5_kernel3_dist6": {
        "ratio": 0.5,
        "kernel_size": 3,
        "max_dist": 6,
    },
    "ratio_0p5_kernel5_dist10": {
        "ratio": 0.5,
        "kernel_size": 5,
        "max_dist": 10,
    },
    "ratio_1_kernel3_dist10": {
        "ratio": 1.0,
        "kernel_size": 3,
        "max_dist": 10,
    },
}
RAW_ONLY_GROUPS = [f"raw__{group}" for group in RAW_PRODUCTION_GROUPS]
DUAL_VIEW_GROUPS = (
    RAW_ONLY_GROUPS
    + [f"kmeans__{group}" for group in KMEANS_PRODUCTION_GROUPS]
)


def _quantize_regions(image, labels):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    foreground = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) > 8
    output = lab.copy()
    region_ids, inverse = np.unique(labels[foreground], return_inverse=True)
    if not len(region_ids):
        return image.copy()

    counts = np.bincount(inverse)
    for channel in range(3):
        sums = np.bincount(
            inverse,
            weights=lab[:, :, channel][foreground].astype(np.float64),
        )
        means = np.clip(np.rint(sums / counts), 0, 255).astype(np.uint8)
        output[:, :, channel][foreground] = means[inverse]
    return cv2.cvtColor(output, cv2.COLOR_LAB2BGR)


def segment_quickshift(image, parameters=None):
    """Create a color-quantized view from Quickshift's spatial superpixels."""
    if parameters is None:
        parameters = QUICKSHIFT_CONFIGS["ratio_0p5_kernel3_dist6"]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 255.0
    labels = quickshift(
        normalized,
        convert2lab=True,
        rng=RANDOM_STATE,
        **parameters,
    )
    return _quantize_regions(image, labels)


def _feature_views(preprocessed, raw_features, variant, quickshift_parameters=None):
    if variant == "raw_only":
        return {
            f"raw__{group}": raw_features[group]
            for group in RAW_PRODUCTION_GROUPS
        }

    if variant == "raw_plus_kmeans":
        analyzed = segment_kmeans(preprocessed)
    elif variant == "raw_plus_quickshift":
        analyzed = segment_quickshift(preprocessed, quickshift_parameters)
    else:
        raise ValueError(f"Unknown experiment variant: {variant}")

    analyzed_features = extract_grouped_features(analyzed)
    analyzed_features["lesion_features_raw"] = raw_features["lesion_features"]
    analyzed_features["lesion_geometry"] = raw_features["lesion_geometry"]
    views = {
        f"raw__{group}": raw_features[group]
        for group in RAW_PRODUCTION_GROUPS
    }
    views.update({
        f"kmeans__{group}": analyzed_features[group]
        for group in KMEANS_PRODUCTION_GROUPS
    })
    return views


def _collect_records(dataset_path):
    class_names = discover_dataset_classes(dataset_path)
    samples = collect_original_image_paths(
        dataset_path,
        random_state=RANDOM_STATE,
        logger=print,
    )
    records = []
    skipped = 0

    for index, (image_path, label, class_name) in enumerate(samples, start=1):
        image = cv2.imread(image_path)
        if image is None:
            skipped += 1
            continue

        max_dimension = max(image.shape[:2])
        if max_dimension > 1024:
            scale = 1024.0 / max_dimension
            image = cv2.resize(
                image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA,
            )

        isolated_leaf, detected, _ = detect_and_isolate_leaf(image)
        if not detected or isolated_leaf is None:
            skipped += 1
            continue

        quality = compute_leaf_quality_metrics(isolated_leaf)
        if quality["leaf_area_ratio"] < 0.04 or quality["blur_score"] < 8:
            skipped += 1
            continue

        preprocessed = preprocess_image(isolated_leaf)
        raw_features = extract_grouped_features(preprocessed)
        records.append({
            "source": image_path,
            "label": int(label),
            "class_name": class_name,
            "preprocessed": preprocessed,
            "raw_features": raw_features,
        })
        if index % 50 == 0:
            print(f"Prepared {index}/{len(samples)} source images.", flush=True)

    if skipped:
        print(f"Skipped {skipped} images during image loading or quality checks.")
    if not records:
        raise ValueError("No usable source images were found in the dataset.")
    return class_names, records


def _make_variant_records(records, variant, quickshift_parameters=None):
    return [
        {
            "source": record["source"],
            "label": record["label"],
            "features": _feature_views(
                record["preprocessed"],
                record["raw_features"],
                variant,
                quickshift_parameters,
            ),
        }
        for record in records
    ]


def _evaluate_variant(candidate_matrices, groups, class_names, y, content_groups):
    first_candidate = next(iter(candidate_matrices.values()))
    feature_weights = tuple(
        feature_weights_for_groups(first_candidate["feature_template"], groups)
    )
    fold_results = []
    all_true = []
    all_predictions = []
    svm_parameter_values = list(itertools.product(
        SVM_PARAMETER_GRID["C"],
        SVM_PARAMETER_GRID["gamma"],
        SVM_PARAMETER_GRID["class_weight"],
    ))

    for repeat in range(OUTER_REPEATS):
        X = first_candidate["X"]
        outer_splitter = StratifiedGroupKFold(
            n_splits=OUTER_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE + repeat,
        )
        for fold, (train_indices, test_indices) in enumerate(
            outer_splitter.split(X, y, content_groups),
            start=1,
        ):
            X_train = X[train_indices]
            y_train, y_test = y[train_indices], y[test_indices]
            train_groups = np.asarray(content_groups, dtype=object)[train_indices]
            inner_splitter = StratifiedGroupKFold(
                n_splits=INNER_FOLDS,
                shuffle=True,
                random_state=RANDOM_STATE + repeat * OUTER_FOLDS + fold,
            )
            inner_splits = list(
                inner_splitter.split(X_train, y_train, train_groups)
            )
            best_score = -1.0
            best_candidate = None
            best_svm_parameters = None

            for candidate_name, candidate in candidate_matrices.items():
                candidate_X = candidate["X"]
                for C, gamma, class_weight in svm_parameter_values:
                    inner_scores = []
                    for inner_train, inner_validation in inner_splits:
                        model = Pipeline([
                            ("scaler", FeatureWeightedScaler(feature_weights)),
                            ("svm", SVC(
                                kernel="rbf",
                                C=C,
                                gamma=gamma,
                                class_weight=class_weight,
                                random_state=RANDOM_STATE,
                            )),
                        ])
                        model.fit(candidate_X[train_indices][inner_train], y_train[inner_train])
                        inner_predictions = model.predict(
                            candidate_X[train_indices][inner_validation]
                        )
                        inner_scores.append(f1_score(
                            y_train[inner_validation],
                            inner_predictions,
                            average="macro",
                            zero_division=0,
                        ))

                    mean_inner_score = float(np.mean(inner_scores))
                    if mean_inner_score > best_score:
                        best_score = mean_inner_score
                        best_candidate = candidate_name
                        best_svm_parameters = {
                            "C": C,
                            "gamma": gamma,
                            "class_weight": class_weight,
                        }

            if best_candidate is None or best_svm_parameters is None:
                raise RuntimeError("Nested model selection did not produce a candidate.")

            selected = candidate_matrices[best_candidate]
            model = Pipeline([
                ("scaler", FeatureWeightedScaler(feature_weights)),
                ("svm", SVC(
                    kernel="rbf",
                    random_state=RANDOM_STATE,
                    **best_svm_parameters,
                )),
            ])
            model.fit(selected["X"][train_indices], y_train)
            predictions = model.predict(selected["X"][test_indices])

            all_true.extend(y_test.tolist())
            all_predictions.extend(predictions.tolist())
            fold_results.append({
                "repeat": repeat + 1,
                "fold": fold,
                "accuracy": float(accuracy_score(y_test, predictions)),
                "macro_f1": float(f1_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0,
                )),
                "weighted_f1": float(f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )),
                "best_params": {
                    "feature_configuration": best_candidate,
                    **best_svm_parameters,
                },
                "inner_best_macro_f1": best_score,
            })
            print(
                f"  repeat {repeat + 1}/{OUTER_REPEATS}, "
                f"fold {fold}/{OUTER_FOLDS}: "
                f"macro-F1={fold_results[-1]['macro_f1']:.3f}",
                flush=True,
            )

    target_names = [display_class_name(name) for name in class_names]
    report = classification_report(
        all_true,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    confusion = confusion_matrix(
        all_true,
        all_predictions,
        labels=list(range(len(class_names))),
    )

    summary = {}
    for metric in ("accuracy", "macro_f1", "weighted_f1"):
        values = [fold[metric] for fold in fold_results]
        summary[f"{metric}_mean"] = float(np.mean(values))
        summary[f"{metric}_std"] = float(np.std(values))
    summary.update({
        "feature_count": int(first_candidate["X"].shape[1]),
        "fold_count": len(fold_results),
        "per_class_metrics": {
            name: {
                key: float(value)
                for key, value in report[name].items()
                if key in ("precision", "recall", "f1-score", "support")
            }
            for name in target_names
        },
        "repeated_oof_confusion_matrix": confusion.tolist(),
        "folds": fold_results,
    })
    return summary


def run_experiment(dataset_path=DATASET_PATH, result_path=RESULT_PATH):
    class_names, source_records = _collect_records(dataset_path)
    class_counts = dict(sorted(Counter(
        record["class_name"] for record in source_records
    ).items()))
    experiment_specs = {
        "raw_only": (
            RAW_ONLY_GROUPS,
            [("raw_only", "raw_only", None)],
        ),
        "raw_plus_kmeans": (
            DUAL_VIEW_GROUPS,
            [("raw_plus_kmeans", "raw_plus_kmeans", None)],
        ),
        "raw_plus_quickshift": (
            DUAL_VIEW_GROUPS,
            [
                (name, "raw_plus_quickshift", parameters)
                for name, parameters in QUICKSHIFT_CONFIGS.items()
            ],
        ),
    }
    content_groups = []
    for record in source_records:
        with open(record["source"], "rb") as image_file:
            content_groups.append(hashlib.sha256(image_file.read()).hexdigest())

    results = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": os.path.relpath(dataset_path, PROJECT_ROOT),
        "source_image_count": len(source_records),
        "class_counts": class_counts,
        "class_names": class_names,
        "split_protocol": {
            "outer": f"{OUTER_REPEATS} repeats of stratified {OUTER_FOLDS}-fold group CV",
            "inner": f"{INNER_FOLDS}-fold stratified group CV for SVM tuning",
            "grouping": "SHA-256 of original file bytes; exact duplicates stay together",
            "augmentations": "not used",
            "final_independent_test_set": False,
        },
        "svm_parameter_grid": SVM_PARAMETER_GRID,
        "quickshift_parameter_candidates": QUICKSHIFT_CONFIGS,
        "variants": {},
        "limitations": [
            "No collection, plant, or camera identifiers are available; exact-file grouping cannot prevent same-source leakage.",
            "The repeated outer folds are model-selection evidence, not a final independent test set.",
            "Evaluation uses a single-stage SVM to isolate the feature representation; production uses staged inference.",
            "Quickshift and SVM parameters are selected only within each outer training fold; the Quickshift search grid is deliberately small.",
        ],
    }

    for variant, (groups, configurations) in experiment_specs.items():
        print(f"Building {variant} features and running nested CV...", flush=True)
        candidate_matrices = {}
        for candidate_name, feature_variant, parameters in configurations:
            variant_records = _make_variant_records(
                source_records,
                feature_variant,
                parameters,
            )
            candidate_matrices[candidate_name] = {
                "X": np.asarray(
                    [
                        combine_feature_groups(record["features"], groups)
                        for record in variant_records
                    ],
                    dtype=np.float32,
                ),
                "feature_template": variant_records[0]["features"],
            }
        results["variants"][variant] = _evaluate_variant(
            candidate_matrices,
            groups,
            class_names,
            np.asarray([record["label"] for record in source_records], dtype=np.int64),
            content_groups,
        )
        result = results["variants"][variant]
        print(
            f"{variant}: macro-F1={result['macro_f1_mean']:.4f}"
            f" +/- {result['macro_f1_std']:.4f}, "
            f"accuracy={result['accuracy_mean']:.4f}"
            f" +/- {result['accuracy_std']:.4f}",
            flush=True,
        )

    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, "w", encoding="utf-8") as result_file:
        json.dump(results, result_file, indent=2)
    print(f"Experiment results saved to {result_path}")
    return results


if __name__ == "__main__":
    run_experiment()
