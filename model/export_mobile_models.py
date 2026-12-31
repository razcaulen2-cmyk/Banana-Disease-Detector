"""Export the trained two-stage classifier as portable ONNX mobile assets."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType

from features.hsv_features import SVM_PRODUCTION_GROUPS, feature_weights_for_groups
from utils.dataset_classes import discover_dataset_classes


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "model"
DEFAULT_ASSET_DIR = PROJECT_ROOT / "mobile_app" / "assets" / "models"
STAGE_FILES = {
    "healthy_gate": ("healthy_gate_model.pkl", "healthy_gate_scaler.pkl"),
    "disease": ("disease_classifier_model.pkl", "disease_classifier_scaler.pkl"),
}


def _read_stage(model_dir: Path, model_name: str, scaler_name: str):
    model_path = model_dir / model_name
    scaler_path = model_dir / scaler_name
    if not model_path.is_file() or not scaler_path.is_file():
        raise FileNotFoundError(
            f"Required trained mobile model files are missing: "
            f"{model_path.name}, {scaler_path.name}. Train the production model first."
        )

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_count = getattr(scaler, "n_features_in_", None)
    if feature_count != len(feature_weights_for_groups(
        {name: [0.0] * size for name, size in _feature_group_sizes().items()},
        SVM_PRODUCTION_GROUPS,
    )):
        raise ValueError(
            f"{scaler_name} expects {feature_count} features, but the mobile "
            "feature contract has a different length."
        )
    if getattr(model, "n_features_in_", None) != feature_count:
        raise ValueError(f"{model_name} and {scaler_name} feature counts differ.")
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise TypeError(f"{model_name} must provide calibrated class probabilities.")
    return model, scaler


def _feature_group_sizes():
    return {
        "raw__hsv_stats": 6,
        "raw__hsv_hist": 48,
        "raw__lab_stats": 12,
        "raw__lesion_features": 10,
        "raw__lesion_features_raw": 10,
        "raw__lesion_geometry": 8,
        "raw__glcm": 6,
        "raw__color_moments": 12,
        "raw__vegetation_indices": 14,
        "raw__enhanced_glcm": 12,
        "raw__lesion_morphology": 8,
        "kmeans__hsv_stats": 6,
        "kmeans__hsv_hist": 48,
        "kmeans__lab_stats": 12,
        "kmeans__lesion_features": 10,
        "kmeans__lesion_features_raw": 10,
        "kmeans__lesion_geometry": 8,
        "kmeans__glcm": 6,
        "kmeans__color_moments": 12,
        "kmeans__vegetation_indices": 14,
        "kmeans__enhanced_glcm": 12,
        "kmeans__color_ratios": 12,
    }


def _export_stage(model, scaler, sample_features: np.ndarray):
    options = {id(model): {"zipmap": False}}
    graph = to_onnx(
        model,
        initial_types=[
            ("features", FloatTensorType([None, int(scaler.n_features_in_)]))
        ],
        options=options,
        target_opset=17,
    )
    scaled_features = np.asarray(scaler.transform(sample_features), dtype=np.float32)
    session = ort.InferenceSession(
        graph.SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    outputs = session.run(None, {session.get_inputs()[0].name: scaled_features})
    output_metadata = session.get_outputs()
    probability_index = next(
        (
            index
            for index, metadata in enumerate(output_metadata)
            if len(metadata.shape) == 2
            and metadata.shape[-1] == len(model.classes_)
        ),
        None,
    )
    label_index = next(
        (
            index
            for index, metadata in enumerate(output_metadata)
            if len(metadata.shape) == 1 and metadata.type == "tensor(int64)"
        ),
        None,
    )
    if probability_index is None or label_index is None:
        raise RuntimeError("Could not identify the ONNX class-probability output.")

    expected = np.asarray(model.predict_proba(scaled_features), dtype=np.float64)
    expected_labels = np.asarray(model.predict(scaled_features), dtype=np.int64)
    actual = np.asarray(outputs[probability_index], dtype=np.float64)
    actual_labels = np.asarray(outputs[label_index], dtype=np.int64)
    if not np.allclose(actual, expected, rtol=2e-4, atol=2e-5):
        maximum_error = float(np.max(np.abs(actual - expected)))
        raise RuntimeError(
            f"ONNX probabilities differ from scikit-learn "
            f"(maximum absolute error {maximum_error:.6g})."
        )
    if not np.array_equal(actual_labels, expected_labels):
        raise RuntimeError("ONNX class labels differ from scikit-learn.")
    if not np.allclose(actual.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("ONNX class probabilities do not sum to one.")
    return (
        graph,
        actual,
        actual_labels,
        output_metadata[label_index].name,
        output_metadata[probability_index].name,
    )


def export_mobile_models(
    model_dir: str | os.PathLike[str] = DEFAULT_MODEL_DIR,
    asset_dir: str | os.PathLike[str] = DEFAULT_ASSET_DIR,
) -> dict:
    """Export and verify both production stages before writing mobile assets."""
    model_dir = Path(model_dir).resolve()
    asset_dir = Path(asset_dir).resolve()
    dataset_dir = PROJECT_ROOT / "data" / "dataset"
    class_names = discover_dataset_classes(str(dataset_dir))
    if len(class_names) != 6 or len(set(class_names)) != 6:
        raise ValueError(
            f"Expected six uniquely named dataset classes; found {class_names!r}."
        )

    feature_count = sum(_feature_group_sizes()[group] for group in SVM_PRODUCTION_GROUPS)
    if feature_count != 296:
        raise RuntimeError(f"Mobile feature contract is {feature_count}, expected 296.")
    sample_features = np.random.default_rng(42).normal(
        size=(4, feature_count)
    ).astype(np.float32)

    exported = {}
    scalers = {}
    for stage, (model_file, scaler_file) in STAGE_FILES.items():
        model, scaler = _read_stage(model_dir, model_file, scaler_file)
        graph, probabilities, labels, label_output, probability_output = _export_stage(
            model,
            scaler,
            sample_features,
        )
        expected_classes = np.asarray(model.classes_, dtype=np.int64).tolist()
        exported[stage] = {
            "graph": graph.SerializeToString(),
            "classes": expected_classes,
            "probability_sums": probabilities.sum(axis=1).tolist(),
            "sample_labels": labels.tolist(),
            "label_output": label_output,
            "probability_output": probability_output,
        }
        scalers[stage] = {
            "mean": np.asarray(scaler.mean_, dtype=np.float64).tolist(),
            "scale": np.asarray(scaler.scale_, dtype=np.float64).tolist(),
            "weights": np.asarray(scaler.feature_weights, dtype=np.float64).tolist(),
        }

    if exported["healthy_gate"]["classes"] != [0, 1]:
        raise ValueError("The healthy gate must use [disease, healthy] class indices.")
    if exported["disease"]["classes"] != [index for index in range(6) if index != 1]:
        raise ValueError("The disease stage must contain every non-healthy class.")

    manifest = {
        "schema_version": 1,
        "feature_count": feature_count,
        "feature_groups": SVM_PRODUCTION_GROUPS,
        "class_names": class_names,
        "healthy_class_index": class_names.index("healthy"),
        "preprocessing": {
            "input_color": "BGR",
            "leaf_crop": "largest qualifying banana-leaf contour",
            "resize": [256, 256],
            "clahe_clip_limit": 2.0,
            "clahe_grid": [8, 8],
            "kmeans_clusters": 4,
            "kmeans_attempts": 5,
            "kmeans_max_iterations": 30,
            "kmeans_epsilon": 1.0,
        },
        "stages": {
            stage: {
                "model": f"{stage}.onnx",
                "scaler": f"{stage}_scaler.json",
                "classes": item["classes"],
                "label_output": item["label_output"],
                "probability_output": item["probability_output"],
            }
            for stage, item in exported.items()
        },
    }

    asset_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=asset_dir) as temporary_dir:
        temporary = Path(temporary_dir)
        for stage, item in exported.items():
            (temporary / f"{stage}.onnx").write_bytes(item["graph"])
            (temporary / f"{stage}_scaler.json").write_text(
                json.dumps(scalers[stage], separators=(",", ":")),
                encoding="utf-8",
            )
        manifest["model_sha256"] = {
            stage: hashlib.sha256(item["graph"]).hexdigest()
            for stage, item in exported.items()
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        for filename in (
            "healthy_gate.onnx",
            "healthy_gate_scaler.json",
            "disease.onnx",
            "disease_scaler.json",
            "manifest.json",
        ):
            os.replace(temporary / filename, asset_dir / filename)

    return manifest


if __name__ == "__main__":
    result = export_mobile_models()
    print(
        f"Exported verified two-stage ONNX assets "
        f"({result['feature_count']} features, {len(result['class_names'])} classes) "
        f"to {DEFAULT_ASSET_DIR}"
    )
