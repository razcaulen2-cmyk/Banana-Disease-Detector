import tempfile
import unittest
from pathlib import Path

import cv2
import joblib
import numpy as np
import onnxruntime as ort

from features.hsv_features import SVM_PRODUCTION_GROUPS, combine_feature_groups
from model.export_mobile_models import (
    DEFAULT_MODEL_DIR,
    STAGE_FILES,
    export_mobile_models,
)
from model.train_model import process_image_to_grouped_features
from utils.dataset_classes import discover_dataset_classes


PROJECT_ROOT = Path(__file__).resolve().parent


class MobileModelExportTests(unittest.TestCase):
    def test_exported_models_match_production_stage_probabilities_on_real_images(self):
        dataset_path = PROJECT_ROOT / "data" / "dataset"
        class_names = discover_dataset_classes(str(dataset_path))
        feature_rows = []
        for class_name in class_names:
            class_dir = dataset_path / class_name
            candidates = sorted(
                (path for path in class_dir.iterdir() if path.is_file()),
                key=lambda path: path.stat().st_size,
            )
            for path in candidates:
                image = cv2.imread(str(path))
                if image is None:
                    continue
                _, _, grouped = process_image_to_grouped_features(image)
                if grouped is not None:
                    feature_rows.append(
                        combine_feature_groups(grouped, SVM_PRODUCTION_GROUPS)
                    )
                    break
            else:
                self.fail(f"No usable mobile parity image found for {class_name}.")

        features = np.asarray(feature_rows, dtype=np.float32)
        self.assertEqual(features.shape, (6, 296))

        with tempfile.TemporaryDirectory() as output_dir:
            export_mobile_models(DEFAULT_MODEL_DIR, output_dir)
            for stage, (model_file, scaler_file) in STAGE_FILES.items():
                model = joblib.load(DEFAULT_MODEL_DIR / model_file)
                scaler = joblib.load(DEFAULT_MODEL_DIR / scaler_file)
                expected_features = scaler.transform(features).astype(np.float32)
                expected_probabilities = model.predict_proba(expected_features)
                expected_labels = model.predict(expected_features)
                session = ort.InferenceSession(
                    str(Path(output_dir) / f"{stage}.onnx"),
                    providers=["CPUExecutionProvider"],
                )
                actual_probabilities = session.run(
                    None,
                    {
                        session.get_inputs()[0].name: expected_features,
                    },
                )
                probability_output = next(
                    output
                    for output in actual_probabilities
                    if output.ndim == 2 and output.shape[1] == len(model.classes_)
                )
                label_output = next(
                    output
                    for output in actual_probabilities
                    if output.ndim == 1 and output.dtype == np.int64
                )
                np.testing.assert_allclose(
                    probability_output,
                    expected_probabilities,
                    rtol=2e-4,
                    atol=2e-5,
                )
                np.testing.assert_array_equal(label_output, expected_labels)


if __name__ == "__main__":
    unittest.main()
