import hashlib
import os
import tempfile
import unittest
import warnings
from unittest.mock import patch

import cv2
import numpy as np

from features.hsv_features import (
    SVM_PRODUCTION_GROUPS,
    combine_feature_groups,
    extract_svm_feature_groups,
    feature_weights_for_groups,
)
from features.scaling import FeatureWeightedScaler
from model.inference import predict_with_stage_models
from model.train_model import (
    build_split_feature_banks,
    collect_correction_image_paths,
    process_image_to_grouped_features,
    split_original_samples,
    train_single_variant,
)
from preprocessing.image_preprocessing import detect_and_isolate_leaf, preprocess_image
from preprocessing.segmentation import segment_kmeans
from settings import get_database_config, get_flask_secret_key


def _content_hash(path):
    with open(path, "rb") as image_file:
        return hashlib.sha256(image_file.read()).hexdigest()


class ModelPipelineTests(unittest.TestCase):
    def test_svc_probability_calibration_does_not_use_deprecated_option(self):
        samples = np.arange(24, dtype=np.float32).reshape(12, 2)
        labels = np.asarray([0] * 6 + [1] * 6)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            train_single_variant(
                samples[:10],
                samples[10:],
                labels[:10],
                labels[10:],
                ["cordana", "healthy"],
            )
        self.assertFalse(
            [
                warning for warning in caught
                if issubclass(warning.category, FutureWarning)
            ]
        )

    def test_database_password_must_come_from_environment(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "BANANA_DB_PASSWORD"):
                get_database_config()

    def test_production_secret_key_must_be_configured(self):
        with patch.dict(os.environ, {"BANANA_ENV": "production"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "BANANA_SECRET_KEY"):
                get_flask_secret_key()

    def test_feature_group_weights_are_applied_after_standardization(self):
        samples = np.asarray([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        scaler = FeatureWeightedScaler((2.0, 0.5))
        transformed = scaler.fit_transform(samples)
        standard_scaled = (samples - samples.mean(axis=0)) / samples.std(axis=0)

        np.testing.assert_allclose(
            transformed,
            standard_scaled * np.asarray([2.0, 0.5]),
        )
        self.assertEqual(
            feature_weights_for_groups(
                {
                    "raw__hsv_hist": [0.0] * 2,
                    "kmeans__hsv_hist": [0.0],
                },
                ["raw__hsv_hist", "kmeans__hsv_hist"],
            ).tolist(),
            [1.3, 1.3, 1.3],
        )

    def test_stage_probabilities_drive_the_final_prediction(self):
        class FixedScaler:
            def transform(self, features):
                return features

        class FixedModel:
            def __init__(self, classes, probabilities, prediction):
                self.classes_ = np.asarray(classes)
                self.probabilities = np.asarray([probabilities], dtype=np.float64)
                self.prediction = prediction

            def predict_proba(self, features):
                return self.probabilities

            def predict(self, features):
                return np.asarray([self.prediction])

        stage_models = {
            "healthy_gate_model": FixedModel([0, 1], [0.75, 0.25], 0),
            "healthy_gate_scaler": FixedScaler(),
            "disease_model": FixedModel(
                [0, 2, 3, 4, 5],
                [0.05, 0.70, 0.05, 0.10, 0.10],
                2,
            ),
            "disease_scaler": FixedScaler(),
        }
        fallback_model = FixedModel(
            range(6),
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            1,
        )

        result = predict_with_stage_models(
            np.asarray([[1.0]]),
            ["cordana", "healthy", "moko", "panama", "pestalotiopsis", "sigatoka"],
            fallback_model,
            FixedScaler(),
            stage_models,
        )

        self.assertEqual(result["label"], "Moko")
        self.assertAlmostEqual(result["confidence"], 52.5)
        self.assertAlmostEqual(sum(probability for _, probability in result["top_probs"]), 100.0)

    def test_training_and_inference_build_the_same_production_features(self):
        image_path = os.path.join("data", "dataset", "healthy", "h1.jpg")
        image = cv2.imread(image_path)
        self.assertIsNotNone(image)

        _, _, training_features = process_image_to_grouped_features(image)
        self.assertIsNotNone(training_features)

        isolated_leaf, detected, _ = detect_and_isolate_leaf(image)
        self.assertTrue(detected)
        preprocessed = preprocess_image(isolated_leaf)
        inference_features = extract_svm_feature_groups(
            preprocessed,
            segment_kmeans(preprocessed),
        )

        np.testing.assert_array_equal(
            combine_feature_groups(training_features, SVM_PRODUCTION_GROUPS),
            combine_feature_groups(inference_features, SVM_PRODUCTION_GROUPS),
        )
        self.assertEqual(
            len(combine_feature_groups(training_features, SVM_PRODUCTION_GROUPS)),
            296,
        )

    def test_duplicate_images_are_kept_in_the_same_split(self):
        with tempfile.TemporaryDirectory() as dataset_dir:
            samples = []
            for label in range(2):
                for sample_index in range(5):
                    image_bytes = f"class-{label}-sample-{sample_index}".encode()
                    copies = 2 if label == 0 and sample_index == 0 else 1
                    for copy_index in range(copies):
                        image_path = os.path.join(
                            dataset_dir,
                            f"class-{label}-{sample_index}-{copy_index}.jpg",
                        )
                        with open(image_path, "wb") as image_file:
                            image_file.write(image_bytes)
                        samples.append((image_path, label, f"class-{label}"))

            train_samples, test_samples = split_original_samples(samples)
            train_hashes = {
                _content_hash(sample[0]) for sample in train_samples
            }
            test_hashes = {
                _content_hash(sample[0]) for sample in test_samples
            }

            self.assertFalse(train_hashes & test_hashes)
            self.assertEqual({sample[1] for sample in train_samples}, {0, 1})
            self.assertEqual({sample[1] for sample in test_samples}, {0, 1})

    def test_correction_images_are_added_to_training_without_changing_holdout(self):
        with tempfile.TemporaryDirectory() as root:
            dataset_dir = os.path.join(root, "dataset")
            correction_dir = os.path.join(root, "corrections")
            for class_index, class_name in enumerate(("cordana", "sigatoka")):
                class_dir = os.path.join(dataset_dir, class_name)
                correction_class_dir = os.path.join(correction_dir, class_name)
                os.makedirs(class_dir)
                os.makedirs(correction_class_dir)

                for sample_index in range(5):
                    image = np.full(
                        (16, 16, 3),
                        class_index * 100 + sample_index + 10,
                        dtype=np.uint8,
                    )
                    self.assertTrue(
                        cv2.imwrite(
                            os.path.join(class_dir, f"{sample_index}.jpg"),
                            image,
                        )
                    )

                correction = np.full(
                    (16, 16, 3),
                    class_index * 100 + 50,
                    dtype=np.uint8,
                )
                self.assertTrue(
                    cv2.imwrite(
                        os.path.join(correction_class_dir, "corrected.jpg"),
                        correction,
                    )
                )

            correction_samples = collect_correction_image_paths(
                correction_dir,
                ["cordana", "sigatoka"],
            )
            self.assertEqual(
                [(sample[1], sample[2]) for sample in correction_samples],
                [(0, "cordana"), (1, "sigatoka")],
            )

            def fake_features(image):
                feature = np.asarray([float(image.mean())], dtype=np.float32)
                return image, image, {"test": feature}

            with patch(
                "model.train_model.process_image_to_grouped_features",
                side_effect=fake_features,
            ), patch("model.train_model.save_training_artifacts"):
                baseline = build_split_feature_banks(
                    dataset_dir,
                    os.path.join(root, "baseline_artifacts"),
                    logger=lambda _: None,
                    correction_path=os.path.join(root, "no_corrections"),
                )
                corrected = build_split_feature_banks(
                    dataset_dir,
                    os.path.join(root, "corrected_artifacts"),
                    logger=lambda _: None,
                    correction_path=correction_dir,
                )

            self.assertEqual(len(corrected[0]) - len(baseline[0]), 2)
            self.assertEqual(len(corrected[2]), len(baseline[2]))
            np.testing.assert_array_equal(corrected[4]["correction_count"], 2)
            np.testing.assert_array_equal(corrected[3], baseline[3])


if __name__ == "__main__":
    unittest.main()
