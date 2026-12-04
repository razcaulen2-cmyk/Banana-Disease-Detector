import numpy as np

from utils.dataset_classes import display_class_name


def load_stage_models(project_root):
    import joblib
    import os

    model_dir = os.path.join(project_root, "model")
    paths = {
        "healthy_gate_model": "healthy_gate_model.pkl",
        "healthy_gate_scaler": "healthy_gate_scaler.pkl",
        "disease_model": "disease_classifier_model.pkl",
        "disease_scaler": "disease_classifier_scaler.pkl",
    }
    loaded = {
        key: joblib.load(os.path.join(model_dir, filename))
        if os.path.exists(os.path.join(model_dir, filename))
        else None
        for key, filename in paths.items()
    }
    return loaded


def predict_with_stage_models(
    features,
    class_names,
    model,
    scaler,
    stage_models=None,
):
    stage_models = stage_models or {}
    healthy_idx = class_names.index("healthy") if "healthy" in class_names else None
    gate_model = stage_models.get("healthy_gate_model")
    gate_scaler = stage_models.get("healthy_gate_scaler")
    disease_model = stage_models.get("disease_model")
    disease_scaler = stage_models.get("disease_scaler")

    if (
        healthy_idx is not None
        and gate_model is not None
        and gate_scaler is not None
        and disease_model is not None
        and disease_scaler is not None
    ):
        gate_probabilities = gate_model.predict_proba(
            gate_scaler.transform(features)
        )[0]
        healthy_positions = np.flatnonzero(gate_model.classes_ == 1)
        if len(healthy_positions):
            healthy_probability = float(gate_probabilities[healthy_positions[0]])
            disease_probabilities = disease_model.predict_proba(
                disease_scaler.transform(features)
            )[0]
            class_probabilities = np.zeros(len(class_names), dtype=np.float64)
            class_probabilities[healthy_idx] = healthy_probability
            disease_mass = 1.0 - healthy_probability
            for class_id, probability in zip(
                disease_model.classes_, disease_probabilities
            ):
                class_id = int(class_id)
                if 0 <= class_id < len(class_names) and class_id != healthy_idx:
                    class_probabilities[class_id] = (
                        disease_mass * float(probability)
                    )
            total_probability = float(class_probabilities.sum())
            if total_probability > 0.0:
                class_probabilities /= total_probability
                return _prediction_result(class_names, class_probabilities)

    scaled_features = scaler.transform(features)
    class_probabilities = None
    if hasattr(model, "predict_proba"):
        class_probabilities = np.asarray(model.predict_proba(scaled_features)[0])
        model_classes = np.asarray(model.classes_, dtype=np.int64)
        expanded_probabilities = np.zeros(len(class_names), dtype=np.float64)
        for class_id, probability in zip(model_classes, class_probabilities):
            if 0 <= class_id < len(class_names):
                expanded_probabilities[class_id] = float(probability)
        if expanded_probabilities.sum() > 0.0:
            expanded_probabilities /= expanded_probabilities.sum()
            return _prediction_result(class_names, expanded_probabilities)

    prediction = int(model.predict(scaled_features)[0])
    label = display_class_name(class_names[prediction])
    return {
        "class_index": prediction,
        "label": label,
        "confidence": 0.0,
        "top_probs": [(label, 0.0)],
        "raw_prediction": label,
    }


def _prediction_result(class_names, probabilities):
    ordered_indices = np.argsort(probabilities)[::-1]
    top_probs = [
        (
            display_class_name(class_names[index]),
            float(probabilities[index] * 100.0),
        )
        for index in ordered_indices
    ]
    predicted_index = int(ordered_indices[0])
    predicted_label = display_class_name(class_names[predicted_index])
    return {
        "class_index": predicted_index,
        "label": predicted_label,
        "confidence": top_probs[0][1],
        "top_probs": top_probs,
        "raw_prediction": predicted_label,
    }
