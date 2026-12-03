import os
import time

from flask import Blueprint, jsonify
from flask_login import login_required

from utils.dataset_classes import discover_dataset_classes, display_class_name


dataset_api = Blueprint("dataset_api", __name__, url_prefix="/api")


def _dataset_path():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "dataset"))


@dataset_api.get("/dataset")
@login_required
def dataset_summary():
    dataset_path = _dataset_path()
    classes = discover_dataset_classes(dataset_path)
    counts = {
        class_name: sum(
            1 for item in os.scandir(os.path.join(dataset_path, class_name))
            if item.is_file()
        )
        for class_name in classes
    }

    return jsonify({
        "classes": [
            {"id": class_name, "name": display_class_name(class_name), "count": counts[class_name]}
            for class_name in classes
        ],
        "total": sum(counts.values()),
    })


@dataset_api.get("/performance-status")
@login_required
def performance_status():
    """Report which cached performance visuals are ready for the browser."""
    visual_dir = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "static", "viz"
    ))
    visual_names = [
        "dataset_split", "transformation_pipeline", "svm_performance",
        "feature_extraction", "feature_space", "feature_diff", "primary_feature",
    ]
    ready = {
        name: os.path.exists(os.path.join(visual_dir, f"{name}.png"))
        for name in visual_names
    }
    return jsonify({"ready": ready, "complete": all(ready.values())})


def create_training_api(training_state, training_lock):
    training_api = Blueprint("training_api", __name__, url_prefix="/api")

    @training_api.get("/training-progress")
    def training_progress():
        with training_lock:
            if training_state["in_progress"] and training_state["last_update"] is not None:
                if time.time() - training_state["last_update"] > 600:
                    training_state["in_progress"] = False
                    training_state["error"] = (
                        "Training stalled: no progress update received. Please refresh and retry."
                    )
                    training_state["status"] = "Training stalled"
                    training_state["last_update"] = time.time()

            return jsonify({
                "in_progress": training_state["in_progress"],
                "progress": training_state["progress"],
                "status": training_state["status"],
                "result": training_state["result"],
                "error": training_state["error"],
                "mode": training_state.get("mode", "training"),
                "last_update": training_state["last_update"],
            })

    return training_api