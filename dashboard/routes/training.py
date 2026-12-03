import os
import time
import threading
import traceback

import cv2
import numpy as np
from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import login_required

from utils.dataset_classes import discover_dataset_classes


def create_training_blueprint(training_state, training_lock, has_training_history,
                              save_training_results, clear_model_cache,
                              get_cached_model, get_cached_scaler):
    training = Blueprint("training", __name__)

    @training.route("/train", methods=["GET", "POST"])
    @login_required
    def index():
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        dataset_path = os.path.join(project_root, "data", "dataset")
        out_dir = os.path.join(project_root, "model")

        if request.method == "POST":
            action = request.form.get("action")
            if "images" in request.files:
                files = request.files.getlist("images")
                label = request.form.get("label")
                if not files or not label:
                    flash("Please select images and label", "error")
                    return redirect(request.url)
                label_folder = os.path.join(dataset_path, label)
                os.makedirs(label_folder, exist_ok=True)
                success_count = 0
                for file in files:
                    if file.filename:
                        image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), 1)
                        if image is not None:
                            filename = f"{label}_{int(time.time() * 1000)}_{success_count}.jpg"
                            cv2.imwrite(os.path.join(label_folder, filename), image)
                            success_count += 1
                flash(f"Successfully added {success_count} image(s) to the {label} dataset!", "success")
                return redirect(request.url)

            if action in {"train_model", "run_ablation"}:
                if training_state["in_progress"]:
                    flash("Another process is already running. Please wait.", "warning")
                    return redirect(url_for("training.index"))
                if action == "run_ablation" and not has_training_history():
                    flash("Please train the model first before running ablation study.", "warning")
                    return redirect(url_for("training.index"))

                selected_dataset = request.form.get("dataset_path", dataset_path)
                selected_output = request.form.get("out_dir", out_dir)
                mode = "training" if action == "train_model" else "ablation"
                with training_lock:
                    training_state.update({"in_progress": True, "progress": 0,
                        "status": "Starting model training..." if mode == "training" else "Starting ablation study...",
                        "result": None, "error": None, "mode": mode, "last_update": time.time()})

                def progress_callback(status, progress):
                    with training_lock:
                        training_state["status"] = status or training_state["status"]
                        training_state["progress"] = max(training_state["progress"], int(progress * 100))
                        training_state["last_update"] = time.time()

                def run_job():
                    try:
                        from model import train_model
                        function = (train_model.train_production_model if mode == "training"
                                    else train_model.run_ablation_study)
                        result = function(dataset_path=selected_dataset, out_dir=selected_output,
                                          progress_callback=progress_callback)
                        if mode == "training":
                            save_training_results(result)
                            clear_model_cache()
                            get_cached_model()
                            get_cached_scaler()
                        with training_lock:
                            training_state.update({"result": result, "in_progress": False,
                                "progress": 100, "status": "Model training complete!" if mode == "training" else "Ablation study complete!",
                                "error": None, "last_update": time.time()})
                    except Exception as error:
                        traceback.print_exc()
                        with training_lock:
                            training_state.update({"in_progress": False,
                                "status": "Model training failed" if mode == "training" else "Ablation study failed",
                                "error": str(error), "last_update": time.time()})

                threading.Thread(target=run_job, daemon=True).start()
                flash("Model training started. Monitor the progress below.", "info")
                return redirect(url_for("training.index"))

        classes = discover_dataset_classes(dataset_path)
        total_images = sum(sum(1 for item in os.scandir(os.path.join(dataset_path, name)) if item.is_file())
                           for name in classes) if os.path.isdir(dataset_path) else 0
        with training_lock:
            state = dict(training_state)
        return render_template("train.html", dataset_path=dataset_path, out_dir=out_dir,
            total_images=total_images, training_in_progress=state["in_progress"],
            training_progress=state["progress"], training_status=state["status"],
            training_result=state["result"], training_error=state["error"],
            training_mode=state.get("mode", "training"), dataset_classes=classes,
            has_training_history=has_training_history())

    return training
