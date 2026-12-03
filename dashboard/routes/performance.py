import os
import traceback

import numpy as np
from flask import Blueprint, flash, render_template, url_for
from flask_login import login_required


def create_performance_blueprint(load_training_results, load_ablation_results,
                                 get_training_result_path, get_cached_visual,
                                 generate_confusion_matrix_plot):
    performance = Blueprint("performance", __name__)
    confusion_cache = {}

    def cached_confusion_matrix(matrix, title):
        result_path = get_training_result_path()
        result_mtime = os.path.getmtime(result_path) if os.path.exists(result_path) else 0
        cache_key = (title, result_mtime)
        if cache_key not in confusion_cache:
            confusion_cache[cache_key] = generate_confusion_matrix_plot(matrix, title)
        return confusion_cache[cache_key]

    @performance.route("/performance")
    @login_required
    def index():
        from utils.presentation_visualizations import (
            generate_dataset_split_chart, generate_transformation_pipeline,
            generate_svm_performance_metrics, generate_feature_extraction_effectiveness,
            generate_feature_space_pca, generate_feature_difference_plot,
            generate_primary_feature_comparison,
        )

        training_result = load_training_results()
        if not training_result:
            flash("No real training results found yet. Train the model first.", "warning")
            return render_template("performance.html", accuracy=None, f1_score=None,
                precision=None, recall=None, cm_url=None, per_class_metrics=[],
                original_total=None, original_train_count=None, original_test_count=None,
                augmented_train_count=None, test_count=None, feature_count=None,
                classification_report=None)

        cm = np.array(training_result.get("confusion_matrix", []))
        cm_url = cached_confusion_matrix(cm, "Latest Training Confusion Matrix") if cm.size else None
        variants = {}
        confusion_urls = {}
        ablation_data = load_ablation_results()
        if ablation_data:
            variants = ablation_data.get("variants", {})
            for name, item in variants.items():
                confusion_urls[name] = cached_confusion_matrix(item["confusion_matrix"], f"{name} Confusion Matrix")

        per_class_metrics = []
        for class_id, data in training_result.get("per_class_metrics", {}).items():
            per_class_metrics.append({
                "class": data.get("class", class_id.replace("_", " ").title()),
                "precision": data.get("precision", 0), "recall": data.get("recall", 0),
                "f1_score": data.get("f1_score", 0), "support": data.get("support", 0),
            })

        urls = {name: None for name in ["dataset_split", "transformation_pipeline", "svm_performance",
                                        "feature_extraction", "feature_space", "feature_diff", "primary_feature"]}
        try:
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            manager_dir = os.path.join(project_root, "dashboard", "static", "viz")
            os.makedirs(manager_dir, exist_ok=True)
            training_path = get_training_result_path()
            args = {
                "dataset_split": (generate_dataset_split_chart, training_result.get("original_train_count", 0), training_result.get("original_test_count", 0), training_result.get("augmented_train_count", 0), training_result.get("test_count", 0)),
                "transformation_pipeline": (generate_transformation_pipeline, os.path.join(project_root, "data", "dataset")),
                "svm_performance": (generate_svm_performance_metrics, training_result.get("accuracy", 0), training_result.get("precision", 0), training_result.get("recall", 0), training_result.get("f1_score", 0), per_class_metrics),
                "feature_extraction": (generate_feature_extraction_effectiveness, training_result.get("feature_count", 170)),
                "feature_space": (generate_feature_space_pca, os.path.join(project_root, "model", "training_artifacts")),
                "feature_diff": (generate_feature_difference_plot, os.path.join(project_root, "model", "training_artifacts")),
                "primary_feature": (generate_primary_feature_comparison, os.path.join(project_root, "model", "training_artifacts")),
            }
            for name, (generator, *generator_args) in args.items():
                output = os.path.join(manager_dir, f"{name}.png")
                if get_cached_visual(output, generator, *generator_args):
                    urls[name] = url_for("static", filename=f"viz/{name}.png")
        except Exception:
            traceback.print_exc()

        return render_template("performance.html", accuracy=training_result.get("accuracy"),
            f1_score=training_result.get("f1_score"), precision=training_result.get("precision"),
            recall=training_result.get("recall"), cm_url=cm_url, per_class_metrics=per_class_metrics,
            original_total=training_result.get("original_total"),
            original_train_count=training_result.get("original_train_count"),
            original_test_count=training_result.get("original_test_count"),
            augmented_train_count=training_result.get("augmented_train_count"),
            test_count=training_result.get("test_count"), feature_count=training_result.get("feature_count"),
            classification_report=training_result.get("classification_report"),
            best_variant_name=ablation_data.get("best_variant_name") if ablation_data else None,
            best_variant_f1=ablation_data.get("best_variant_f1") if ablation_data else None,
            variants=variants, confusion_urls=confusion_urls,
            dataset_split_url=urls["dataset_split"], transformation_pipeline_url=urls["transformation_pipeline"],
            svm_performance_url=urls["svm_performance"], feature_extraction_url=urls["feature_extraction"],
            feature_space_url=urls["feature_space"], feature_diff_url=urls["feature_diff"],
            primary_feature_url=urls["primary_feature"])

    return performance
