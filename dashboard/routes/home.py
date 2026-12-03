import os
import random
import time

import cv2
from flask import Blueprint, request, render_template
from flask_login import login_required
from utils.dataset_classes import discover_dataset_classes


def create_home_blueprint(get_cached_chart, generate_basic_charts, image_to_base64):
    home = Blueprint("home", __name__)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    dataset_stats_cache = {"value": None, "time": None}
    sample_images_cache = {"value": None, "time": None}

    def get_dataset_stats():
        current_time = time.time()
        if (dataset_stats_cache["value"] is not None
                and current_time - dataset_stats_cache["time"] < 60):
            return dataset_stats_cache["value"]

        dataset_path = os.path.join(project_root, "data", "dataset")
        stats = {
            class_name: sum(1 for item in os.scandir(os.path.join(dataset_path, class_name)) if item.is_file())
            for class_name in discover_dataset_classes(dataset_path)
        } if os.path.isdir(dataset_path) else {}
        dataset_stats_cache.update({"value": stats, "time": current_time})
        return stats

    def get_sample_images(num_per_class=8, thumbnail_size=(150, 150)):
        current_time = time.time()
        if (sample_images_cache["value"] is not None
                and current_time - sample_images_cache["time"] < 300):
            return sample_images_cache["value"]

        dataset_path = os.path.join(project_root, "data", "dataset")
        samples = {class_name: [] for class_name in discover_dataset_classes(dataset_path)}
        for class_name in samples:
            class_path = os.path.join(dataset_path, class_name)
            files = os.listdir(class_path)
            random.shuffle(files)
            for filename in files[:num_per_class]:
                image = cv2.imread(os.path.join(class_path, filename))
                if image is not None:
                    image = cv2.resize(image, thumbnail_size, interpolation=cv2.INTER_LINEAR)
                    samples[class_name].append((filename, image_to_base64(image)))
        sample_images_cache.update({"value": samples, "time": current_time})
        return samples

    @home.route("/")
    @login_required
    def index():
        stats = get_dataset_stats()
        total_images = sum(stats.values())
        samples = get_sample_images(num_per_class=8)

        filter_class = request.args.get("filter_class", "all").lower()
        if filter_class != "all" and filter_class not in stats:
            filter_class = "all"

        chart_url = None
        pie_chart_url = None
        if total_images > 0:
            stats_key = "_".join(f"{key}:{value}" for key, value in stats.items())
            try:
                chart_url = get_cached_chart(
                    f"bar_chart_{stats_key}", generate_basic_charts, stats, "bar"
                )
                pie_chart_url = get_cached_chart(
                    f"pie_chart_{stats_key}", generate_basic_charts, stats, "pie"
                )
            except Exception as error:
                print(f"[PERF] Error creating charts: {error}")

        sample_images = {}
        selected_classes = stats if filter_class == "all" else {filter_class: stats[filter_class]}
        for class_name in selected_classes:
            if samples[class_name]:
                sample_images[class_name] = samples[class_name]

        return render_template(
            "home.html",
            stats=stats,
            total_images=total_images,
            chart_url=chart_url,
            pie_chart_url=pie_chart_url,
            sample_images=sample_images,
            filter_class=filter_class,
        )

    return home