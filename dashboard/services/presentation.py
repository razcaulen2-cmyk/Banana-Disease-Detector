import base64
import io
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils.dataset_classes import discover_dataset_classes, display_class_name


def plot_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    image_base64 = base64.b64encode(buf.read()).decode("utf-8")
    buf.close()
    plt.close(fig)
    return f"data:image/png;base64,{image_base64}"


def image_to_base64(img):
    _, buffer = cv2.imencode(".png", img)
    image_base64 = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/png;base64,{image_base64}"


def generate_basic_charts(stats, chart_type):
    classes = [display_class_name(class_name) for class_name in stats]
    counts = list(stats.values())
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(classes), 1)))
    if chart_type == "bar":
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(classes, counts, color=colors, alpha=0.7, edgecolor="black", linewidth=2)
        ax.set_ylabel("Number of Images", fontsize=12)
        ax.set_title("Dataset Class Distribution", fontsize=14, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height, f"{int(height)}",
                    ha="center", va="bottom", fontweight="bold")
        plt.tight_layout()
        return plot_to_base64(fig)
    if chart_type == "pie":
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.pie(counts, labels=classes, colors=colors, autopct="%1.1f%%",
               startangle=90, explode=[0.05] * len(classes))
        ax.set_title("Distribution %", fontweight="bold")
        return plot_to_base64(fig)
    return None


def generate_confusion_matrix_plot(cm, title="Confusion Matrix"):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    class_names = [display_class_name(class_name) for class_name in discover_dataset_classes(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "dataset")
    )]
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted", fontweight="bold")
    ax.set_ylabel("Actual", fontweight="bold")
    ax.set_title(title, fontweight="bold", fontsize=11)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i < cm.shape[0] and j < cm.shape[1]:
                ax.text(j, i, cm[i, j], ha="center", va="center", color="black", fontweight="bold")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    return plot_to_base64(fig)
