import json
import os
import time

import joblib
import numpy as np


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_MODEL_CACHE = None
_SCALER_CACHE = None
_CHART_CACHE = {}
_CACHE_TIMEOUT = 300


def get_cached_model():
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        model_path = os.path.join(PROJECT_ROOT, "model", "svm_banana_model.pkl")
        if os.path.exists(model_path):
            _MODEL_CACHE = joblib.load(model_path)
    return _MODEL_CACHE


def get_cached_scaler():
    global _SCALER_CACHE
    if _SCALER_CACHE is None:
        scaler_path = os.path.join(PROJECT_ROOT, "model", "scaler.pkl")
        if os.path.exists(scaler_path):
            _SCALER_CACHE = joblib.load(scaler_path)
    return _SCALER_CACHE


def clear_model_cache():
    global _MODEL_CACHE, _SCALER_CACHE
    _MODEL_CACHE = None
    _SCALER_CACHE = None


def get_cached_chart(key, generator_func, *args, **kwargs):
    current_time = time.time()
    cached = _CHART_CACHE.get(key)
    if cached and current_time - cached[0] < _CACHE_TIMEOUT:
        return cached[1]
    result = generator_func(*args, **kwargs)
    _CHART_CACHE[key] = (current_time, result)
    return result


def get_training_result_path():
    return os.path.join(PROJECT_ROOT, "model", "latest_training_result.json")


def save_training_results(result):
    path = get_training_result_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    serializable = {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in result.items()
    }
    with open(path, "w", encoding="utf-8") as file:
        json.dump(serializable, file, indent=4)
    _CHART_CACHE.clear()


def load_training_results():
    path = get_training_result_path()
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_ablation_results():
    path = os.path.join(PROJECT_ROOT, "model", "ablation_results.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def has_training_history():
    return all(os.path.exists(os.path.join(PROJECT_ROOT, "model", name))
               for name in ("svm_banana_model.pkl", "scaler.pkl"))


def get_cached_visual(output_path, generator_func, *args, **kwargs):
    training_path = get_training_result_path()
    training_mtime = os.path.getmtime(training_path) if os.path.exists(training_path) else 0
    cache_key = os.path.basename(output_path)
    cached = _CHART_CACHE.get(cache_key)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if os.path.exists(output_path) and os.path.getmtime(output_path) >= training_mtime:
        _CHART_CACHE[cache_key] = (training_mtime, output_path)
        return output_path
    if cached and cached[0] == training_mtime and os.path.exists(output_path):
        return output_path
    result = generator_func(*args, output_path=output_path, **kwargs)
    if result:
        _CHART_CACHE[cache_key] = (training_mtime, output_path)
    return result
