import numpy as np
from sklearn.preprocessing import StandardScaler


class FeatureWeightedScaler(StandardScaler):
    def __init__(self, feature_weights, copy=True, with_mean=True, with_std=True):
        self.feature_weights = feature_weights
        super().__init__(copy=copy, with_mean=with_mean, with_std=with_std)

    def transform(self, X, copy=None):
        scaled = super().transform(X, copy=copy)
        weights = np.asarray(self.feature_weights, dtype=np.float64)
        if weights.ndim != 1 or weights.shape[0] != scaled.shape[1]:
            raise ValueError(
                f"Expected {scaled.shape[1]} feature weights, got {weights.shape}."
            )
        return scaled * weights
