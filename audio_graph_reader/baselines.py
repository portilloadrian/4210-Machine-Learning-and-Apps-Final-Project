"""Offline detectors that assign four event scores to each graph point."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import EVENT_NAMES


WINDOW = 7


def window_indices(size):
    steps = np.arange(size)[:, None]
    return (steps + np.arange(-WINDOW, WINDOW + 1)).clip(0, size - 1)


def raw_window_features(graph):
    """Flatten the raw (x, y) pairs in a fixed-width window at each point."""
    points = np.column_stack((graph.x, graph.y))
    return points[window_indices(len(points))].reshape(len(points), -1)


def local_line(x, y, target_x):
    """Fit a line in each window using its actual, unequally spaced x values."""
    mean_x = x.mean(axis=1)
    mean_y = y.mean(axis=1)
    centered_x = x - mean_x[:, None]
    centered_y = y - mean_y[:, None]
    spread = np.sum(centered_x ** 2, axis=1)
    slope = np.sum(centered_x * centered_y, axis=1) / np.maximum(spread, 1e-12)
    level = mean_y + slope * (target_x - mean_x)
    residual = centered_y - slope[:, None] * centered_x
    return slope, level, y.std(axis=1), residual.std(axis=1)


def local_features(graph):
    """Describe movement and smoothness on both sides of each candidate point."""
    x = (graph.x - graph.x[0]) / max(float(np.ptp(graph.x)), 1e-12)
    y = (graph.y - graph.y[0]) / max(float(np.ptp(graph.y)), 1e-12)
    neighbors = window_indices(len(x))
    left, right = neighbors[:, :WINDOW], neighbors[:, WINDOW + 1:]
    left_slope, left_level, left_std, left_noise = local_line(x[left], y[left], x)
    right_slope, right_level, right_std, right_noise = local_line(x[right], y[right], x)
    incoming = y - y[left[:, -1]]
    level_drop = left_level - right_level
    slope_gain = right_slope - left_slope
    left_deviation = y - left_level
    right_deviation = y - right_level
    spike = (np.abs(left_deviation + right_deviation) - np.abs(left_deviation - right_deviation)) / 2
    flattening = np.abs(left_slope) - np.abs(right_slope)
    noise = np.maximum(left_noise, right_noise)
    return {
        "incoming change": incoming,
        "outgoing change": y[right[:, 0]] - y,
        "level drop": level_drop,
        "spike size": spike,
        "left slope": left_slope,
        "right slope": right_slope,
        "slope increase": slope_gain,
        "slope magnitude loss": flattening,
        "right slope magnitude": np.abs(right_slope),
        "left y spread": left_std,
        "right y spread": right_std,
        "y spread loss": left_std - right_std,
        "local noise": noise,
        "level discontinuity": np.abs(level_drop),
        "left x gap": x - x[left[:, -1]],
        "right x gap": x[right[:, 0]] - x,
    }


def engineered_features(graph):
    return np.column_stack(list(local_features(graph).values()))


def derivative_scores(graph):
    f = local_features(graph)
    noise = f["local noise"]
    continuity = f["level discontinuity"]
    # A spike returns to the surrounding trend. A drop keeps the new level.
    drop = np.minimum(-f["incoming change"], f["level drop"]) / (0.04 + noise)
    spike = f["spike size"] / (0.04 + noise)
    slope = f["slope increase"] / (0.5 + 10 * noise + 10 * continuity)
    flatline = f["slope magnitude loss"] / (0.5 + 10 * noise + 2 * f["right slope magnitude"])
    scores = np.maximum(0, np.column_stack((drop, spike, slope, flatline)))
    scores[:WINDOW] = 0
    scores[-WINDOW:] = 0
    return scores


class LogisticDetector:
    def __init__(self, feature_function):
        self.features = feature_function
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=500),
        )

    def fit(self, graphs):
        features = np.concatenate([self.features(graph) for graph in graphs])
        labels = np.concatenate([graph.labels for graph in graphs])
        self.model.fit(features, labels)
        return self

    def scores(self, graphs):
        features = [self.features(graph) for graph in graphs]
        probabilities = self.model.predict_proba(np.concatenate(features))
        scores = np.zeros((len(probabilities), len(EVENT_NAMES) - 1))
        event_classes = self.model.classes_ > 0
        scores[:, self.model.classes_[event_classes] - 1] = probabilities[:, event_classes]
        boundaries = np.cumsum([len(values) for values in features])[:-1]
        return np.split(scores, boundaries)
