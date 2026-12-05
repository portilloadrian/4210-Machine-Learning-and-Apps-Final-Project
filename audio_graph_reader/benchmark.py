"""Calibrate offline event alerts and report their performance."""

import numpy as np

from .data import EVENT_NAMES
from .evaluation import evaluate, match_events


TOLERANCE = 3
PEAK_RADIUS = 3
# Include more high quantiles because positives are rare.
QUANTILES = (0.75, 0.85, 0.90, 0.94, 0.96, 0.975, 0.985, 0.99, 0.994, 0.997, 0.999, 1.0)


def local_peaks(scores):
    """Find local maxima per class, retaining the first point of a tied peak."""
    padded = np.pad(scores, ((PEAK_RADIUS, PEAK_RADIUS), (0, 0)), constant_values=-np.inf)
    peaks = scores > 0
    for offset in range(1, PEAK_RADIUS + 1):
        start = PEAK_RADIUS - offset
        peaks &= scores > padded[start:start + len(scores)]
        start = PEAK_RADIUS + offset
        peaks &= scores >= padded[start:start + len(scores)]
    return np.where(peaks, scores, 0.0)


def choose_thresholds(truth, peaks):
    """Maximize event F1 separately for each class on the validation graphs."""
    thresholds = []
    for column, event_id in enumerate(range(1, len(EVENT_NAMES))):
        true_steps = [np.flatnonzero(labels == event_id) for labels in truth]
        true_count = sum(map(len, true_steps))
        values = np.concatenate([scores[:, column] for scores in peaks])
        positives = values[values > 0]
        best = (0.0, float("inf"))
        if positives.size:
            for threshold in np.unique(np.quantile(positives, QUANTILES)):
                predicted = [np.flatnonzero(scores[:, column] >= threshold) for scores in peaks]
                predicted_count = sum(map(len, predicted))
                hits = sum(match_events(actual, alerts, TOLERANCE)[0]
                           for actual, alerts in zip(true_steps, predicted, strict=True))
                best = max(best, (2 * hits / (true_count + predicted_count), float(threshold)))
        thresholds.append(best[1])
    return np.array(thresholds)


def decode(peaks, thresholds):
    """Keep above-threshold events, resolving nearby alerts by score/threshold."""
    strength = peaks / thresholds
    steps, classes = np.where(strength >= 1)
    order = np.argsort(-strength[steps, classes], kind="stable")
    labels = np.zeros(len(peaks), dtype=int)
    for candidate in order:
        step = steps[candidate]
        nearby = labels[max(0, step - PEAK_RADIUS):step + PEAK_RADIUS + 1]
        if not nearby.any():
            labels[step] = classes[candidate] + 1
    return labels


def evaluate_detector(score_graphs, validation, test):
    """Calibrate on validation graphs and evaluate with frozen thresholds."""
    validation_labels = [graph.labels for graph in validation]
    test_labels = [graph.labels for graph in test]
    validation_peaks = [local_peaks(scores) for scores in score_graphs(validation)]
    thresholds = choose_thresholds(validation_labels, validation_peaks)
    validation_predictions = [decode(peaks, thresholds) for peaks in validation_peaks]
    test_predictions = [decode(local_peaks(scores), thresholds) for scores in score_graphs(test)]
    result = {
        "thresholds": {
            name: float(value) if np.isfinite(value) else None
            for name, value in zip(EVENT_NAMES[1:], thresholds)
        },
        "validation": evaluate(validation_labels, validation_predictions, tolerance=TOLERANCE),
        "test": evaluate(test_labels, test_predictions, tolerance=TOLERANCE),
    }
    return result, thresholds


def print_test_results(results):
    def print_row(name, metrics):
        error = metrics["localization_error"]
        localization = "n/a" if error is None else f"{error:.2f}"
        print(f"{name:25} {metrics['precision']:>9.3f} {metrics['recall']:>7.3f} "
              f"{metrics['f1']:>7.3f} {localization:>11} {metrics['matches']:>7} "
              f"{metrics['predicted_events']:>7} {metrics['true_events']:>5}")

    print(f"Held-out test set (same class and within +/- {TOLERANCE} steps)")
    for name, result in results.items():
        print(f"\n{name}")
        print(f"{'Event':25} {'Precision':>9} {'Recall':>7} {'F1':>7} {'Error/steps':>11} "
              f"{'Matches':>7} {'Alerts':>7} {'True':>5}")
        print_row("Overall", result["test"])
        for event, metrics in result["test"]["per_class"].items():
            print_row(event.capitalize(), metrics)
