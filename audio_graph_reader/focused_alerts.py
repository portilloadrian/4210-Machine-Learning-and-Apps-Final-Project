"""Calibration and metrics for a playback mode focused on subtle events."""

import numpy as np

from .benchmark import TOLERANCE, decode
from .data import EVENT_NAMES
from .evaluation import evaluate, match_events


FOCUSED_EVENTS = (3, 4)
FALSE_ALERT_BUDGET = 0.10
BETA = 0.5


def f_beta(matches, true_count, predicted_count):
    denominator = BETA ** 2 * true_count + predicted_count
    return (1 + BETA ** 2) * matches / denominator if denominator else 0.0


def choose_focused_thresholds(truth, peaks):
    """Fit each subtle class with half the pooled validation false-alert budget."""
    budget = int(FALSE_ALERT_BUDGET * len(truth) / len(FOCUSED_EVENTS))
    thresholds = np.full(len(EVENT_NAMES) - 1, np.inf)
    for event in FOCUSED_EVENTS:
        column = event - 1
        true_steps = [np.flatnonzero(labels == event) for labels in truth]
        true_count = sum(map(len, true_steps))
        if not true_count:
            continue
        values = np.sort(np.concatenate([graph[:, column] for graph in peaks]))
        # Above this many alerts a threshold cannot meet the budget even if it matches every event.
        candidates = values[-(true_count + budget):]
        best = (0.0, 0, np.inf)
        for threshold in np.unique(candidates[candidates > 0]):
            predicted = [np.flatnonzero(graph[:, column] >= threshold) for graph in peaks]
            count = sum(map(len, predicted))
            hits = sum(match_events(actual, alerts, TOLERANCE)[0]
                       for actual, alerts in zip(true_steps, predicted, strict=True))
            false_alerts = count - hits
            if false_alerts <= budget:
                best = max(best, (f_beta(hits, true_count, count), -false_alerts, float(threshold)))
        thresholds[column] = best[2]
    return thresholds


def alert_metrics(truth, peaks, thresholds, *, focused=False):
    if focused:
        truth = [np.where(np.isin(labels, FOCUSED_EVENTS), labels, 0) for labels in truth]
    predictions = [decode(graph, thresholds) for graph in peaks]
    metrics = evaluate(truth, predictions, tolerance=TOLERANCE)
    false_alerts = metrics["predicted_events"] - metrics["matches"]
    metrics["graphs"] = len(truth)
    metrics["false_alerts"] = false_alerts
    metrics["false_alerts_per_graph"] = false_alerts / len(truth) if truth else 0.0
    metrics["graphs_with_alert"] = sum(bool(np.any(labels)) for labels in predictions)
    metrics["f0_5"] = f_beta(metrics["matches"], metrics["true_events"], metrics["predicted_events"])
    return metrics


def threshold_record(thresholds):
    return {name: float(threshold) if np.isfinite(threshold) else None
            for name, threshold in zip(EVENT_NAMES[1:], thresholds, strict=True)}


def read_thresholds(record):
    return np.array([np.inf if record[name] is None else record[name] for name in EVENT_NAMES[1:]])
