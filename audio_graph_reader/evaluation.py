"""Class-aware event scoring with one-to-one matching within a tolerance."""

import numpy as np

from .data import EVENT_NAMES


def match_events(truth, prediction, tolerance):
    """Maximize the number of matches, then minimize total localization error."""
    # Each cell compares skipping either event with pairing them. Tuple order
    # makes more matches win first and smaller error break ties.
    previous = [(0, 0)] * (len(prediction) + 1)
    for actual in truth:
        row = [(0, 0)]
        for index, predicted in enumerate(prediction, start=1):
            best = max(previous[index], row[-1])
            distance = abs(int(predicted) - int(actual))
            if distance <= tolerance:
                matches, negative_error = previous[index - 1]
                best = max(best, (matches + 1, negative_error - distance))
            row.append(best)
        previous = row
    matches, negative_error = previous[-1]
    return matches, -negative_error


def summarize(true_count, predicted_count, matches, total_error):
    return {
        "precision": matches / predicted_count if predicted_count else 0.0,
        "recall": matches / true_count if true_count else 0.0,
        "f1": 2 * matches / (true_count + predicted_count) if true_count + predicted_count else 0.0,
        "localization_error": total_error / matches if matches else None,
        "matches": matches,
        "true_events": true_count,
        "predicted_events": predicted_count,
    }


def evaluate(truth, predictions, tolerance=3):
    if tolerance < 0:
        raise ValueError("Tolerance must be nonnegative.")
    counts = [[0, 0, 0, 0] for _ in EVENT_NAMES[1:]]
    valid_labels = np.arange(len(EVENT_NAMES))
    for actual, predicted in zip(truth, predictions, strict=True):
        actual = np.asarray(actual)
        predicted = np.asarray(predicted)
        if actual.ndim != 1 or actual.shape != predicted.shape:
            raise ValueError("Expected same-length, one-dimensional label sequences.")
        if not (np.isin(actual, valid_labels).all() and np.isin(predicted, valid_labels).all()):
            raise ValueError("Label IDs must be between 0 and 4.")
        for event, count in enumerate(counts, start=1):
            true_steps = np.flatnonzero(actual == event)
            predicted_steps = np.flatnonzero(predicted == event)
            matches, error = match_events(true_steps, predicted_steps, tolerance)
            count[0] += len(true_steps)
            count[1] += len(predicted_steps)
            count[2] += matches
            count[3] += error

    metrics = summarize(*map(sum, zip(*counts)))
    metrics["per_class"] = {name: summarize(*count)
                            for name, count in zip(EVENT_NAMES[1:], counts)}
    return metrics
