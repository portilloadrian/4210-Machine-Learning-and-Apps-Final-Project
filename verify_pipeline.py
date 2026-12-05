"""Run reproducibility and scoring checks without training a model."""

import json
from collections import Counter

import numpy as np

from audio_graph_reader.data import CURVE_NAMES, EVENT_NAMES, generate_split, generate_splits
from audio_graph_reader.evaluation import evaluate, match_events


def verify_data(splits):
    assert tuple(map(len, splits)) == (700, 150, 150)
    for split in splits:
        assert {graph.curve for graph in split} == set(CURVE_NAMES)
        for graph in split:
            assert 50 <= len(graph.x) <= 200
            assert graph.x.shape == graph.y.shape == graph.labels.shape
            assert (np.diff(graph.x) > 0).all()
            assert np.isfinite(graph.y).all()
            assert np.count_nonzero(graph.labels) == 1
            assert 1 <= graph.labels.max() < len(EVENT_NAMES)

    first = generate_split(20, seed=4210, noise=0)
    repeated = generate_split(20, seed=4210, noise=0)
    noisy = generate_split(20, seed=4210, noise=0.12)
    for graph, duplicate, perturbed in zip(first, repeated, noisy):
        np.testing.assert_array_equal(graph.x, duplicate.x)
        np.testing.assert_array_equal(graph.y, duplicate.y)
        np.testing.assert_array_equal(graph.x, perturbed.x)
        np.testing.assert_array_equal(graph.labels, duplicate.labels)
        np.testing.assert_array_equal(graph.labels, perturbed.labels)
        assert not np.array_equal(graph.y, perturbed.y)


def verify_scoring():
    truth = np.zeros(15, dtype=int)
    truth[5] = 1
    predictions = np.zeros_like(truth)
    predictions[4] = predictions[8] = 1  # Two nearby alerts count as one match.
    predictions[5] = 2  # An exact-location alert of the wrong type is a false positive.
    metrics = evaluate([truth], [predictions])
    assert metrics["matches"] == 1 and metrics["predicted_events"] == 3
    assert metrics["precision"] == 1 / 3 and metrics["recall"] == 1.0
    assert metrics["f1"] == 0.5 and metrics["localization_error"] == 1.0

    predictions[:] = 0
    predictions[8] = 1
    assert evaluate([truth], [predictions])["f1"] == 1.0
    assert evaluate([truth], [predictions], tolerance=2)["localization_error"] is None
    assert match_events([10, 14], [7, 11], tolerance=3) == (2, 6)


def main():
    splits = generate_splits()
    verify_data(splits)
    verify_scoring()
    truth = [graph.labels for graph in splits[2]]
    perfect = evaluate(truth, truth)
    assert perfect["f1"] == 1.0 and perfect["localization_error"] == 0.0

    rng = np.random.default_rng(4211)
    random_predictions = []
    for labels in truth:
        predicted = np.zeros_like(labels)
        predicted[rng.integers(len(labels))] = rng.integers(1, len(EVENT_NAMES))
        random_predictions.append(predicted)
    random_metrics = evaluate(truth, random_predictions)

    summary = {}
    for name, graphs in zip(("train", "validation", "test"), splits):
        summary[name] = {
            "graphs": len(graphs),
            "timesteps": sum(len(graph.x) for graph in graphs),
            "events": dict(Counter(EVENT_NAMES[int(graph.labels.max())] for graph in graphs)),
        }
    summary["scorer_checks"] = {
        "perfect_f1": perfect["f1"],
        "perfect_localization_error": perfect["localization_error"],
        "random_f1": round(random_metrics["f1"], 4),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
