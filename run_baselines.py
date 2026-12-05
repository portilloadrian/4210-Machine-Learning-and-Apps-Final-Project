"""Train, calibrate, and score the three offline graph event baselines."""

import argparse
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from audio_graph_reader.baselines import LogisticDetector, derivative_scores, engineered_features, raw_window_features
from audio_graph_reader.benchmark import TOLERANCE, evaluate_detector, print_test_results
from audio_graph_reader.data import generate_splits


def compare_baselines(seed):
    train, validation, test = generate_splits(seed=seed)
    # These are small feature matrices. One BLAS thread avoids thread overhead.
    with threadpool_limits(limits=1, user_api="blas"):
        raw = LogisticDetector(raw_window_features).fit(train)
        engineered = LogisticDetector(engineered_features).fit(train)
        models = {
            "Derivative rules": lambda graphs: [derivative_scores(graph) for graph in graphs],
            "Logistic (raw window)": raw.scores,
            "Logistic (engineered)": engineered.scores,
        }
        return {name: evaluate_detector(score, validation, test)[0]
                for name, score in models.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4210, help="Seed used to generate the three data splits.")
    parser.add_argument("--output", type=Path, help="Optional JSON file for metrics and thresholds.")
    args = parser.parse_args()
    results = compare_baselines(args.seed)
    print_test_results(results)
    if args.output:
        payload = {"seed": args.seed, "tolerance": TOLERANCE, "models": results}
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
