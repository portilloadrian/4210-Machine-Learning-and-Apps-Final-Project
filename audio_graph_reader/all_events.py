"""Compare neural and hybrid detectors for all four events on a fresh test set."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .baselines import derivative_scores
from .benchmark import TOLERANCE, choose_thresholds, local_peaks
from .data import EVENT_NAMES, generate_negative_splits, generate_negative_training, generate_splits
from .focused_alerts import alert_metrics, threshold_record
from .recurrent import event_scores, load_checkpoint, train_detector


ROOT = Path(__file__).resolve().parents[1]
TRAIN_SEED = 4210
FRESH_TEST_SEED = 4216
FRESH_TEST_SIZE = 300
NAMES = {
    "gru": "No-event GRU",
    "hybrid": "Rules + no-event GRU",
    "long_range": "Long-range GRU",
    "hybrid_long_range": "Rules + long-range GRU",
}


def combine_scores(rules, neural):
    """Use derivative rules for sharp drops and spikes and neural scores for sustained changes."""
    return [np.column_stack((rule[:, :2], network[:, 2:]))
            for rule, network in zip(rules, neural, strict=True)]


def hybrid_scores(model, graphs):
    return combine_scores([derivative_scores(graph) for graph in graphs], event_scores(model, graphs))


def score_models(reference, enhanced, graphs):
    rules = [derivative_scores(graph) for graph in graphs]
    neural = event_scores(reference, graphs)
    long_range = event_scores(enhanced, graphs)
    return {
        "gru": neural,
        "hybrid": combine_scores(rules, neural),
        "long_range": long_range,
        "hybrid_long_range": combine_scores(rules, long_range),
    }


def metrics(truth, peaks, thresholds):
    result = alert_metrics(truth, peaks, thresholds)
    result["macro_f1"] = float(np.mean([value["f1"] for value in result["per_class"].values()]))
    return result


def fresh_test_splits():
    _, _, events = generate_splits(FRESH_TEST_SEED, sizes=(0, 0, FRESH_TEST_SIZE))
    _, no_events = generate_negative_splits(FRESH_TEST_SEED, size=FRESH_TEST_SIZE)
    return events, no_events


def benchmark_models(reference, enhanced, validation, negative_validation):
    validation_graphs = validation + negative_validation
    validation_truth = [graph.labels for graph in validation_graphs]
    results = {}
    thresholds = {}
    for key, raw_scores in score_models(reference, enhanced, validation_graphs).items():
        peaks = [local_peaks(scores) for scores in raw_scores]
        thresholds[key] = choose_thresholds(validation_truth, peaks)
        results[key] = {
            "validation": metrics(validation_truth, peaks, thresholds[key]),
            "thresholds": threshold_record(thresholds[key]),
        }
    preferred = max(results, key=lambda key: results[key]["validation"]["macro_f1"])

    # Freeze the routes, preferred model, and thresholds before scoring the fresh test graphs.
    events, no_events = fresh_test_splits()
    test_graphs = events + no_events
    test_truth = [graph.labels for graph in test_graphs]
    for key, raw_scores in score_models(reference, enhanced, test_graphs).items():
        peaks = [local_peaks(scores) for scores in raw_scores]
        results[key]["test"] = metrics(test_truth, peaks, thresholds[key])
        results[key]["no_event_test"] = metrics(test_truth[len(events):], peaks[len(events):], thresholds[key])
    return results, preferred, thresholds["long_range"]


def print_results(results, preferred):
    print("\nFresh mixed test set")
    print(f"{'Detector':25} {'Overall':>8} {'Macro':>7} {'Drop':>7} {'Spike':>7} "
          f"{'Slope':>7} {'Flat':>7} {'False / graph':>14} {'No-event false':>14}")
    for key, row in results.items():
        test = row["test"]
        classes = " ".join(f"{test['per_class'][name]['f1']:>7.3f}" for name in EVENT_NAMES[1:])
        print(f"{NAMES[key]:25} {test['f1']:>8.3f} {test['macro_f1']:>7.3f} {classes} "
              f"{test['false_alerts_per_graph']:>14.3f} {row['no_event_test']['false_alerts']:>14}")
    print(f"Selected by validation macro F1: {NAMES[preferred]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "results/checkpoints/gru_change_point_negatives.pt")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "results/checkpoints/gru_long_range.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "results/all_event_results.json")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Epochs and CPU threads must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    if not args.reference.is_file():
        parser.error("Run run_improvements.py --negative-training to produce the reference GRU.")
    if args.reference.resolve() == args.checkpoint.resolve():
        parser.error("The reference and new checkpoint must use different paths.")
    torch.set_num_threads(args.threads)
    reference, _ = load_checkpoint(args.reference, args.device)
    if not reference.use_change_points or reference.use_long_range:
        parser.error("Use the no-event change-point GRU as the reference.")
    train, validation, _ = generate_splits(TRAIN_SEED)
    negative_validation, _ = generate_negative_splits(TRAIN_SEED)
    enhanced, history = train_detector(
        train, validation, "gru", epochs=args.epochs, batch_size=32, hidden_size=32, seed=TRAIN_SEED,
        device=args.device, use_change_points=True, use_long_range=True,
        negative_train=generate_negative_training(TRAIN_SEED),
    )
    results, preferred, long_thresholds = benchmark_models(reference, enhanced, validation, negative_validation)
    payload = {
        "training_seed": TRAIN_SEED, "fresh_test_seed": FRESH_TEST_SEED,
        "fresh_test_event_graphs": FRESH_TEST_SIZE, "fresh_test_no_event_graphs": FRESH_TEST_SIZE,
        "tolerance": TOLERANCE, "epochs": args.epochs, "device": args.device,
        "long_range_validation_loss": history, "long_range_best_epoch": history.index(min(history)) + 1,
        "selected_by_validation": preferred, "names": NAMES, "models": results,
    }
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_config": {
            "kind": "gru", "hidden_size": 32, "bidirectional": True,
            "use_change_points": True, "use_long_range": True,
        },
        "state_dict": {name: tensor.cpu() for name, tensor in enhanced.state_dict().items()},
        "thresholds": torch.from_numpy(long_thresholds),
    }, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_results(results, preferred)


if __name__ == "__main__":
    main()
