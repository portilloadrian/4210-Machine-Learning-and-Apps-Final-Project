"""Run controlled training experiments and benchmark selective alerts for subtle events."""

import argparse
from functools import partial
import json
from pathlib import Path

import torch

from audio_graph_reader.baselines import derivative_scores
from audio_graph_reader.benchmark import TOLERANCE, choose_thresholds, local_peaks
from audio_graph_reader.change_points import change_point_scores
from audio_graph_reader.data import generate_negative_splits, generate_negative_training, generate_splits
from audio_graph_reader.focused_alerts import (
    BETA, FALSE_ALERT_BUDGET, FOCUSED_EVENTS, alert_metrics, choose_focused_thresholds, read_thresholds, threshold_record,
)
from audio_graph_reader.recurrent import SLOPE_RANK_WEIGHT, event_scores, load_checkpoint, train_detector


ROOT = Path(__file__).resolve().parent
SEED = 4210
NAMES = {
    "derivative": "Derivative rules",
    "change_point": "Change-point rules",
    "gru": "Original GRU",
    "gru_change_point": "GRU with change-point features",
    "gru_change_point_negatives": "GRU with no-event training",
    "gru_change_point_ranked": "GRU with slope ranking loss",
}


def benchmark(score, validation, test, negative_validation, negative_test):
    validation_truth, test_truth, negative_validation_truth, negative_test_truth = (
        [graph.labels for graph in split] for split in (validation, test, negative_validation, negative_test)
    )
    validation_peaks, test_peaks, negative_validation_peaks, negative_test_peaks = (
        [local_peaks(scores) for scores in score(split)] for split in (validation, test, negative_validation, negative_test)
    )
    standard = choose_thresholds(validation_truth, validation_peaks)
    mixed_validation = validation_truth + negative_validation_truth
    mixed_peaks = validation_peaks + negative_validation_peaks
    focused = choose_focused_thresholds(mixed_validation, mixed_peaks)
    return {
        "standard": {
            "thresholds": threshold_record(standard),
            "validation": alert_metrics(validation_truth, validation_peaks, standard),
            "test": alert_metrics(test_truth, test_peaks, standard),
            "eventless_test": alert_metrics(negative_test_truth, negative_test_peaks, standard),
        },
        "focused": {
            "thresholds": threshold_record(focused),
            "validation": alert_metrics(mixed_validation, mixed_peaks, focused, focused=True),
            "test": alert_metrics(test_truth + negative_test_truth, test_peaks + negative_test_peaks, focused, focused=True),
            "eventless_test": alert_metrics(negative_test_truth, negative_test_peaks, focused, focused=True),
        },
    }


def print_results(results, preferred):
    print("\nStandard test (150 graphs, all four event classes)")
    for key, result in results.items():
        metrics = result["standard"]["test"]
        classes = metrics["per_class"]
        print(f"{NAMES[key]:31} F1 {metrics['f1']:.3f} | slope {classes['slope change']['f1']:.3f} | "
              f"flatline {classes['flatline']['f1']:.3f} | false alerts/graph {metrics['false_alerts_per_graph']:.3f}")
    print("\nFocused test (150 event graphs + 150 eventless graphs, subtle alerts only)")
    for key, result in results.items():
        metrics = result["focused"]["test"]
        eventless = result["focused"]["eventless_test"]
        print(f"{NAMES[key]:31} {metrics['matches']:2}/{metrics['true_events']} matched from "
              f"{metrics['predicted_events']:2} alerts | precision {metrics['precision']:.3f} | "
              f"false alerts/graph {metrics['false_alerts_per_graph']:.3f} | {eventless['false_alerts']} eventless alerts")
    print(f"Highest focused validation F0.5: {NAMES[preferred]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--negative-training", action="store_true", help="Compare GRUs with and without no-event training graphs.")
    experiment.add_argument("--rank-slope", action="store_true", help="Train against high-scoring false slope peaks.")
    parser.add_argument("--reference", type=Path, help="Override the reference GRU checkpoint.")
    parser.add_argument("--output", type=Path, help="Override the results JSON path.")
    parser.add_argument("--checkpoint", type=Path, help="Override the new GRU checkpoint path.")
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Epochs and CPU threads must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    reference_key, model_key, output_name = ("gru", "gru_change_point", "improvement_results")
    if args.negative_training:
        reference_key, model_key, output_name = ("gru_change_point", "gru_change_point_negatives", "negative_training_results")
    if args.rank_slope:
        reference_key, model_key, output_name = ("gru_change_point_negatives", "gru_change_point_ranked", "slope_ranking_results")
    uses_negatives = args.negative_training or args.rank_slope
    reference_path = args.reference or ROOT / "results/checkpoints" / f"{reference_key}.pt"
    results_dir = ROOT / "results"
    checkpoint_dir = results_dir / ("experiments/checkpoints" if args.rank_slope else "checkpoints")
    checkpoint_path = args.checkpoint or checkpoint_dir / f"{model_key}.pt"
    output_path = args.output or results_dir / "experiments" / f"{output_name}.json"
    if not reference_path.is_file():
        prerequisite = {
            "gru": "run_recurrent.py with --checkpoint-dir",
            "gru_change_point": "run_improvements.py",
            "gru_change_point_negatives": "run_improvements.py --negative-training",
        }[reference_key]
        parser.error(f"Reference checkpoint is missing at {reference_path}. Run {prerequisite} first.")
    if checkpoint_path.resolve() == reference_path.resolve():
        parser.error("Save the experiment checkpoint to a different path from the reference.")
    torch.set_num_threads(args.threads)
    original, _ = load_checkpoint(reference_path, args.device)
    if original.use_change_points != uses_negatives:
        parser.error(f"Use the corresponding reference checkpoint for {NAMES[reference_key]}.")
    train, validation, test = generate_splits(SEED)
    negative_validation, negative_test = generate_negative_splits(SEED)
    negative_train = generate_negative_training(SEED) if uses_negatives else []
    enhanced, history = train_detector(
        train, validation, "gru", epochs=args.epochs, batch_size=32, hidden_size=32, seed=SEED,
        device=args.device, use_change_points=True, negative_train=negative_train,
        slope_teacher=original if args.rank_slope else None,
    )
    models = {} if uses_negatives else {
        "derivative": lambda graphs: [derivative_scores(graph) for graph in graphs],
        "change_point": lambda graphs: [change_point_scores(graph) for graph in graphs],
    }
    models[reference_key] = partial(event_scores, original)
    models[model_key] = partial(event_scores, enhanced)
    results = {key: benchmark(score, validation, test, negative_validation, negative_test)
               for key, score in models.items()}
    results[model_key]["validation_loss"] = history
    results[model_key]["best_epoch"] = history.index(min(history)) + 1
    results[model_key]["parameters"] = sum(item.numel() for item in enhanced.parameters())
    preferred = max(results, key=lambda key: results[key]["focused"]["validation"]["f0_5"])
    payload = {
        "seed": SEED, "tolerance": TOLERANCE, "device": args.device, "epochs": args.epochs,
        "focused_events": FOCUSED_EVENTS, "beta": BETA, "validation_false_alert_budget_per_graph": FALSE_ALERT_BUDGET,
        "preferred_model": preferred, "model_names": {key: NAMES[key] for key in results}, "models": results,
        "event_training_graphs": len(train), "no_event_training_graphs": len(negative_train),
        "slope_rank_loss_weight": SLOPE_RANK_WEIGHT if args.rank_slope else 0,
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_config": {"kind": "gru", "hidden_size": 32, "bidirectional": True, "use_change_points": True},
        "state_dict": {name: tensor.cpu() for name, tensor in enhanced.state_dict().items()},
        "thresholds": torch.from_numpy(read_thresholds(results[model_key]["standard"]["thresholds"])),
    }, checkpoint_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_results(results, preferred)


if __name__ == "__main__":
    main()
