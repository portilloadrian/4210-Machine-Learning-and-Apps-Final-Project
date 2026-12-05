"""Calibrate all-event alert thresholds under a shared false-alert budget."""

import argparse
import json
from math import floor
from pathlib import Path

import numpy as np
import torch

from .all_events import ROOT, TRAIN_SEED, hybrid_scores, metrics
from .benchmark import TOLERANCE, local_peaks
from .data import EVENT_NAMES, generate_negative_splits, generate_splits
from .evaluation import match_events
from .focused_alerts import read_thresholds, threshold_record
from .recurrent import load_checkpoint


BUDGETS = (0.05, 0.10, 0.15)
AUDIT_SEED = 4217
AUDIT_SIZE = 300


def class_options(truth, peaks, event, max_false):
    """Keep the best F1 and threshold for each attainable false-alert count."""
    column = event - 1
    true_steps = [np.flatnonzero(labels == event) for labels in truth]
    true_count = sum(map(len, true_steps))
    options = {0: (0.0, np.inf)}
    if not true_count:
        return options
    values = np.sort(np.concatenate([row[:, column] for row in peaks]))
    # More alerts than true events plus the budget cannot meet the limit.
    candidates = values[-(true_count + max_false):]
    for threshold in np.unique(candidates[candidates > 0]):
        labels = [np.flatnonzero(row[:, column] >= threshold) for row in peaks]
        alerts = sum(map(len, labels))
        matches = sum(match_events(actual, predicted, TOLERANCE)[0]
                      for actual, predicted in zip(true_steps, labels, strict=True))
        false = alerts - matches
        if false <= max_false:
            option = (2 * matches / (true_count + alerts), float(threshold))
            options[false] = max(option, options.get(false, (0.0, np.inf)))
    return options


def allocate_thresholds(options, max_false):
    """Choose a threshold per class to maximize their F1 sum within the shared limit."""
    reachable = {0: (0.0, ())}
    for event_options in options:
        updated = {}
        for used, (score, thresholds) in reachable.items():
            for false, (class_f1, threshold) in event_options.items():
                count = used + false
                candidate = (score + class_f1, (*thresholds, threshold))
                if count <= max_false and (count not in updated or candidate > updated[count]):
                    updated[count] = candidate
        reachable = updated
    _, (_, thresholds) = max(reachable.items(), key=lambda item: (item[1][0], -item[0]))
    return np.array(thresholds)


def audit_splits():
    _, _, events = generate_splits(AUDIT_SEED, sizes=(0, 0, AUDIT_SIZE))
    _, no_events = generate_negative_splits(AUDIT_SEED, size=AUDIT_SIZE)
    return events, no_events


def evaluate_profiles(model, reference):
    _, validation, _ = generate_splits(TRAIN_SEED)
    negative_validation, _ = generate_negative_splits(TRAIN_SEED)
    validation += negative_validation
    truth = [graph.labels for graph in validation]
    peaks = [local_peaks(scores) for scores in hybrid_scores(model, validation)]
    max_false = floor(BUDGETS[-1] * len(validation))
    options = [class_options(truth, peaks, event, max_false) for event in range(1, len(EVENT_NAMES))]
    thresholds = {"reference": reference}
    profiles = {"reference": {"validation_false_alert_budget": None}}
    for budget in BUDGETS:
        key = f"{budget:.2f}"
        limit = floor(budget * len(validation))
        thresholds[key] = allocate_thresholds(options, limit)
        profiles[key] = {"validation_false_alert_budget": budget}

    for key, cutoff in thresholds.items():
        profiles[key]["thresholds"] = threshold_record(cutoff)
        profiles[key]["validation"] = metrics(truth, peaks, cutoff)
    # Prefer the middle budget for playback, with a looser fallback if a class goes silent.
    demo = next((key for key in ("0.10", "0.15") if all(
        row["matches"] for row in profiles[key]["validation"]["per_class"].values()
    )), "reference")

    events, no_events = audit_splits()
    audit_truth = [graph.labels for graph in events + no_events]
    audit_peaks = [local_peaks(scores) for scores in hybrid_scores(model, events + no_events)]
    for key, cutoff in thresholds.items():
        profiles[key]["audit"] = metrics(audit_truth, audit_peaks, cutoff)
        profiles[key]["no_event_audit"] = metrics(audit_truth[len(events):], audit_peaks[len(events):], cutoff)
    return profiles, demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/alert_reliability.json")
    args = parser.parse_args()
    results_dir = ROOT / "results"
    model_path = results_dir / "checkpoints/gru_long_range.pt"
    benchmark_path = results_dir / "all_event_results.json"
    if not (model_path.is_file() and benchmark_path.is_file()):
        parser.error("Run python -m audio_graph_reader.all_events first.")
    previous = json.loads(benchmark_path.read_text(encoding="utf-8"))
    reference = read_thresholds(previous["models"]["hybrid_long_range"]["thresholds"])
    torch.set_num_threads(2)
    model, _ = load_checkpoint(model_path)
    profiles, demo = evaluate_profiles(model, reference)
    payload = {
        "model": "Rules + long-range GRU", "audit_seed": AUDIT_SEED, "tolerance": TOLERANCE,
        "audit_event_graphs": AUDIT_SIZE, "audit_no_event_graphs": AUDIT_SIZE,
        "demo_profile": demo, "profiles": profiles,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("Independent mixed audit (300 event graphs + 300 no-event graphs)")
    for key, row in profiles.items():
        audit = row["audit"]
        print(f"{key:9} | {audit['matches']:3}/{audit['true_events']} matches | precision {audit['precision']:.3f} "
              f"| macro F1 {audit['macro_f1']:.3f} | false/graph {audit['false_alerts_per_graph']:.3f} "
              f"| {row['no_event_audit']['false_alerts']} no-event alerts")
    print(f"Playback profile selected on validation: {demo}")


if __name__ == "__main__":
    main()
