"""Train a slope scorer with matched pairs while protecting the other alerts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .all_events import ROOT, TRAIN_SEED, combine_scores, hybrid_scores
from .baselines import derivative_scores
from .benchmark import PEAK_RADIUS, TOLERANCE, decode, local_peaks
from .data import EVENT_NAMES, generate_negative_splits, generate_negative_training, generate_slope_pairs, generate_splits
from .evaluation import evaluate, match_events
from .focused_alerts import read_thresholds
from .recurrent import SLOPE_EVENT, event_scores, feature_scores, graph_features, load_checkpoint, train_detector


AUDIT_SEED = 4220
CONTRAST_AUDIT_SEED = 4221
EXTENDED_CALIBRATION_SEED = 4222
EXTENDED_AUDIT_SEED = 4223
AUDIT_SIZE = 600
TARGET_RECALL = 0.30
PAIR_WEIGHTS = (0.5, 1.0)


def isolate_slope(scores, reference_predictions):
    """Exclude candidates close enough to compete with a protected alert."""
    peaks = local_peaks(np.asarray(scores)[:, None])[:, 0]
    for step in np.flatnonzero((reference_predictions > 0) & (reference_predictions != SLOPE_EVENT)):
        peaks[max(0, step - PEAK_RADIUS):step + PEAK_RADIUS + 1] = 0
    return peaks


def slope_peaks(previous, paired, reference_predictions, pair_weight):
    column = SLOPE_EVENT - 1
    return [isolate_slope((1 - pair_weight) * old[:, column] + pair_weight * new[:, column], protected)
            for old, new, protected in zip(previous, paired, reference_predictions, strict=True)]


def replace_slopes(reference_predictions, peaks, cutoff):
    predictions = []
    for original, evidence in zip(reference_predictions, peaks, strict=True):
        labels = np.where(original == SLOPE_EVENT, 0, original)
        labels[(labels == 0) & (evidence >= cutoff)] = SLOPE_EVENT
        predictions.append(labels)
    return predictions


def predict_with_matched_slopes(reference, paired, graphs, thresholds, cutoff, weight):
    old_scores = hybrid_scores(reference, graphs)
    previous = [decode(local_peaks(scores), thresholds) for scores in old_scores]
    peaks = slope_peaks(old_scores, event_scores(paired, graphs), previous, weight)
    return previous, replace_slopes(previous, peaks, cutoff)


def choose_slope_cutoff(truth, peaks, false_budget, *, no_event_start=None, no_event_budget=None):
    true_steps = [np.flatnonzero(labels == SLOPE_EVENT) for labels in truth]
    count = sum(map(len, true_steps))
    values = np.sort(np.concatenate(peaks))
    candidates = values[-(count + false_budget):] if count else []
    best = (0, 0, float("inf"))
    for cutoff in np.unique(candidates):
        if cutoff <= 0:
            continue
        alerts = [np.flatnonzero(evidence >= cutoff) for evidence in peaks]
        if no_event_budget is not None and sum(map(len, alerts[no_event_start:])) > no_event_budget:
            continue
        hits = sum(match_events(actual, predicted, TOLERANCE)[0]
                   for actual, predicted in zip(true_steps, alerts, strict=True))
        false = sum(map(len, alerts)) - hits
        if false <= false_budget:
            best = max(best, (hits, -false, float(cutoff)))
    return best


def choose_scorer(truth, old_scores, paired_scores, reference_predictions, budget):
    # Select the probability mix and threshold together on validation only.
    options = []
    for weight in PAIR_WEIGHTS:
        peaks = slope_peaks(old_scores, paired_scores, reference_predictions, weight)
        hits, negative_false, cutoff = choose_slope_cutoff(truth, peaks, budget)
        options.append((hits, negative_false, weight, cutoff))
    return max(options)


def measured(truth, predictions, no_event_start):
    result = evaluate(truth, predictions, tolerance=TOLERANCE)
    result["macro_f1"] = float(np.mean([value["f1"] for value in result["per_class"].values()]))
    result["false_alerts"] = result["predicted_events"] - result["matches"]
    result["no_event_alerts"] = sum(int(np.count_nonzero(labels)) for labels in predictions[no_event_start:])
    return result


def acceptance(before, after):
    protected = all(before["per_class"][name] == after["per_class"][name]
                    for name in EVENT_NAMES[1:] if name != "slope change")
    original = before["per_class"]["slope change"]
    candidate = after["per_class"]["slope change"]
    accepted = (protected and candidate["recall"] >= max(TARGET_RECALL, original["recall"])
                and after["false_alerts"] <= before["false_alerts"]
                and after["no_event_alerts"] <= before["no_event_alerts"])
    return accepted, protected


def audit_splits(seed=AUDIT_SEED):
    _, _, events = generate_splits(seed, sizes=(0, 0, AUDIT_SIZE))
    _, controls = generate_negative_splits(seed, size=AUDIT_SIZE)
    return events, controls


def compare_calibration(reference, augmented, contrast, thresholds):
    """Select among frozen matched-pair models using a larger calibration sample."""
    def score(seed):
        events, controls = audit_splits(seed)
        graphs = events + controls
        truth = [graph.labels for graph in graphs]
        features = [graph_features(graph, use_change_points=True, use_long_range=True) for graph in graphs]
        raw = combine_scores([derivative_scores(graph) for graph in graphs], feature_scores(reference, features))
        original = [decode(local_peaks(evidence), thresholds) for evidence in raw]
        first = feature_scores(augmented, features)
        second = feature_scores(contrast, features)
        return truth, raw, original, {"augmentation": first, "contrast": second,
                                     "ensemble": [(a + b) / 2 for a, b in zip(first, second, strict=True)]}

    truth, scores, previous, candidates = score(EXTENDED_CALIBRATION_SEED)
    calibration_before = measured(truth, previous, AUDIT_SIZE)
    reference_slope = calibration_before["per_class"]["slope change"]
    false_cap = reference_slope["predicted_events"] - reference_slope["matches"]
    no_event_cap = sum(int(np.count_nonzero(labels == SLOPE_EVENT)) for labels in previous[AUDIT_SIZE:])
    options = {}
    for name, candidate in candidates.items():
        options[name] = max((*choose_slope_cutoff(truth, slope_peaks(scores, candidate, previous, weight), false_cap,
                                                no_event_start=AUDIT_SIZE, no_event_budget=no_event_cap), weight)
                            for weight in (0.25, 0.5, 0.75, 1.0))
    selected = max(options, key=options.get)
    _, _, cutoff, weight = options[selected]
    peaks = slope_peaks(scores, candidates[selected], previous, weight)
    calibration_after = measured(truth, replace_slopes(previous, peaks, cutoff), AUDIT_SIZE)

    truth, scores, previous, candidates = score(EXTENDED_AUDIT_SEED)
    peaks = slope_peaks(scores, candidates[selected], previous, weight)
    audit_before = measured(truth, previous, AUDIT_SIZE)
    audit_after = measured(truth, replace_slopes(previous, peaks, cutoff), AUDIT_SIZE)
    accepted, protected = acceptance(audit_before, audit_after)
    return {
        "calibration_seed": EXTENDED_CALIBRATION_SEED, "audit_seed": EXTENDED_AUDIT_SEED,
        "target_slope_recall": TARGET_RECALL, "graphs_per_group": AUDIT_SIZE,
        "selected": {"model": selected, "weight": weight, "threshold": cutoff if np.isfinite(cutoff) else None},
        "reference": {"calibration": calibration_before, "audit": audit_before},
        "paired": {"calibration": calibration_after, "audit": audit_after},
        "accepted": accepted, "other_class_metrics_identical": protected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, help="Override the training length (12 for augmentation, 6 for contrast).")
    parser.add_argument("--pairs", type=int, default=360)
    parser.add_argument("--threads", type=int, default=2)
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--contrast", action="store_true", help="Fine-tune with an explicit matched-pair margin loss.")
    method.add_argument("--recalibrate", action="store_true", help="Compare both saved pair models on a larger calibration sample.")
    parser.add_argument("--output", type=Path, help="Override the output report path.")
    parser.add_argument("--checkpoint", type=Path, help="Override the candidate checkpoint path.")
    args = parser.parse_args()
    duration = args.epochs if args.epochs is not None else (6 if args.contrast else 12)
    if min(duration, args.pairs, args.threads) < 1:
        parser.error("Epochs, pairs, and CPU threads must be positive.")
    root = ROOT / "results"
    source = root / "checkpoints/gru_long_range.pt"
    calibration = root / "alert_reliability.json"
    archive = root / "experiments"
    output = args.output or archive / ("paired_slope_contrast_results.json" if args.contrast else "paired_slope_results.json")
    checkpoint = args.checkpoint or archive / "checkpoints" / ("gru_slope_contrast.pt" if args.contrast else "gru_slope_pairs.pt")
    audit_seed = CONTRAST_AUDIT_SEED if args.contrast else AUDIT_SEED
    if not (source.is_file() and calibration.is_file()):
        parser.error("Run the all-event and alert-reliability benchmarks first.")
    if checkpoint.resolve() == source.resolve():
        parser.error("The candidate checkpoint must use a different path from the reference.")
    torch.set_num_threads(args.threads)
    reference, _ = load_checkpoint(source)
    prior = json.loads(calibration.read_text(encoding="utf-8"))
    thresholds = read_thresholds(prior["profiles"][prior["demo_profile"]]["thresholds"])
    if args.recalibrate:
        paths = [archive / "checkpoints" / name for name in ("gru_slope_pairs.pt", "gru_slope_contrast.pt")]
        if not all(path.is_file() for path in paths):
            parser.error("Train both paired slope variants before recalibrating.")
        augmented, contrast = [load_checkpoint(path)[0] for path in paths]
        result = compare_calibration(reference, augmented, contrast, thresholds)
        output = args.output or archive / "paired_slope_calibration_results.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for key in ("calibration", "audit"):
            for model in ("reference", "paired"):
                row = result[model][key]
                slope = row["per_class"]["slope change"]
                print(f"{key} {model}: {slope['matches']}/{slope['true_events']} slope matches, "
                      f"{row['false_alerts']} total false alerts, {row['no_event_alerts']} on no-event graphs")
        print(f"Acceptance target met: {result['accepted']}.")
        return
    train, validation, _ = generate_splits(TRAIN_SEED)
    negative_validation, _ = generate_negative_splits(TRAIN_SEED)
    validation_graphs = validation + negative_validation
    truth = [graph.labels for graph in validation_graphs]
    old_scores = hybrid_scores(reference, validation_graphs)
    old_predictions = [decode(local_peaks(scores), thresholds) for scores in old_scores]
    reference_validation = measured(truth, old_predictions, len(validation))
    original_slope = reference_validation["per_class"]["slope change"]
    budget = original_slope["predicted_events"] - original_slope["matches"]
    features = [graph_features(graph, use_change_points=True, use_long_range=True) for graph in validation_graphs]
    epochs = []

    def validation_rank(model, epoch):
        hits, negative_false, weight, cutoff = choose_scorer(
            truth, old_scores, feature_scores(model, features), old_predictions, budget,
        )
        epochs.append({"epoch": epoch, "slope_matches": hits, "false_slope_alerts": -negative_false,
                       "pair_weight": weight, "threshold": cutoff if np.isfinite(cutoff) else None})
        print(f"  Slope validation: {hits}/{original_slope['true_events']} matched, {-negative_false} false alerts", flush=True)
        return hits, negative_false

    model, losses = train_detector(
        train, validation, "gru", epochs=duration, batch_size=32, hidden_size=32, seed=TRAIN_SEED,
        device="cpu", use_change_points=True, use_long_range=True, negative_train=generate_negative_training(TRAIN_SEED),
        slope_pairs=generate_slope_pairs(args.pairs, TRAIN_SEED), validation_rank=validation_rank,
        pair_loss_weight=0.2 if args.contrast else 0,
        initial_state=reference.state_dict() if args.contrast else None,
    )
    selection = next(row for row in epochs if row["epoch"] == model.best_epoch)
    cutoff = selection["threshold"] if selection["threshold"] is not None else np.inf
    weight = selection["pair_weight"]
    paired_validation_peaks = slope_peaks(old_scores, feature_scores(model, features), old_predictions, weight)
    validation_predictions = replace_slopes(old_predictions, paired_validation_peaks, cutoff)

    # The training, checkpoint, mix and cutoff are fixed before generating the fresh audit.
    events, no_events = audit_splits(audit_seed)
    graphs = events + no_events
    audit_truth = [graph.labels for graph in graphs]
    reference_predictions, predictions = predict_with_matched_slopes(reference, model, graphs, thresholds, cutoff, weight)
    audit_before = measured(audit_truth, reference_predictions, len(events))
    audit_after = measured(audit_truth, predictions, len(events))
    before = audit_before["per_class"]["slope change"]
    after = audit_after["per_class"]["slope change"]
    accepted, protected = acceptance(audit_before, audit_after)
    payload = {
        "pairs": args.pairs, "training_seed": TRAIN_SEED, "audit_seed": audit_seed,
        "method": "matched-pair fine-tuning" if args.contrast else "matched pairs with cross-entropy",
        "audit_event_graphs": AUDIT_SIZE, "audit_no_event_graphs": AUDIT_SIZE,
        "target_slope_recall": TARGET_RECALL, "validation_slope_false_budget": budget,
        "scoring_tolerance": TOLERANCE, "selected": selection, "validation_epochs": epochs,
        "validation_loss": losses, "accepted": accepted, "other_class_metrics_identical": protected,
        "reference": {"validation": reference_validation, "audit": audit_before},
        "paired": {"validation": measured(truth, validation_predictions, len(validation)), "audit": audit_after},
    }
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_config": {"kind": "gru", "hidden_size": 32, "bidirectional": True,
                         "use_change_points": True, "use_long_range": True},
        "state_dict": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
        "thresholds": torch.tensor([np.inf, np.inf, cutoff, np.inf], dtype=torch.float64),
        "slope_pair_weight": weight,
    }, checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Reference slope recall {before['recall']:.3f} ({before['matches']}/{before['true_events']})")
    print(f"Paired slope recall     {after['recall']:.3f} ({after['matches']}/{after['true_events']})")
    print(f"False alerts across all classes {audit_before['false_alerts']} -> {audit_after['false_alerts']}")
    print(f"No-event alerts {audit_before['no_event_alerts']} -> {audit_after['no_event_alerts']}")
    print(f"Other event metrics unchanged: {protected}. Acceptance target met: {accepted}.")


if __name__ == "__main__":
    main()
