"""Prepare listening examples with the validation-selected alert policy."""

import json

import numpy as np

from .benchmark import TOLERANCE, decode, local_peaks
from .data import EVENT_NAMES, generate_split
from .focused_alerts import FOCUSED_EVENTS, read_thresholds


def focused_examples(project, originals):
    path = project / "results/experiments/improvement_results.json"
    if not path.is_file():
        raise FileNotFoundError("Run run_improvements.py before generating the focused demo.")
    benchmark = json.loads(path.read_text(encoding="utf-8"))
    model_key = benchmark["preferred_model"]
    thresholds = read_thresholds(benchmark["models"][model_key]["focused"]["thresholds"])
    familiar = [originals[event] for event in FOCUSED_EVENTS]
    candidates = [graph for graph in generate_split(150, seed=4214) if graph.labels.max() in FOCUSED_EVENTS]
    controls = generate_split(60, seed=4215, inject_event=False)
    graphs = familiar + candidates + controls

    if model_key == "derivative":
        from .baselines import derivative_scores

        scores = [derivative_scores(graph) for graph in graphs]
    elif model_key == "change_point":
        from .change_points import change_point_scores

        scores = [change_point_scores(graph) for graph in graphs]
    else:
        import torch

        from .recurrent import event_scores, load_checkpoint

        torch.set_num_threads(2)
        model, _ = load_checkpoint(project / "results/checkpoints" / f"{model_key}.pt")
        scores = event_scores(model, graphs)
    predictions = [decode(local_peaks(points), thresholds) for points in scores]

    examples = [(f"{EVENT_NAMES[event].capitalize()} (original example)", graph, labels)
                for event, graph, labels in zip(FOCUSED_EVENTS, familiar, predictions[:len(familiar)], strict=True)]
    pairs = list(zip(graphs[len(familiar):], predictions[len(familiar):], strict=True))
    for event in FOCUSED_EVENTS:
        for graph, labels in pairs[:len(candidates)]:
            onset = np.flatnonzero(graph.labels == event)
            if onset.size and np.any(np.abs(np.flatnonzero(labels == event) - onset[0]) <= TOLERANCE):
                name = f"{EVENT_NAMES[event].capitalize()} (selected match)"
                examples.append((name, graph, labels))
                break
    control_pairs = pairs[len(candidates):]
    for expected_alert, label in [(False, "No injected event (quiet example)"),
                                  (True, "No injected event (false alert example)")]:
        for graph, labels in control_pairs:
            if bool(labels.any()) == expected_alert:
                examples.append((label, graph, labels))
                break

    return benchmark["model_names"][model_key], examples


def reliable_examples(project, originals):
    from .all_events import hybrid_scores
    from .recurrent import load_checkpoint
    import torch

    path = project / "results/alert_reliability.json"
    if not path.is_file():
        raise FileNotFoundError("Run python -m audio_graph_reader.alert_reliability before generating the reliability demo.")
    report = json.loads(path.read_text(encoding="utf-8"))
    profile = report["demo_profile"]
    profiles = report["profiles"]
    reference = read_thresholds(profiles["reference"]["thresholds"])
    calibrated = read_thresholds(profiles[profile]["thresholds"])
    familiar = [graph for _, graph in sorted(originals.items())]
    candidates = generate_split(160, seed=4218)
    controls = generate_split(100, seed=4219, inject_event=False)
    graphs = familiar + candidates + controls
    torch.set_num_threads(2)
    model, _ = load_checkpoint(project / "results/checkpoints/gru_long_range.pt")
    peaks = [local_peaks(scores) for scores in hybrid_scores(model, graphs)]
    rows = [(graph, decode(points, calibrated), decode(points, reference))
            for graph, points in zip(graphs, peaks, strict=True)]

    def caught(graph, labels):
        onset = np.flatnonzero(graph.labels)[0]
        return bool(np.any(labels[max(0, onset - TOLERANCE):onset + TOLERANCE + 1] == graph.labels[onset]))

    examples = [(f"{EVENT_NAMES[graph.labels.max()].capitalize()} (original example)", graph, labels, original)
                for graph, labels, original in rows[:len(familiar)]]
    event_rows = rows[len(familiar):len(familiar) + len(candidates)]
    for graph, labels, _ in rows[:len(familiar)]:
        event = graph.labels.max()
        if not caught(graph, labels):
            match = next((row for row in event_rows if row[0].labels.max() == event and caught(row[0], row[1])), None)
            if match is not None:
                examples.append((f"{EVENT_NAMES[event].capitalize()} (selected match)", *match))
    silent_slopes = [row for row in event_rows if row[0].labels.max() == 3 and not row[1].any()]
    missed = next((row for row in silent_slopes if caught(row[0], row[2])), None)
    if missed is not None:
        examples.append(("Slope change (correct alert removed)", *missed))
    elif silent_slopes:
        examples.append(("Slope change (missed by the calibrated model)", *silent_slopes[0]))
    control_rows = rows[len(familiar) + len(candidates):]
    quiet = next((row for row in control_rows if not row[1].any() and row[2].any()), None)
    if quiet is not None:
        examples.append(("No injected event (false alert removed)", *quiet))
    residual_false = next((row for row in control_rows if row[1].any()), None)
    if residual_false is not None:
        examples.append(("No injected event (false alert remains)", *residual_false))
    return report["model"], profile, examples
