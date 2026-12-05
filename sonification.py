"""Render a graph's shape as a WAV, optionally with labeled event cues."""

import argparse
import json
from pathlib import Path
import wave

import numpy as np

from audio_graph_reader.data import EVENT_NAMES, generate_graph


SAMPLE_RATE = 24_000
# Each cue is a sequence of (frequency in Hz, duration in seconds) notes.
# A zero frequency inserts a pause.
EVENT_CUES = {
    1: ((1250, 0.09), (850, 0.09)),  # sharp drop
    2: ((1600, 0.07),),              # spike
    3: ((850, 0.09), (1250, 0.09)),  # slope change
    4: ((950, 0.07), (0, 0.05), (950, 0.07)),  # flatline
}


def fade(samples, seconds):
    """Fade both ends of a sound to reduce clicks at its boundaries."""
    count = min(round(seconds * SAMPLE_RATE), len(samples) // 2)
    if count:
        ramp = np.linspace(0, 1, count)
        samples[:count] *= ramp
        samples[-count:] *= ramp[::-1]


def render_wav(path, graph, event_labels=None, *, duration=6.0):
    """Write PCM WAV and return a list of (cue time in seconds, event ID)."""
    x, y = np.asarray(graph.x, dtype=float), np.asarray(graph.y, dtype=float)
    if (x.ndim != 1 or x.shape != y.shape or x.size < 2
            or not (np.isfinite(x).all() and np.isfinite(y).all())
            or not (np.diff(x) > 0).all()):
        raise ValueError("Use finite x and y sequences of equal length with increasing x.")
    if not np.isfinite(duration) or duration < 1 / SAMPLE_RATE:
        raise ValueError("Playback duration must be finite and at least one audio sample.")
    if event_labels is None:
        event_labels = np.zeros(x.shape, dtype=int)
    labels = np.asarray(event_labels)
    if labels.shape != x.shape or not np.isin(labels, np.arange(len(EVENT_NAMES))).all():
        raise ValueError("Use one event ID from 0 through 4 per graph point.")

    point_times = duration * (x - x[0]) / (x[-1] - x[0])
    sample_times = np.arange(round(duration * SAMPLE_RATE)) / SAMPLE_RATE
    y_range = np.ptp(y)
    relative_y = (y - y.min()) / y_range if y_range else np.full_like(y, 0.5)
    # Interpolate in pitch space, then accumulate phase for one continuous tone.
    frequency = 180 * 4 ** np.interp(sample_times, point_times, relative_y)
    phase = 2 * np.pi * np.cumsum(frequency) / SAMPLE_RATE
    graph_audio = 0.3 * np.sin(phase)
    fade(graph_audio, 0.015)

    # Leave room for a complete cue even at the last graph point.
    audio = np.pad(graph_audio, (0, round(0.20 * SAMPLE_RATE)))
    cue_audio = np.zeros_like(audio)
    cues = []
    for step in np.flatnonzero(labels):
        event_id = int(labels[step])
        cue_time = float(point_times[step])
        cues.append((cue_time, event_id))
        start = round(cue_time * SAMPLE_RATE)
        for hz, seconds in EVENT_CUES[event_id]:
            count = round(seconds * SAMPLE_RATE)
            note = np.sin(2 * np.pi * hz * np.arange(count) / SAMPLE_RATE)
            fade(note, 0.007)
            cue_audio[start:start + count] += 0.4 * note
            start += count

    # A bounded cue mix leaves room for the graph tone even if cues overlap.
    audio += np.clip(cue_audio, -0.65, 0.65)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(np.rint(audio * 32767).astype("<i2").tobytes())
    return cues


def main():
    parser = argparse.ArgumentParser(description="Create plain and cued WAVs for each event class.")
    parser.add_argument("--duration", type=float, default=6.0, help="Graph playback time in seconds.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--focused", action="store_true", help="Play model alerts for subtle events in a separate demo.")
    modes.add_argument("--reliable", action="store_true", help="Compare original and calibrated hybrid alerts for all four events.")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    out = project / ("demo_reliable" if args.reliable else "demo_focused" if args.focused else "demo_audio")
    rng = np.random.default_rng(4212)
    examples = {}
    while len(examples) < len(EVENT_CUES):
        graph = generate_graph(rng)
        examples.setdefault(int(graph.labels.max()), graph)

    model_name = None
    reliability_profile = None
    clips = [(EVENT_NAMES[event].capitalize(), graph, graph.labels, None) for event, graph in sorted(examples.items())]
    if args.focused:
        from audio_graph_reader.demo_examples import focused_examples

        try:
            model_name, focused_clips = focused_examples(project, examples)
            clips = [(name, graph, labels, None) for name, graph, labels in focused_clips]
        except FileNotFoundError as error:
            parser.error(str(error))
    elif args.reliable:
        from audio_graph_reader.demo_examples import reliable_examples

        try:
            model_name, reliability_profile, clips = reliable_examples(project, examples)
        except FileNotFoundError as error:
            parser.error(str(error))

    demo_data = []
    for number, (name, graph, labels, reference_labels) in enumerate(clips, start=1):
        filename = f"graph_{number}" if model_name else name.lower().replace(" ", "_")
        render_wav(out / f"{filename}_plain.wav", graph, duration=args.duration)
        cues = render_wav(out / f"{filename}_cued.wav", graph, labels, duration=args.duration)
        reference_cues = []
        if reference_labels is not None:
            reference_cues = render_wav(out / f"{filename}_reference.wav", graph, reference_labels, duration=args.duration)
        truth = np.flatnonzero(graph.labels)
        event_index = int(truth[0]) if len(truth) else None
        event_time = None if event_index is None else (
            args.duration * (graph.x[event_index] - graph.x[0]) / (graph.x[-1] - graph.x[0])
        )
        demo_data.append({
            "name": name,
            "curve": graph.curve,
            "filename": filename,
            "x": graph.x.tolist(),
            "y": graph.y.tolist(),
            "eventIndex": event_index,
            "eventName": EVENT_NAMES[graph.labels[event_index]] if event_index is not None else None,
            "cueTime": event_time,
            "alerts": [{"time": time, "name": EVENT_NAMES[event]} for time, event in cues],
            "referenceAlerts": [{"time": time, "name": EVENT_NAMES[event]} for time, event in reference_cues],
        })
        if args.reliable:
            print(f"{name}: {len(reference_cues)} original, {len(cues)} calibrated alerts")
        elif args.focused:
            print(f"{name}: {len(cues)} model alert(s)")
        else:
            print(f"{name} at {event_time:.2f} s ({graph.curve} curve)")
    template_path = Path(__file__).with_name("audio_graph_reader") / "demo_template.html.in"
    template = template_path.read_text(encoding="utf-8")
    page_data = json.dumps({"duration": args.duration, "examples": demo_data,
                            "modelName": model_name, "reliabilityProfile": reliability_profile}, allow_nan=False)
    (out / "index.html").write_text(template.replace("__DEMO_DATA__", page_data), encoding="utf-8")
    print(f"Open {out / 'index.html'} to view the graphs and play the WAVs.")


if __name__ == "__main__":
    main()
