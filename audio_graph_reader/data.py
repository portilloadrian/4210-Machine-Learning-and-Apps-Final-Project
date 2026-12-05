"""Generate irregularly sampled synthetic graphs with one labeled event per graph."""

from dataclasses import dataclass

import numpy as np


EVENT_NAMES = ("background", "sharp drop", "spike", "slope change", "flatline")
CURVE_NAMES = ("linear", "exponential", "quadratic", "sine")


@dataclass(frozen=True)
class Graph:
    x: np.ndarray
    y: np.ndarray
    labels: np.ndarray
    curve: str


def generate_graph(rng, noise=0.03, lengths=(50, 200), *, inject_event=True):
    """Return a noisy curve, optionally labeled at one injected event onset."""
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("Noise must be finite and nonnegative.")
    if not 26 <= lengths[0] <= lengths[1]:
        raise ValueError("Length bounds must be ordered and at least 26.")

    n = int(rng.integers(lengths[0], lengths[1] + 1))
    x = np.sort(rng.uniform(0, 10, n))
    u = x / 10
    amplitude = rng.uniform(0.7, 2.0) * rng.choice([-1, 1])
    offset = rng.uniform(-1, 1)
    curve = str(rng.choice(CURVE_NAMES))
    if curve == "linear":
        base = offset + amplitude * u
    elif curve == "exponential":
        base = offset + amplitude * np.expm1(rng.uniform(0.7, 2.2) * u)
    elif curve == "quadratic":
        base = offset + amplitude * (u - rng.uniform(-0.3, 1.3)) ** 2
    else:
        base = offset + amplitude * np.sin(rng.uniform(0.5, 2.0) * 2 * np.pi * u
                                          + rng.uniform(0, 2 * np.pi))

    scale = max(float(np.ptp(base)), 0.25)
    labels = np.zeros(n, dtype=np.int64)
    if inject_event:
        event = int(rng.integers(1, len(EVENT_NAMES)))
        onset = int(rng.integers(10, n - 15))
        if event == 1:
            base[onset:] -= rng.uniform(0.5, 1.0) * scale
        elif event == 2:
            base[onset] += rng.choice([-1, 1]) * rng.uniform(0.6, 1.2) * scale
        elif event == 3:
            base[onset:] += rng.uniform(0.5, 1.5) * scale * (u[onset:] - u[onset])
        else:
            base[onset:] = base[onset]
        labels[onset] = event

    # The separate seed lets a noise sweep preserve the same underlying graphs.
    noise_rng = np.random.default_rng(int(rng.integers(0, 2**32)))
    y = base + noise * scale * noise_rng.standard_normal(n)
    return Graph(x, y, labels, curve)


def generate_split(size, seed, noise=0.03, lengths=(50, 200), *, inject_event=True):
    rng = np.random.default_rng(seed)
    return [generate_graph(rng, noise, lengths, inject_event=inject_event) for _ in range(size)]


def generate_splits(seed=4210, noise=0.03, lengths=(50, 200), sizes=(700, 150, 150)):
    """Use independent, reproducible random streams for train, validation, and test."""
    seeds = np.random.SeedSequence(seed).spawn(3)
    return tuple(generate_split(size, split_seed, noise, lengths)
                 for size, split_seed in zip(sizes, seeds, strict=True))


def generate_negative_splits(seed=4210, noise=0.03, lengths=(50, 200), size=150):
    """Create separate validation and test controls with no injected events."""
    seeds = np.random.SeedSequence(seed).spawn(5)[3:]
    return tuple(generate_split(size, split_seed, noise, lengths, inject_event=False) for split_seed in seeds)


def generate_negative_training(seed=4210, noise=0.03, lengths=(50, 200), size=350):
    """Use a separate stream from both no-event evaluation sets."""
    training_seed = np.random.SeedSequence(seed, spawn_key=(5,))
    return generate_split(size, training_seed, noise, lengths, inject_event=False)


def generate_slope_pairs(size, seed=4210, noise=0.03, lengths=(50, 200)):
    """Return matched (slope change, no event) graphs with the same sampled noise."""
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("Noise must be finite and nonnegative.")
    curve_seed, event_seed = np.random.SeedSequence(seed, spawn_key=(6,)).spawn(2)
    curves = generate_split(size, curve_seed, noise=0, lengths=lengths, inject_event=False)
    rng = np.random.default_rng(event_seed)
    pairs = []
    for index, base in enumerate(curves):
        scale = max(float(np.ptp(base.y)), 0.25)
        y = base.y + rng.normal(0, noise * scale, len(base.x))
        onset = int(rng.integers(10, len(base.x) - 15))
        direction = -1 if index % 4 == 3 else 1
        changed = y + direction * rng.uniform(0.5, 1.5) * scale * np.maximum(base.x - base.x[onset], 0) / 10
        labels = np.zeros_like(base.labels)
        labels[onset] = EVENT_NAMES.index("slope change")
        pairs.append((Graph(base.x, changed, labels, base.curve), Graph(base.x, y, base.labels, base.curve)))
    return pairs
