"""Compare smooth and piecewise curves to score sustained graph events."""

import numpy as np

from .baselines import derivative_scores


WINDOWS = (8, 11, 14)
FEATURE_COUNT = 2 * len(WINDOWS)
X_RADII = (0.18, 0.30, 0.45)
LONG_RANGE_FEATURE_COUNT = 4 * len(X_RADII)


def residual(design, observations):
    """Subtract least-squares fits using an orthonormal basis for each window."""
    basis, _ = np.linalg.qr(design)
    weights = np.einsum("nij,ni->nj", basis, observations)
    return observations - np.einsum("nij,nj->ni", basis, weights)


def change_point_features(graph):
    """Return slope-break and flat-tail evidence at three window widths."""
    features = np.zeros((len(graph.x), FEATURE_COUNT))
    for index, width in enumerate(WINDOWS):
        steps = np.arange(width, len(graph.x) - width)
        windows = steps[:, None] + np.arange(-width, width + 1)
        x = graph.x[windows] - graph.x[steps, None]
        x /= np.maximum(np.ptp(x, axis=1, keepdims=True), 1e-12)
        y = graph.y[windows]
        before = np.minimum(x, 0)
        after = np.maximum(x, 0)
        ones = np.ones_like(x)

        # A quadratic null absorbs ordinary curvature. The hinge adds a
        # sustained slope increase and keeps the trajectory continuous.
        smooth = np.stack((ones, x, x ** 2), axis=-1)
        smooth_error = residual(smooth, y)
        hinge = residual(smooth, after)
        projection = (smooth_error * hinge).sum(axis=1)
        hinge_energy = np.maximum((hinge ** 2).sum(axis=1), 1e-12)
        smooth_rss = (smooth_error ** 2).sum(axis=1)
        denominator = np.maximum(smooth_rss, 1e-12)
        features[steps, 2 * index] = np.maximum(projection, 0) ** 2 / (hinge_energy * denominator)

        # The competing flatline fit permits curvature before the onset and
        # stays at the same value throughout the right-hand window.
        clipped = np.stack((ones, before, before ** 2), axis=-1)
        flat_rss = (residual(clipped, y) ** 2).sum(axis=1)
        features[steps, 2 * index + 1] = np.maximum(0, smooth_rss - flat_rss) / denominator
    return features


def change_point_scores(graph):
    """Combine the existing abrupt-event rules with sustained-change scores."""
    scores = derivative_scores(graph)
    evidence = change_point_features(graph).reshape(len(graph.x), len(WINDOWS), 2)
    # A positive median requires support from at least two windows.
    scores[:, 2:] = np.median(evidence, axis=1)
    return scores


def long_range_features(graph):
    """Compare smooth and sustained-change fits across physical x distances."""
    features = np.zeros((len(graph.x), LONG_RANGE_FEATURE_COUNT))
    if len(graph.x) < 17:
        return features
    x = (graph.x - graph.x[0]) / max(float(np.ptp(graph.x)), 1e-12)
    y = (graph.y - graph.y[0]) / max(float(np.ptp(graph.y)), 1e-12)
    gaps = np.diff(x)
    nearby_changes = np.diff(y)[gaps <= np.median(gaps)]
    # Closely spaced observations give a noise estimate with less trend mixed in.
    noise = np.median(np.abs(nearby_changes - np.median(nearby_changes))) / (0.6745 * np.sqrt(2))
    noise = max(float(noise), 1e-6)
    offsets = x[None, :] - x[:, None]

    for index, radius in enumerate(X_RADII):
        in_range = np.abs(offsets) <= radius
        left = in_range & (offsets < 0)
        right = in_range & (offsets > 0)
        steps = np.flatnonzero((left.sum(axis=1) >= 8) & (right.sum(axis=1) >= 8))
        if not steps.size:
            continue
        included = in_range[steps]
        distance = np.where(included, offsets[steps] / radius, 0)
        values = np.where(included, y, 0)
        before = np.minimum(distance, 0)
        after = np.maximum(distance, 0)
        smooth = np.stack((included, distance, distance ** 2, distance ** 3), axis=-1)
        smooth_error = residual(smooth, values)
        hinge = residual(smooth, after)
        projection = (smooth_error * hinge).sum(axis=1)
        energy = np.maximum((hinge ** 2).sum(axis=1), 1e-12)
        smooth_rss = (smooth_error ** 2).sum(axis=1)
        denominator = np.maximum(smooth_rss, 1e-12)
        slope_gain = np.maximum(projection, 0) ** 2 / (energy * denominator)
        slope_size = np.clip(projection / energy, -4, 4)

        clipped = np.stack((included, before, before ** 2, before ** 3), axis=-1)
        flat_rss = (residual(clipped, values) ** 2).sum(axis=1)
        flat_gain = np.maximum(0, smooth_rss - flat_rss) / denominator
        right_rows = right[steps]
        right_count = right_rows.sum(axis=1)
        right_mean = (right_rows * y).sum(axis=1) / right_count
        right_std = np.sqrt((right_rows * (y - right_mean[:, None]) ** 2).sum(axis=1) / right_count)
        flat_persistence = noise / (noise + right_std)
        features[steps, 4 * index:4 * index + 4] = np.column_stack(
            (slope_gain, slope_size, flat_gain, flat_persistence),
        )
    return features
