"""Variable-length RNN and GRU detectors for per-point event classification."""

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader

from .benchmark import TOLERANCE, decode, local_peaks
from .change_points import FEATURE_COUNT, LONG_RANGE_FEATURE_COUNT, change_point_features, long_range_features
from .data import EVENT_NAMES


PADDING_LABEL = -100
SLOPE_EVENT = EVENT_NAMES.index("slope change")
SLOPE_RANK_WEIGHT = 0.15


class RecurrentDetector(nn.Module):
    def __init__(self, kind, hidden_size=32, bidirectional=True, use_change_points=False, use_long_range=False):
        super().__init__()
        cell = {"rnn": nn.RNN, "gru": nn.GRU}[kind]
        self.use_change_points = use_change_points
        self.use_long_range = use_long_range
        feature_count = 4 + FEATURE_COUNT * use_change_points + LONG_RANGE_FEATURE_COUNT * use_long_range
        self.sequence = cell(feature_count, hidden_size, batch_first=True, bidirectional=bidirectional)
        self.classifier = nn.Linear(hidden_size * (2 if bidirectional else 1), len(EVENT_NAMES))
        self.register_buffer("feature_mean", torch.zeros(feature_count))
        self.register_buffer("feature_scale", torch.ones(feature_count))

    def forward(self, inputs, lengths):
        inputs = (inputs - self.feature_mean) / self.feature_scale
        # Packing keeps padded samples out of both directions of the sequence.
        packed = pack_padded_sequence(inputs, lengths, batch_first=True, enforce_sorted=False)
        encoded, _ = self.sequence(packed)
        output, _ = pad_packed_sequence(encoded, batch_first=True)
        return self.classifier(output)


def graph_features(graph, use_change_points=False, use_long_range=False):
    x, y = graph.x, graph.y
    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])
    features = np.column_stack((x, y, dx, dy))
    if use_change_points:
        features = np.column_stack((features, change_point_features(graph)))
    if use_long_range:
        features = np.column_stack((features, long_range_features(graph)))
    return torch.tensor(features, dtype=torch.float32)


def collate(samples):
    features, labels = zip(*samples)
    lengths = torch.tensor([len(sequence) for sequence in features])
    return (pad_sequence(features, batch_first=True), lengths,
            pad_sequence(labels, batch_first=True, padding_value=PADDING_LABEL))


def labeled_samples(graphs, model):
    return [(graph_features(graph, model.use_change_points, model.use_long_range),
             torch.as_tensor(graph.labels, dtype=torch.long))
            for graph in graphs]


def mine_false_slope_peaks(teacher, graphs):
    """Pick up to three high-scoring slope mistakes per training graph."""
    masks = []
    for graph, scores in zip(graphs, event_scores(teacher, graphs), strict=True):
        peaks = local_peaks(scores)[:, SLOPE_EVENT - 1]
        eligible = np.flatnonzero(peaks > 0)
        for onset in np.flatnonzero(graph.labels == SLOPE_EVENT):
            eligible = eligible[np.abs(eligible - onset) > TOLERANCE]
        hardest = eligible[np.argsort(-peaks[eligible], kind="stable")[:3]]
        mask = torch.zeros(len(graph.labels), dtype=torch.bool)
        mask[hardest] = True
        masks.append(mask)
    return masks


def slope_ranking_loss(logits, labels, false_peaks):
    """Put a plausible slope onset above the teacher's hardest false peaks."""
    if not (labels.eq(SLOPE_EVENT).any() and false_peaks.any()):
        return logits.new_zeros(())
    slope_scores = logits.log_softmax(dim=-1)[..., SLOPE_EVENT]
    valid_scores = slope_scores.masked_fill(labels == PADDING_LABEL, float("-inf"))
    near_onset = nn.functional.max_pool1d(valid_scores[:, None, :], 2 * TOLERANCE + 1,
                                         stride=1, padding=TOLERANCE).squeeze(1)
    true_scores = near_onset[labels == SLOPE_EVENT]
    false_scores = slope_scores[false_peaks]
    return (1 + false_scores[None, :] - true_scores[:, None]).relu().mean()


def matched_pair_loss(logits, labels, pair_count):
    """Score a true onset above the same interval in its matched control."""
    pair_labels = labels[-2 * pair_count:]
    scope = logits[-2 * pair_count:].log_softmax(dim=-1)[..., SLOPE_EVENT]
    valid = scope.masked_fill(pair_labels == PADDING_LABEL, float("-inf"))
    peaks = nn.functional.max_pool1d(valid[:, None, :], 2 * TOLERANCE + 1,
                                     stride=1, padding=TOLERANCE).squeeze(1)
    onset = pair_labels[::2] == SLOPE_EVENT
    return (1 + peaks[1::2][onset] - peaks[::2][onset]).relu().mean()


def train_detector(train, validation, kind, *, epochs, batch_size, hidden_size, seed, device,
                   use_change_points=False, use_long_range=False, negative_train=(), slope_teacher=None,
                   slope_pairs=(), validation_rank=None, pair_loss_weight=0, initial_state=None):
    train = tuple(train)
    negative_train = tuple(negative_train)
    if any(np.any(graph.labels) for graph in negative_train):
        raise ValueError("No-event training graphs must contain only background labels.")
    torch.manual_seed(seed)
    model = RecurrentDetector(kind, hidden_size, use_change_points=use_change_points, use_long_range=use_long_range)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    train_samples = labeled_samples(train, model)
    negative_samples = labeled_samples(negative_train, model)
    pair_samples = [labeled_samples(pair, model) for pair in slope_pairs]
    slope_masks = None
    if slope_teacher is not None:
        if pair_samples:
            raise ValueError("Use separate runs for matched pairs and false-peak ranking.")
        slope_masks = mine_false_slope_peaks(slope_teacher, [*train, *negative_train])
    # Fit scaling and class weights to the same event graphs as the reference model.
    train_inputs = torch.cat([inputs for inputs, _ in train_samples])
    model.feature_mean.copy_(train_inputs.mean(dim=0))
    model.feature_scale.copy_(train_inputs.std(dim=0).clamp_min(1e-6))
    model.to(device)
    counts = torch.bincount(torch.cat([labels for _, labels in train_samples]), minlength=len(EVENT_NAMES))
    # Partially rebalance the rare classes while keeping background in the loss.
    weights = (counts[0] / counts.clamp_min(1)).pow(0.75).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=PADDING_LABEL, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    train_batches = DataLoader(range(len(train_samples)), batch_size=batch_size, collate_fn=list, shuffle=True,
                               generator=torch.Generator().manual_seed(seed))
    negative_rng = np.random.default_rng(seed)
    pair_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(7,)))
    validation_batches = DataLoader(labeled_samples(validation, model), batch_size=batch_size, collate_fn=collate)
    best_rank = ()
    best_state = None
    best_epoch = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        # Attach negatives to the existing batches to keep the same optimizer step count.
        negative_indices = np.array_split(negative_rng.permutation(len(negative_samples)), len(train_batches))
        pair_indices = np.array_split(pair_rng.permutation(len(pair_samples)), len(train_batches))
        for indices, negatives, pairs in zip(train_batches, negative_indices, pair_indices, strict=True):
            samples = [train_samples[index] for index in indices]
            samples.extend(negative_samples[index] for index in negatives)
            for index in pairs:
                samples.extend(pair_samples[index])
            inputs, lengths, labels = collate(samples)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(inputs.to(device), lengths)
            loss = criterion(logits.transpose(1, 2), labels) / weights[labels[labels != PADDING_LABEL]].sum()
            if pair_loss_weight and pairs.size:
                loss = loss + pair_loss_weight * matched_pair_loss(logits, labels, len(pairs))
            if slope_masks is not None:
                masks = [slope_masks[index] for index in indices]
                masks.extend(slope_masks[len(train_samples) + index] for index in negatives)
                false_peaks = pad_sequence(masks, batch_first=True).to(device)
                loss = loss + SLOPE_RANK_WEIGHT * slope_ranking_loss(logits, labels, false_peaks)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        validation_loss = 0.0
        validation_weight = 0.0
        with torch.inference_mode():
            for inputs, lengths, labels in validation_batches:
                labels = labels.to(device)
                logits = model(inputs.to(device), lengths)
                validation_loss += criterion(logits.transpose(1, 2), labels).item()
                validation_weight += weights[labels[labels != PADDING_LABEL]].sum().item()
        validation_loss /= validation_weight
        history.append(validation_loss)
        print(f"{kind.upper()} epoch {epoch:02d}/{epochs}  validation loss {validation_loss:.4f}", flush=True)
        if not np.isfinite(validation_loss):
            continue
        rank = (-validation_loss,) if validation_rank is None else (*validation_rank(model, epoch), -validation_loss)
        if rank > best_rank:
            best_rank = rank
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_epoch = epoch

    if best_state is None:
        raise RuntimeError(f"{kind.upper()} training produced no finite validation checkpoint.")
    model.load_state_dict(best_state)
    model.best_epoch = best_epoch
    return model, history


@torch.inference_mode()
def event_scores(model, graphs, batch_size=32):
    """Return one (time, event classes) probability array per input graph."""
    features = [graph_features(graph, model.use_change_points, model.use_long_range) for graph in graphs]
    return feature_scores(model, features, batch_size)


@torch.inference_mode()
def feature_scores(model, features, batch_size=32):
    """Score precomputed inputs for repeated validation passes."""
    model.eval()
    device = model.feature_mean.device
    scores = []
    for start in range(0, len(features), batch_size):
        batch = features[start:start + batch_size]
        lengths = torch.tensor([len(sequence) for sequence in batch])
        logits = model(pad_sequence(batch, batch_first=True).to(device), lengths)
        probabilities = logits.softmax(dim=-1).cpu().numpy()
        scores.extend(values[:length, 1:] for values, length in zip(probabilities, lengths.tolist()))
    return scores


def load_checkpoint(path, device="cpu"):
    """Return the saved detector and its validation-tuned alert thresholds."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = RecurrentDetector(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint["thresholds"].numpy()


def predict_events(model, graphs, thresholds):
    return [decode(local_peaks(scores), thresholds) for scores in event_scores(model, graphs)]
