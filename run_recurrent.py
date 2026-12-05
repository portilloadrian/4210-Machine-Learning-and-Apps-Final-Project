"""Train an offline vanilla RNN and GRU and compare them on the fixed test split."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from audio_graph_reader.benchmark import TOLERANCE, evaluate_detector, print_test_results
from audio_graph_reader.data import generate_splits
from audio_graph_reader.recurrent import event_scores, train_detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2, help="Number of CPU computation threads.")
    parser.add_argument("--seed", type=int, default=4210)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--models", choices=("rnn", "gru"), nargs="+", default=("rnn", "gru"))
    parser.add_argument("--output", type=Path, help="Optional metrics JSON path.")
    parser.add_argument("--checkpoint-dir", type=Path, help="Optional folder for trained models.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.hidden_size, args.threads) < 1:
        parser.error("Epochs, batch size, hidden size, and threads must be positive.")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    torch.set_num_threads(args.threads)

    if args.checkpoint_dir:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    train, validation, test = generate_splits(seed=args.seed)
    results = {}
    names = {"rnn": "Vanilla RNN (bidirectional)", "gru": "GRU (bidirectional)"}
    for kind in dict.fromkeys(args.models):
        print(f"Training {names[kind]} on {device}.", flush=True)
        model, history = train_detector(train, validation, kind, epochs=args.epochs, batch_size=args.batch_size,
                                        hidden_size=args.hidden_size, seed=args.seed, device=device)
        score = partial(event_scores, model, batch_size=args.batch_size)
        result, thresholds = evaluate_detector(score, validation, test)
        result["parameters"] = sum(parameter.numel() for parameter in model.parameters())
        result["best_epoch"] = history.index(min(history)) + 1
        result["validation_loss"] = history
        results[names[kind]] = result
        if args.checkpoint_dir:
            torch.save({
                "model_config": {"kind": kind, "hidden_size": args.hidden_size, "bidirectional": True},
                "state_dict": {name: value.cpu() for name, value in model.state_dict().items()},
                "thresholds": torch.from_numpy(thresholds),
            }, args.checkpoint_dir / f"{kind}.pt")

    print_test_results(results)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed": args.seed, "tolerance": TOLERANCE, "device": device, "epochs": args.epochs,
            "batch_size": args.batch_size, "hidden_size": args.hidden_size, "models": results,
        }
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
