"""Train stage-two baselines on clean fit windows and score paired validation conditions."""

import argparse
import csv
import hashlib
import json
import os
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from baseline_models import (
    BATCH_SIZE, DEEP_MODELS, LEARNING_RATE, MAX_EPOCHS, MINIROCKET_KERNELS,
    MODEL_NAMES, PATIENCE, RF_TREES, WEIGHT_DECAY, fit_classical, fit_neural, predict,
)
from har_data import (
    ACTIVITY_IDS, CHANNELS, Corruption, Standardizer, corrupt,
    load_official_split, split_training_windows,
)


PROJECT = Path(__file__).resolve().parent
SMOKE_CONDITIONS = {"clean", "gaussian_0.3", "missing_20", "drop_gyroscope"}


def pilot_indices(labels, count_per_class, seed):
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([
        rng.choice(np.flatnonzero(labels == activity), count_per_class, replace=False)
        for activity in ACTIVITY_IDS
    ]))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args, destination):
    protocol = json.loads((PROJECT / "protocol.json").read_text(encoding="utf-8"))
    with args.archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != protocol["archive_sha256"]:
        raise ValueError(f"Unexpected UCI HAR archive SHA-256: {digest}")

    official_train = load_official_split(args.archive, "train")
    groups = split_training_windows(official_train, protocol["subjects"])
    fit, validation = groups["fit"], groups["validation"]
    fit_index = pilot_indices(fit.activity_ids, 64, args.seed) if args.smoke else slice(None)
    val_index = pilot_indices(validation.activity_ids, 24, args.seed) if args.smoke else slice(None)
    fit_values, fit_labels = fit.values[fit_index], fit.activity_ids[fit_index]
    val_values, val_labels = validation.values[val_index], validation.activity_ids[val_index]
    val_ids, val_subjects = validation.window_ids[val_index], validation.subject_ids[val_index]

    standardizer = Standardizer.fit(fit_values)
    normalized_fit = standardizer.transform(fit_values, np.zeros(fit_values.shape, dtype=bool))
    corruption_seed = protocol["corruption_seed"]
    conditions = [
        Corruption(entry["name"], entry["kind"], entry.get("level", 0.0), tuple(entry.get("channels", ())))
        for entry in protocol["conditions"]
        if not args.smoke or entry["name"] in SMOKE_CONDITIONS
    ]
    shared_inputs = {}
    for condition in conditions:
        degraded, mask = corrupt(val_values, condition, standardizer.std, corruption_seed)
        shared_inputs[condition.name] = standardizer.transform(degraded, mask)

    jobs = min(4, os.cpu_count() or 1)
    torch.set_num_threads(jobs)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(PROJECT / ".venv" / "numba-cache"))
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    print(f"Fit {len(fit_labels):,} clean windows, validation {len(val_labels):,} windows")
    print(f"Device {device}, {len(shared_inputs)} validation conditions", flush=True)

    metrics, predictions, training = [], [], {}
    if destination is not None:
        (destination / "models").mkdir()
    for name in MODEL_NAMES:
        start = perf_counter()
        if name in DEEP_MODELS:
            model, details = fit_neural(
                name, normalized_fit, fit_labels, shared_inputs["clean"], val_labels,
                args.seed, device, 1 if args.smoke else MAX_EPOCHS,
            )
            if destination is not None:
                torch.save(
                    {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    destination / "models" / f"{name}.pt",
                )
        else:
            model = fit_classical(name, normalized_fit, fit_labels, args.seed, jobs)
            details = {}
            if destination is not None:
                joblib.dump(model, destination / "models" / f"{name}.joblib", compress=3)
        training[name] = details

        clean_f1 = None
        for condition, values in shared_inputs.items():
            predicted = predict(name, model, values, device)
            if predicted.shape != val_labels.shape or not np.isin(predicted, ACTIVITY_IDS).all():
                raise ValueError(f"Invalid predictions for {name}/{condition}")
            accuracy = accuracy_score(val_labels, predicted)
            macro_f1 = f1_score(val_labels, predicted, labels=ACTIVITY_IDS,
                                average="macro", zero_division=0)
            if condition == "clean":
                clean_f1 = macro_f1
            metrics.append({
                "model": name, "condition": condition, "accuracy": f"{accuracy:.8f}",
                "macro_f1": f"{macro_f1:.8f}",
                "macro_f1_drop_pp": f"{100 * (clean_f1 - macro_f1):.6f}",
            })
            if destination is not None:
                predictions.extend(
                    {"model": name, "condition": condition, "window_id": window_id,
                     "subject_id": int(subject), "true_label": int(actual), "predicted_label": int(guess)}
                    for window_id, subject, actual, guess in zip(
                        val_ids, val_subjects, val_labels, predicted, strict=True,
                    )
                )

        print(f"{name}: clean macro-F1 {clean_f1:.4f}, {perf_counter() - start:.1f}s", flush=True)

    if destination is not None:
        write_csv(destination / "metrics.csv", metrics)
        write_csv(destination / "predictions.csv", predictions)
        run_info = {
            "archive_sha256": digest,
            "partition": "validation",
            "fit_windows": len(fit_labels),
            "validation_windows": len(val_labels),
            "subjects": protocol["subjects"],
            "training_seed": args.seed,
            "corruption_seed": corruption_seed,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cpu_threads": jobs,
            "python": platform.python_version(),
            "versions": {name: version(name) for name in
                         ("numpy", "torch", "scikit-learn", "aeon", "numba", "joblib", "matplotlib")},
            "channel_order": CHANNELS,
            "fit_mean": standardizer.mean.tolist(),
            "fit_std": standardizer.std.tolist(),
            "shared_input_sha256": {
                name: hashlib.sha256(values.tobytes()).hexdigest()
                for name, values in shared_inputs.items()
            },
            "model_config": {
                "random_forest": {"trees": RF_TREES, "features": 5 * len(CHANNELS)},
                "minirocket": {"kernels": MINIROCKET_KERNELS, "ridge_alpha": 1.0},
                "neural": {
                    "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
                    "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
                    "checkpoint_selection": "highest clean validation macro-F1",
                },
            },
            "training": training,
        }
        (destination / "run.json").write_text(
            json.dumps(run_info, indent=2) + "\n", encoding="utf-8",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PROJECT / "data/uci-har-official.zip")
    parser.add_argument("--output", type=Path, default=PROJECT / "results/stage2")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=872)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        run(args, None)
        return

    args.output = args.output.resolve()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Use --output to save a new run.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=args.output.parent) as scratch:
        staged = Path(scratch) / "run"
        staged.mkdir()
        run(args, staged)
        staged.rename(args.output)
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
