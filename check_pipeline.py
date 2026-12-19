"""Run the stage-one UCI HAR checks and generate a corruption preview."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from har_data import (
    CHANNELS, SAMPLE_RATE, STEPS, Corruption, Standardizer, corrupt,
    load_official_split, split_training_windows,
)


PROJECT = Path(__file__).resolve().parent


def validate_conditions(values, conditions, standardizer, seed):
    original = values.copy()
    records = []
    for condition in conditions:
        degraded, missing = corrupt(values, condition, standardizer.std, seed)
        repeated, repeated_mask = corrupt(values, condition, standardizer.std, seed)
        np.testing.assert_array_equal(degraded, repeated)
        np.testing.assert_array_equal(missing, repeated_mask)
        np.testing.assert_array_equal(np.isnan(degraded), missing)

        expected_mask = np.zeros_like(missing)
        if condition.kind == "missing_samples":
            positions = missing[:, :, 0]
            np.testing.assert_array_equal(positions.sum(axis=1), round(STEPS * condition.level))
            expected_mask[:] = positions[:, :, None]
        elif condition.kind == "dropout":
            expected_mask[:, :, [CHANNELS.index(name) for name in condition.channels]] = True
        np.testing.assert_array_equal(missing, expected_mask)

        if condition.kind == "gaussian":
            scale = standardizer.std * condition.level
            np.testing.assert_allclose(
                (degraded - values).std(axis=(0, 1)), scale, rtol=0.03, atol=0.0,
            )
        else:
            np.testing.assert_array_equal(degraded[~missing], values[~missing])

        prepared = standardizer.transform(degraded, missing)
        if prepared.shape != values.shape or not np.isfinite(prepared).all():
            raise ValueError(f"Invalid model input for {condition.name}")
        np.testing.assert_array_equal(prepared[missing], 0.0)
        records.append({"condition": condition.name, "masked_fraction": float(missing.mean())})

    np.testing.assert_array_equal(values, original)
    return records


def save_preview(path, values, sample_description, conditions, standardizer, seed):
    os.environ.setdefault("MPLCONFIGDIR", str(path.parent / ".mpl-cache"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    descriptions = {
        "clean": "Clean",
        "gaussian_0.3": "Gaussian noise (0.3 times training SD)",
        "missing_20": "Missing timestamps (20%)",
        "drop_gyroscope": "Gyroscope dropout",
    }
    examples = {
        condition.name: corrupt(values, condition, standardizer.std, seed)[0][0]
        for condition in conditions if condition.name in descriptions
    }
    time = np.arange(STEPS) / SAMPLE_RATE
    figure, axes = plt.subplots(
        len(descriptions), 2, figsize=(10, 7.2), sharex=True, sharey="col",
        layout="constrained",
    )
    for row, (name, title) in enumerate(descriptions.items()):
        for column, (channel, ylabel) in enumerate(((0, "Acceleration x (g)"), (3, "Gyroscope x (rad/s)"))):
            axis = axes[row, column]
            series = examples[name][:, channel]
            axis.plot(time, series, color=("#16697a", "#9c4a1a")[column], linewidth=1.3)
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.22)
            if column == 0:
                axis.set_title(title, loc="left")
            if np.isnan(series).all():
                axis.text(0.5, 0.5, "Unavailable for the entire window",
                          ha="center", va="center", transform=axis.transAxes)
    for axis in axes[-1]:
        axis.set_xlabel("Time (s)")
    figure.suptitle(f"UCI HAR sensor corruption\n{sample_description}", fontsize=15)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def summarize(windows):
    return {
        "shape": list(windows.values.shape),
        "subjects": sorted(np.unique(windows.subject_ids).tolist()),
        "activity_counts": {
            name: int((windows.activity_ids == activity).sum())
            for activity, name in windows.activity_names.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PROJECT / "data/uci-har-official.zip")
    parser.add_argument("--output", type=Path, default=PROJECT / "results/stage1")
    args = parser.parse_args()
    protocol = json.loads((PROJECT / "protocol.json").read_text(encoding="utf-8"))
    with args.archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != protocol["archive_sha256"]:
        raise ValueError(f"Unexpected UCI archive SHA-256: {digest}")

    official_train = load_official_split(args.archive, "train")
    official_test = load_official_split(args.archive, "test")
    test_subjects = set(official_test.subject_ids.tolist())
    train_subjects = set(official_train.subject_ids.tolist())
    if len(test_subjects) != 9 or train_subjects & test_subjects:
        raise ValueError("The official test subjects should be nine separate participants")
    groups = split_training_windows(official_train, protocol["subjects"])

    fit = groups["fit"]
    validator = groups["validation"]
    standardizer = Standardizer.fit(fit.values)
    normalized_fit = standardizer.transform(fit.values, np.zeros(fit.values.shape, dtype=bool))
    np.testing.assert_allclose(normalized_fit.mean(axis=(0, 1), dtype=np.float64), 0, atol=1e-6)
    np.testing.assert_allclose(normalized_fit.std(axis=(0, 1), dtype=np.float64), 1, atol=1e-6)

    conditions = [
        Corruption(name=entry["name"], kind=entry["kind"], level=entry.get("level", 0.0),
                   channels=tuple(entry.get("channels", ())))
        for entry in protocol["conditions"]
    ]
    seed = protocol["corruption_seed"]
    records = validate_conditions(validator.values, conditions, standardizer, seed)

    sample = int(np.flatnonzero(validator.activity_ids == 1)[0])
    activity = validator.activity_names[int(validator.activity_ids[sample])]
    window_id = str(validator.window_ids[sample])
    subject_id = int(validator.subject_ids[sample])
    args.output.mkdir(parents=True, exist_ok=True)
    save_preview(
        args.output / "corruption_preview.png", validator.values[sample:sample + 1],
        f"{window_id}  |  Subject {subject_id}  |  {activity}", conditions,
        standardizer, seed,
    )

    summary = {
        "archive_sha256": digest,
        "channel_order": list(CHANNELS),
        "sample_rate_hz": SAMPLE_RATE,
        "official_splits": {"train": summarize(official_train), "test": summarize(official_test)},
        "development_splits": {name: summarize(windows) for name, windows in groups.items()},
        "fit_mean": standardizer.mean.tolist(),
        "fit_std": standardizer.std.tolist(),
        "corruption_seed": seed,
        "validation_conditions": records,
        "preview": {"window_id": window_id, "subject_id": subject_id, "activity": activity},
    }
    (args.output / "validation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )

    for name, windows in {**groups, "official test": official_test}.items():
        print(f"{name}: {len(windows.values):,} windows, {len(set(windows.subject_ids))} subjects")
    print(f"{len(records)} conditions checked on {len(validator.values):,} validation windows")
    print(f"Preview: {window_id}, subject {subject_id}, {activity}")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
