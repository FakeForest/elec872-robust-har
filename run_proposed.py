"""Run the stage-three CNN ablations and selective prediction pilot."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from baseline_models import HARNetwork, MAX_EPOCHS
from har_data import (
    ACTIVITY_IDS, CHANNELS, Corruption, Standardizer, corrupt, load_official_split, split_training_windows,
)
from robust_har import (
    MIN_OBSERVED_TRIPLETS, ROUGHNESS_QUANTILE, SMOOTH_WIDTH, VARIANTS,
    InputPreparation, logits_for, paired_mixture, train_variant,
)
from run_baselines import write_csv
from selective_har import METHODS, evaluate_selective, plot_risk_coverage


PROJECT = Path(__file__).resolve().parent
STAGE_TWO = PROJECT / "results" / "stage2"
STAGES = ("A0", "A1", "A2", "A3")
FAMILIES = ("clean", "gaussian", "missing_samples", "dropout")


def model_rows(name, logits_by_condition, conditions, truth):
    rows = []
    for condition in conditions:
        predicted = logits_by_condition[condition.name].argmax(axis=1) + ACTIVITY_IDS[0]
        macro_f1 = f1_score(truth, predicted, labels=ACTIVITY_IDS, average="macro", zero_division=0)
        if condition.kind == "clean":
            clean = macro_f1
        rows.append({"variant": name, "condition": condition.name, "family": condition.kind,
                     "accuracy": accuracy_score(truth, predicted), "macro_f1": macro_f1,
                     "macro_f1_drop_pp": 100 * (clean - macro_f1)})
    return rows


def aggregate(name, metrics, conditions):
    scores = {row["condition"]: row["macro_f1"] for row in metrics if row["variant"] == name}
    families = {
        kind: float(np.mean([scores[condition.name] for condition in conditions if condition.kind == kind]))
        for kind in FAMILIES
    }
    return {
        "variant": name, **families,
        "corrupted_equal_family_mean": float(np.mean([families[kind] for kind in FAMILIES[1:]])),
        "accelerometer_off": scores["drop_accelerometer"],
        "gyroscope_off": scores["drop_gyroscope"],
    }


def verify_a0(logits_by_condition, validation):
    comparisons = {
        key: dict(zip(validation.window_ids, logits.argmax(axis=1) + ACTIVITY_IDS[0], strict=True))
        for key, logits in logits_by_condition.items()
    }
    with (STAGE_TWO / "predictions.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["model"] == "cnn_1d":
                actual = comparisons[row["condition"]].pop(row["window_id"])
                if actual != int(row["predicted_label"]):
                    raise ValueError("A0 differs from the recorded stage-two prediction")
    if any(comparisons.values()):
        raise ValueError("Stage-two CNN predictions are incomplete")
    print("A0 exactly matches the stage-two validation predictions.", flush=True)


def run(output):
    protocol = json.loads((PROJECT / "protocol.json").read_text(encoding="utf-8"))
    source = json.loads((STAGE_TWO / "run.json").read_text(encoding="utf-8"))
    archive = PROJECT / "data" / "uci-har-official.zip"
    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != protocol["archive_sha256"] or digest != source["archive_sha256"]:
        raise ValueError("UCI HAR archive differs from the baseline run")
    if source["subjects"] != protocol["subjects"] or source["corruption_seed"] != protocol["corruption_seed"]:
        raise ValueError("Stage-three validation must preserve the baseline subjects and corruption seed")

    groups = split_training_windows(load_official_split(archive, "train"), protocol["subjects"])
    fit, validation, calibration = (groups[name] for name in ("fit", "validation", "calibration"))
    standardizer = Standardizer.fit(fit.values)
    preparation = InputPreparation.fit(fit.values, standardizer)
    conditions = [Corruption(item["name"], item["kind"], item.get("level", 0.0), tuple(item.get("channels", ())))
                  for item in protocol["conditions"]]
    seed, validation_seed = source["training_seed"], protocol["corruption_seed"]
    cal_seed, val_mix_seed = validation_seed + 1, validation_seed + 2
    torch.set_num_threads(source["cpu_threads"])
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(source["device"])
    print(f"Stage 3 on {device}: fit={len(fit.values)}, validation={len(validation.values)}, "
          f"calibration={len(calibration.values)}.", flush=True)

    paired_validation = {
        condition.name: corrupt(validation.values, condition, standardizer.std, validation_seed)
        for condition in conditions
    }
    a0 = HARNetwork("cnn_1d").to(device)
    a0.load_state_dict(torch.load(STAGE_TWO / "models" / "cnn_1d.pt", map_location="cpu", weights_only=True))
    logits = {name: logits_for(a0, standardizer.transform(values, missing), device)
              for name, (values, missing) in paired_validation.items()}
    verify_a0(logits, validation)
    metrics = model_rows("A0", logits, conditions, validation.activity_ids)
    training = {"A0": source["training"]["cnn_1d"]}
    model_dir = output / "models"
    model_dir.mkdir()
    n_epochs = MAX_EPOCHS
    for name, variant in VARIANTS.items():
        start = perf_counter()
        clean_val = preparation.transform(*paired_validation["clean"], variant)
        model, training[name] = train_variant(
            preparation, variant, fit, validation, clean_val, conditions, device, seed, n_epochs,
        )
        logits = {
            key: logits_for(model, preparation.transform(values, missing, variant), device)
            for key, (values, missing) in paired_validation.items()
        }
        rows = model_rows(name, logits, conditions, validation.activity_ids)
        metrics.extend(rows)
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()},
                   model_dir / f"{name}.pt")
        if name == "A3":
            a3, a3_logits = model, logits
        summary = aggregate(name, rows, conditions)
        print(f"{name}: clean F1={summary['clean']:.4f}, "
              f"balanced corruption F1={summary['corrupted_equal_family_mean']:.4f}, "
              f"{perf_counter() - start:.1f}s", flush=True)

    def a3_inputs(values, missing):
        return preparation.transform(values, missing, VARIANTS["A3"])

    cal_mix = paired_mixture(calibration.values, conditions, standardizer.std, cal_seed, 0.25)
    val_mix = paired_mixture(validation.values, conditions, standardizer.std, val_mix_seed, 0.25)
    selective, operating, curves, guesses, relative_missing, scores = evaluate_selective(
        a3, a3_inputs, (*cal_mix[:2], calibration), (*val_mix[:2], validation),
        {name: (values, paired_validation[name][1]) for name, values in a3_logits.items()}, device,
    )
    selective_predictions = [
        {"window_id": window, "subject_id": int(subject), "condition": condition, "true_label": int(label),
         "predicted_label": int(guess), "missing_fraction": float(fraction),
         **{name: float(scores[name][i]) for name in METHODS},
         **{f"{name}_accepted": bool(scores[name][i] >= selective["thresholds"][name]) for name in METHODS}}
        for i, (window, subject, condition, label, guess, fraction) in enumerate(zip(
            validation.window_ids, validation.subject_ids, val_mix[2], validation.activity_ids,
            guesses, relative_missing, strict=True,
        ))
    ]
    quality = []
    for condition in ("clean", "gaussian_0.5"):
        flags = preparation.smoothing_flags(*paired_validation[condition])
        for label in ACTIVITY_IDS:
            subset = flags[validation.activity_ids == label]
            quality.append({"condition": condition, "activity": validation.activity_names[label],
                            "windows": len(subset), "any_axis_trigger_rate": float(subset.any(axis=1).mean()),
                            "mean_flagged_axis_fraction": float(subset.mean())})

    ablation = [aggregate(name, metrics, conditions) for name in STAGES]
    preprocessing = [aggregate(name, metrics, conditions) for name in
                     ("A3", "A3_no_standardization", "A3_no_smoothing", "A3_no_interpolation")]
    for filename, rows in {
        "metrics.csv": metrics, "ablation.csv": ablation, "preprocessing.csv": preprocessing,
        "quality_trigger_rates.csv": quality, "selective_operating_points.csv": operating,
        "risk_coverage.csv": curves, "selective_predictions.csv": selective_predictions,
    }.items():
        write_csv(output / filename, rows)
    metadata = {
        "partition": "validation", "subjects": protocol["subjects"], "device": str(device),
        "seed": seed, "validation_corruption_seed": validation_seed, "calibration_mixture_seed": cal_seed,
        "validation_mixture_seed": val_mix_seed, "archive_sha256": digest,
        "epoch_budget_A1_A3_and_preprocessing": n_epochs,
        "checkpoint_selection": "highest clean validation macro-F1",
        "training_clean_fraction": 0.5, "selective_mixture_clean_fraction": 0.25,
        "calibration_mixture_counts": {key: int(np.count_nonzero(cal_mix[2] == key))
                                       for key in paired_validation},
        "validation_mixture_counts": {key: int(np.count_nonzero(val_mix[2] == key))
                                      for key in paired_validation},
        "fit_mean": standardizer.mean.tolist(), "fit_std": standardizer.std.tolist(),
        "smoothing": {"width": SMOOTH_WIDTH, "fit_quantile": ROUGHNESS_QUANTILE,
                      "min_observed_triplets": MIN_OBSERVED_TRIPLETS,
                      "channel_cutoffs": dict(zip(CHANNELS, preparation.cutoffs.tolist(), strict=True))},
        "training": training, "selective": selective,
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    plot_risk_coverage(output / "risk_coverage.png", curves, selective, PROJECT / "results" / "stage1" / ".mpl-cache")
    print(json.dumps(selective, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / "stage3")
    path = parser.parse_args().output.resolve()
    if path.exists():
        parser.error(f"Output already exists: {path}. Use --output for another run.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".proposed-", dir=path.parent) as scratch:
        staged = Path(scratch) / "run"
        staged.mkdir()
        run(staged)
        staged.rename(path)
    print(f"Results: {path}")


if __name__ == "__main__":
    main()
