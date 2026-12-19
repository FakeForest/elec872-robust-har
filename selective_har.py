"""Temperature scaling and matched-coverage rejection on A3 logits."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from har_data import ACTIVITY_IDS
from robust_har import logits_for


TARGET_COVERAGE = 0.90
MISSING_PENALTY = 0.20
METHODS = ("confidence", "confidence_with_missing_penalty")


def nll(logits, labels, temperature):
    scaled = logits.astype(np.float64) / temperature
    rows = np.arange(len(labels))
    return float(np.mean(logsumexp(scaled, axis=1) - scaled[rows, labels - ACTIVITY_IDS[0]]))


def score_predictions(logits, missing, temperature):
    probabilities = softmax(logits.astype(np.float64) / temperature, axis=1)
    prediction = probabilities.argmax(axis=1) + ACTIVITY_IDS[0]
    confidence = probabilities.max(axis=1)
    missing_fraction = missing.mean(axis=(1, 2))
    return prediction, missing_fraction, {
        METHODS[0]: confidence, METHODS[1]: confidence - MISSING_PENALTY * missing_fraction,
    }


def ranked_risks(scores, errors):
    order = np.argsort(-scores, kind="stable")
    counts = np.arange(1, len(scores) + 1)
    return counts / len(scores), np.cumsum(errors[order]) / counts


def evaluate_selective(model, a3_inputs, calibration, validation, evaluation, device):
    calibration_values, calibration_missing, calibration_windows = calibration
    validation_values, validation_missing, validation_windows = validation
    cal_logits = logits_for(model, a3_inputs(calibration_values, calibration_missing), device)
    result = minimize_scalar(
        lambda log_t: nll(cal_logits, calibration_windows.activity_ids, float(np.exp(log_t))),
        bounds=(-3, 3), method="bounded",
    )
    if not result.success:
        raise RuntimeError(f"Temperature fitting failed: {result.message}")
    temperature = float(np.exp(result.x))
    _, _, cal_scores = score_predictions(cal_logits, calibration_missing, temperature)
    cal_count = int(np.ceil(TARGET_COVERAGE * len(cal_logits)))
    thresholds = {
        name: float(np.sort(scores)[-cal_count]) for name, scores in cal_scores.items()
    }

    val_logits = logits_for(model, a3_inputs(validation_values, validation_missing), device)
    val_prediction, val_missing_fraction, val_scores = score_predictions(
        val_logits, validation_missing, temperature,
    )
    val_errors = val_prediction != validation_windows.activity_ids
    rows, curves = [], []
    for name in METHODS:
        coverage, risk = ranked_risks(val_scores[name], val_errors)
        curves.extend(
            {"rule": name, "coverage": float(c), "selective_risk": float(r)}
            for c, r in zip(coverage, risk, strict=True)
        )
        accepted = val_scores[name] >= thresholds[name]
        rows.append(operating_row(name, "mixed_validation", accepted, val_errors))
        for condition, (logits, missing) in evaluation.items():
            prediction, _, scores = score_predictions(logits, missing, temperature)
            rows.append(operating_row(name, condition, scores[name] >= thresholds[name],
                                      prediction != validation_windows.activity_ids))
    cut = int(np.ceil(TARGET_COVERAGE * len(val_logits))) - 1
    metadata = {
        "target_coverage": TARGET_COVERAGE,
        "missing_penalty": MISSING_PENALTY,
        "temperature": temperature,
        "thresholds": thresholds,
        "calibration_actual_coverage": {
            name: float((cal_scores[name] >= thresholds[name]).mean()) for name in METHODS
        },
        "matched_validation_coverage": (cut + 1) / len(val_logits),
        "matched_validation_risk": {
            name: float(ranked_risks(val_scores[name], val_errors)[1][cut]) for name in METHODS
        },
        "validation_100pct_risk": float(val_errors.mean()),
        "validation_nll_before": nll(val_logits, validation_windows.activity_ids, 1.0),
        "validation_nll_after": nll(val_logits, validation_windows.activity_ids, temperature),
        "calibration_nll_before": nll(cal_logits, calibration_windows.activity_ids, 1.0),
        "calibration_nll_after": nll(cal_logits, calibration_windows.activity_ids, temperature),
    }
    return metadata, rows, curves, val_prediction, val_missing_fraction, val_scores


def operating_row(name, condition, accepted, errors):
    count = int(accepted.sum())
    return {"rule": name, "condition": condition, "accepted": count, "total": len(errors),
            "coverage": count / len(errors), "selective_risk": float(errors[accepted].mean()) if count else None}


def plot_risk_coverage(path, curves, metadata, cache):
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, (detail, full) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    labels = ("Calibrated confidence", "Confidence with missing-data penalty")
    colors = ("#245a81", "#aa502f")
    for name, label, color in zip(METHODS, labels, colors, strict=True):
        source = [row for row in curves if row["rule"] == name]
        for axis in (detail, full):
            axis.plot([row["coverage"] for row in source], [row["selective_risk"] for row in source],
                      color=color, label=label, linewidth=1.8)
        detail.scatter(metadata["matched_validation_coverage"], metadata["matched_validation_risk"][name],
                       color=color, zorder=3, s=35)
    detail.axvline(TARGET_COVERAGE, color="#666666", linestyle="--", linewidth=1)
    detail.set_xlim(0.75, 1.002)
    detail.set_ylim(bottom=0)
    full.set_xlim(0, 1.002)
    full.set_ylim(bottom=0)
    detail.set_title("Near the 90% target")
    full.set_title("All coverage levels")
    for axis in (detail, full):
        axis.set_xlabel("Coverage")
        axis.set_ylabel("Error among accepted predictions")
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=.22)
    handles, names = full.get_legend_handles_labels()
    figure.legend(handles, names, ncol=2, loc="outside lower center", frameon=False)
    figure.suptitle("A3 validation risk–coverage | paired corruption mixture")
    figure.savefig(path, dpi=170)
    plt.close(figure)
