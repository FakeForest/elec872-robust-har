"""Plot validation macro-F1 for the four baselines across the stage-two conditions."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parent
MODELS = {
    "random_forest": ("Random Forest", "#245a81", "o"),
    "cnn_1d": ("1D CNN", "#ac512c", "s"),
    "cnn_lstm": ("CNN-LSTM", "#2b7257", "^"),
    "minirocket": ("MiniRocket + Ridge", "#77558d", "D"),
}
SINGLE_AXES = ("drop_total_acc_x", "drop_total_acc_y", "drop_total_acc_z",
               "drop_body_gyro_x", "drop_body_gyro_y", "drop_body_gyro_z")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", default=PROJECT / "results/stage2")
    args = parser.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / "results/stage1/.mpl-cache"))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with (args.run / "metrics.csv").open(newline="", encoding="utf-8") as file:
        scores = {(row["model"], row["condition"]): float(row["macro_f1"])
                  for row in csv.DictReader(file)}

    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=True, layout="constrained")
    figure.suptitle("UCI HAR baseline robustness | subject-disjoint validation", fontsize=15)

    for axis, title, xlabel, x_values, conditions in (
        (axes[0, 0], "Gaussian noise", "Noise SD / training channel SD", (0, .1, .3, .5),
         ("clean", "gaussian_0.1", "gaussian_0.3", "gaussian_0.5")),
        (axes[0, 1], "Missing timestamps", "Requested missing timestamps (%)", (0, 10, 20, 40),
         ("clean", "missing_10", "missing_20", "missing_40")),
    ):
        for model, (label, color, marker) in MODELS.items():
            axis.plot(x_values, [scores[model, key] for key in conditions],
                      label=label, color=color, marker=marker, linewidth=1.7, markersize=5)
        axis.set_xticks(x_values)
        axis.set(xlabel=xlabel, title=title)

    for axis, title, labels, conditions in (
        (axes[1, 0], "Single-axis dropout", ("Acc X", "Acc Y", "Acc Z", "Gyro X", "Gyro Y", "Gyro Z"),
         SINGLE_AXES),
        (axes[1, 1], "Whole-sensor dropout", ("Clean", "Accelerometer off", "Gyroscope off"),
         ("clean", "drop_accelerometer", "drop_gyroscope")),
    ):
        positions = np.arange(len(conditions))
        for index, (model, (_, color, _)) in enumerate(MODELS.items()):
            axis.bar(positions + (index - 1.5) * .2, [scores[model, key] for key in conditions],
                     width=.19, color=color)
        axis.set_xticks(positions, labels)
        axis.set_title(title)

    for axis in axes.flat:
        axis.set_ylim(0, 1.03)
        axis.set_yticks(np.linspace(0, 1, 6))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", alpha=.25)
        axis.set_axisbelow(True)
    for axis in axes[:, 0]:
        axis.set_ylabel("Macro-F1")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, ncol=4, loc="outside lower center", frameon=False)
    output = args.run / "robustness_curves.png"
    figure.savefig(output, dpi=175)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
