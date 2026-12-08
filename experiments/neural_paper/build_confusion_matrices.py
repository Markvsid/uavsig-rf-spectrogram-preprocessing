"""Build validation and held-out confusion matrices from saved experiment outputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from .metrics import iou


VARIANTS = {
    1: "Unfiltered linear power",
    2: "Unfiltered dB",
    3: "Gaussian-filtered dB",
    4: "CLAHE on linear power",
    5: "Contour pipeline",
}
SEEDS = (11, 23, 37)
DRONES = tuple(f"Drone {i}" for i in range(1, 5))
SPECS = {
    "test_matched_transmissions": (
        "Held-out test | Matched transmissions",
        "Identity predictions after a transmission was correctly localized (IoU ≥ 0.5).",
        DRONES,
        DRONES,
    ),
    "test_detection_and_identity": (
        "Held-out test | Detection and identity",
        "Each true transmission contributes a drone prediction or a miss. False alarms are shown in the final row.",
        (*DRONES, "False alarm"),
        (*DRONES, "Missed"),
    ),
    "test_recording_identity": (
        "Held-out test | Recording identity",
        "One confidence-weighted vote per recording. A recording with no detections has an unknown identity.",
        DRONES,
        (*DRONES, "Unknown"),
    ),
    "validation_matched_transmissions": (
        "Development validation | Matched transmissions",
        "Each seed uses the checkpoint selected on validation identity macro F1.",
        DRONES,
        DRONES,
    ),
}


def read_json(path):
    return json.loads(path.read_text())


def one_run(directory, pattern):
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one match for {pattern} in {directory}; found {matches}")
    return matches[0]


def test_matrices(run):
    scores = read_json(run / "metrics.json")
    manifest = read_json(run / "manifest.json")
    predictions = (run / "predictions.jsonl").read_bytes()
    if hashlib.sha256(predictions).hexdigest() != scores["prediction_sha256"]:
        raise ValueError(f"Prediction checksum mismatch: {run}")
    if manifest["partition"] != "test" or manifest["matching_iou"] != 0.5:
        raise ValueError(f"Unexpected evaluation protocol: {run}")

    complete = np.zeros((5, 5), dtype=np.int64)
    windows = predictions.splitlines()
    if len(windows) != scores["windows"] or scores["windows"] != 3040:
        raise ValueError(f"Unexpected held-out window count: {run}")
    for line in windows:
        row = json.loads(line)
        truth = row["truth"]
        used = set()
        for _, box, predicted in row["predictions"]:
            candidates = ((iou(box, actual_box), j)
                          for j, (actual_box, _) in enumerate(truth) if j not in used)
            overlap, j = max(candidates, default=(0, -1))
            if overlap >= manifest["matching_iou"]:
                used.add(j)
                complete[truth[j][1], predicted] += 1
            else:
                complete[4, predicted] += 1
        for j, (_, actual) in enumerate(truth):
            if j not in used:
                complete[actual, 4] += 1

    matched = complete[:4, :4]
    expected_totals = (scores["tp"], scores["fp"], scores["fn"])
    totals = (matched.sum(), complete[4, :4].sum(), complete[:4, 4].sum())
    if not np.array_equal(matched, scores["confusion"]) or totals != expected_totals:
        raise ValueError(f"Reconstruction disagrees with saved metrics: {run}")
    correct = np.diag(matched)
    f1 = 2 * correct / np.maximum(complete[:4, :].sum(axis=1) + complete[:, :4].sum(axis=0), 1)
    if not np.allclose(f1, scores["identity_per_drone_f1"]):
        raise ValueError(f"Identity F1 disagrees with saved metrics: {run}")

    recordings = np.zeros((4, 5), dtype=np.int64)
    for capture in scores["captures"]:
        predicted = capture["predicted"]
        recordings[capture["actual"], 4 if predicted is None else predicted] += 1
    if recordings.sum() != 16 or not np.isclose(np.trace(recordings) / 16, scores["capture_accuracy"]):
        raise ValueError(f"Recording confusion disagrees with saved metrics: {run}")
    return matched, complete, recordings, manifest, scores


def collect(source):
    matrices = {name: {} for name in SPECS}
    provenance = []
    for variant in VARIANTS:
        for index, seed in enumerate(SEEDS):
            task = index * 4 + variant - 1
            if variant < 5:
                test_pattern = f"test_*_19986875_{task}_v{variant}_seed{seed}"
                dev_pattern = f"dev_*_19803493_{task}_v{variant}_seed{seed}_attempt1"
            else:
                test_pattern = f"contour_test_*_19986876_{index}_v5_seed{seed}"
                dev_pattern = f"contour_dev_*_19827909_{index}_v5_seed{seed}_attempt1"
            test_run = one_run(source / "evaluations", test_pattern)
            dev_run = one_run(source / "models", dev_pattern)
            matched, complete, recordings, manifest, scores = test_matrices(test_run)
            if manifest["version"]["version"] != variant:
                raise ValueError(f"Wrong preprocessing variant: {test_run}")
            best = read_json(dev_run / "best.json")
            dev = np.array(best["metrics"]["confusion"], dtype=np.int64)
            if dev.shape != (4, 4) or dev.sum() != best["metrics"]["tp"]:
                raise ValueError(f"Invalid validation confusion: {dev_run}")
            key = (variant, seed)
            matrices["test_matched_transmissions"][key] = matched
            matrices["test_detection_and_identity"][key] = complete
            matrices["test_recording_identity"][key] = recordings
            matrices["validation_matched_transmissions"][key] = dev
            provenance.append((
                variant, seed, test_run.relative_to(source), scores["prediction_sha256"],
                manifest["checkpoint"], manifest["checkpoint_sha256"],
                dev_run.relative_to(source) / "best.json", best["epoch"], best["sha256"],
            ))
    return matrices, provenance


def row_percent(counts):
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts * 100.0, totals, out=np.zeros(counts.shape), where=totals != 0)


def save_matrix_csv(path, matrices, rows, columns, has_false_alarm_row):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("variant", "preprocessing", "seed", "actual", "predicted", "count", "row_percent"))
        for (variant, seed), counts in matrices.items():
            percentages = row_percent(counts)
            for i, actual in enumerate(rows):
                for j, predicted in enumerate(columns):
                    if has_false_alarm_row and (i, j) == (4, 4):
                        continue
                    percent = f"{percentages[i, j]:.4f}" if counts[i].sum() else ""
                    writer.writerow((variant, VARIANTS[variant], seed, actual, predicted, counts[i, j], percent))


def plot_overview(title, subtitle, rows, columns, matrices, has_false_alarm_row, seed="all"):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.subplots_adjust(left=.10, right=.97, bottom=.12, top=.80, wspace=.42, hspace=.48)
    fig.text(.10, .950, title, fontsize=23, weight="bold", color="#172c40")
    fig.text(.10, .903, subtitle, fontsize=11, color="#344a5e")
    seed_label = "Counts pooled across seeds 11, 23, and 37." if seed == "all" else f"Counts for seed {seed}."
    fig.text(.10, .872, f"{seed_label} Percentages use the total for each row.",
             fontsize=10, color="#344a5e")
    for ax, (variant, counts) in zip(axes.flat, matrices.items()):
        percent = row_percent(counts)
        masked = np.ma.array(percent, mask=np.zeros(percent.shape, dtype=bool))
        if has_false_alarm_row:
            masked.mask[4, 4] = True
        cmap = matplotlib.colormaps["Blues"].with_extremes(bad="#eceef1")
        image = ax.imshow(masked, cmap=cmap, vmin=0, vmax=100, aspect="equal")
        ax.set_title(f"V{variant}  {VARIANTS[variant]}", loc="left", pad=9, fontsize=12, weight="bold")
        short_columns = [f"D{j + 1}" if label in DRONES else label for j, label in enumerate(columns)]
        ax.set_xticks(range(len(columns)), short_columns, fontsize=8)
        ax.set_yticks(range(len(rows)), rows, fontsize=8)
        ax.tick_params(length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, j in np.ndindex(counts.shape):
            if masked.mask[i, j]:
                cell = "—"
            elif counts[i].sum():
                cell = f"{percent[i, j]:.1f}%\n{counts[i, j]:,}"
            else:
                cell = "—\n0"
            color = "white" if percent[i, j] >= 58 else "#14283a"
            ax.text(j, i, cell, ha="center", va="center", fontsize=8, color=color)

    axes.flat[-1].set_axis_off()
    colorbar_ax = axes.flat[-1].inset_axes([.07, .57, .70, .055])
    colorbar = fig.colorbar(image, cax=colorbar_ax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    colorbar.ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    colorbar.ax.tick_params(labelsize=8)
    axes.flat[-1].text(.07, .70, "Share of actual row", fontsize=10, weight="bold", color="#172c40")
    axes.flat[-1].text(.07, .28, "Each cell shows\nrow percentage and count.",
                       fontsize=10, color="#344a5e")
    fig.text(.10, .043, "Rows = actual identity   |   Columns = predicted identity   |   D1–D4 = Drone 1–Drone 4",
             fontsize=11, color="#344a5e")
    return fig


def main():
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Export containing evaluation files and validation best.json files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    matrices, provenance = collect(args.source)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, (title, subtitle, rows, columns) in SPECS.items():
        per_seed = matrices[name]
        pooled = {variant: sum(per_seed[variant, seed] for seed in SEEDS) for variant in VARIANTS}
        csv_matrices = {(variant, "all"): counts for variant, counts in pooled.items()} | per_seed
        has_false_alarm_row = name == "test_detection_and_identity"
        save_matrix_csv(args.output / f"{name}.csv", csv_matrices, rows, columns, has_false_alarm_row)
        fig = plot_overview(title, subtitle, rows, columns, pooled, has_false_alarm_row)
        fig.savefig(args.output / f"{name}.png", dpi=180, facecolor="white")
        plt.close(fig)
    with (args.output / "run_sources.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("variant", "seed", "test_run", "prediction_sha256", "final_checkpoint",
                         "final_checkpoint_sha256", "validation_best_reference", "validation_epoch",
                         "validation_checkpoint_sha256"))
        writer.writerows(provenance)
    print(f"Saved {len(SPECS)} confusion matrix figures and corresponding CSVs for {len(provenance)} model pairs.")


if __name__ == "__main__":
    main()
