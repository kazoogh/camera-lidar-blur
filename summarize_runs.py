"""Summarize repeated runs of the same camera-blur experiment."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment import BLUR_RADII, IMAGE_SIZE, MODELS, MODEL_LABELS, ROOT, write_csv

METRICS = {"macro_f1": "Macro-F1", "pedestrian_recall": "Pedestrian recall"}
COLORS = ("#305A88", "#AD4D29")


def read_run(run, split):
    with (run / f"{split}_metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["scene"], int(row["blur_radius"]), row["model"]): row
        for row in rows
    }


def summarize(runs):
    keys = set(runs[0])
    if any(set(run) != keys for run in runs):
        raise ValueError("Every run must cover the same scenes, blur levels and models.")

    rows = []
    for scene in sorted({key[0] for key in keys}):
        for radius in BLUR_RADII:
            first_rows = [run[scene, radius, MODELS[0]] for run in runs]
            second_rows = [run[scene, radius, MODELS[1]] for run in runs]
            supports = {(int(row["cars"]), int(row["pedestrians"])) for row in first_rows + second_rows}
            if len(supports) != 1:
                raise ValueError(f"Support differs across runs for {scene}, blur radius {radius}.")
            cars, pedestrians = supports.pop()
            for metric in METRICS:
                camera = [float(row[metric]) for row in first_rows]
                fusion = [float(row[metric]) for row in second_rows]
                deltas = [b - a for a, b in zip(camera, fusion, strict=True)]
                rows.append({
                    "scene": scene, "blur_radius": radius, "metric": metric, "runs": len(runs),
                    "cars": cars, "pedestrians": pedestrians,
                    "camera_mean": mean(camera), "camera_min": min(camera), "camera_max": max(camera),
                    "fusion_mean": mean(fusion), "fusion_min": min(fusion), "fusion_max": max(fusion),
                    "fusion_delta_mean": mean(deltas), "fusion_delta_min": min(deltas),
                    "fusion_delta_max": max(deltas),
                })
    return rows


def save_comparison(rows, split, output):
    pooled = [row for row in rows if row["scene"] == "all"]
    info = pooled[0]
    crops = info["cars"] + info["pedestrians"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(
        f"Camera blur and object classification\n{split.title()} · {crops:,} crops · Mean and range across {info['runs']} training seeds",
        fontsize=13, fontweight="semibold",
    )
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        series = [row for row in pooled if row["metric"] == metric]
        for prefix, name, color in zip(("camera", "fusion"), MODELS, COLORS, strict=True):
            ax.fill_between(
                BLUR_RADII, [row[f"{prefix}_min"] for row in series],
                [row[f"{prefix}_max"] for row in series], color=color, alpha=0.13,
            )
            ax.plot(
                BLUR_RADII, [row[f"{prefix}_mean"] for row in series],
                color=color, marker="o", linewidth=2, label=MODEL_LABELS[name],
            )
        ax.set(
            title=label, xlabel=f"Blur radius (pixels on a {IMAGE_SIZE} px crop)",
            xticks=BLUR_RADII, ylim=(0, 1.03),
        )
        ax.grid(axis="y", alpha=0.22)
    axes[0].legend(loc="lower left")
    fig.savefig(output / f"{split}_comparison.png", dpi=220)
    fig.savefig(output / f"{split}_comparison.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "comparison")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if len(args.runs) < 2 or len({run.resolve() for run in args.runs}) != len(args.runs):
        parser.error("Provide at least two distinct experiment run folders.")
    results = summarize([read_run(run, args.split) for run in args.runs])
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / f"{args.split}_summary.csv", results)
    save_comparison(results, args.split, args.out)
    print(f"Saved {args.split} comparison to {args.out}.")


if __name__ == "__main__":
    main()
