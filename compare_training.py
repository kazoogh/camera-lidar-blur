"""Compare matched runs trained on clean crops or a mix of blur levels."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark_models import BACKBONES, SEEDS
from experiment import BLUR_RADII, MODELS, MODEL_LABELS, ROOT, write_csv
from summarize_benchmark import BLUR_LABELS, METRICS, read_scores, summarize


def paired_scores(baseline, augmented):
    def index(rows):
        return {
            (row["backbone"], row["scene"], row["model"], int(row["blur_radius"]), int(row["seed"])): row
            for row in rows
        }

    clean, mixed = index(baseline), index(augmented)
    if clean.keys() != mixed.keys() or len(clean) != len(baseline) or len(mixed) != len(augmented):
        raise ValueError("Both experiments must have the same unique score conditions.")
    if any((clean[key]["cars"], clean[key]["pedestrians"]) != (mixed[key]["cars"], mixed[key]["pedestrians"])
           for key in clean):
        raise ValueError("Both experiments must have the same object counts.")

    scenes = sorted({key[1] for key in clean})
    rows = []
    for backbone, scene, model, radius in product(BACKBONES, scenes, MODELS, BLUR_RADII):
        keys = [(backbone, scene, model, radius, seed) for seed in SEEDS]
        for metric in METRICS:
            a = [float(clean[key][metric]) for key in keys]
            b = [float(mixed[key][metric]) for key in keys]
            difference = [right - left for left, right in zip(a, b, strict=True)]
            rows.append({
                "backbone": backbone, "name": BACKBONES[backbone][0], "scene": scene,
                "model": model, "blur_radius": radius, "metric": metric,
                "clean_training_mean": mean(a), "blur_training_mean": mean(b),
                "training_delta_mean": mean(difference), "training_delta_min": min(difference),
                "training_delta_max": max(difference),
                "seeds_blur_training_better": sum(value > 0 for value in difference),
            })
    return rows


def averages(rows):
    scores = {
        (row["backbone"], row["model"], row["blur_radius"], row["metric"]): row
        for row in rows if row["scene"] == "all"
    }
    results = []
    for model, radius, metric in product(MODELS, BLUR_RADII, METRICS):
        group = [scores[backbone, model, radius, metric] for backbone in BACKBONES]
        results.append({
            "model": model, "blur_radius": radius, "metric": metric,
            "clean_training_mean": mean(row["clean_training_mean"] for row in group),
            "blur_training_mean": mean(row["blur_training_mean"] for row in group),
            "training_delta_mean": mean(row["training_delta_mean"] for row in group),
            "backbones_improved": sum(row["training_delta_mean"] > 0 for row in group),
        })
    return results


def plot_comparison(rows, split, count, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True, layout="constrained")
    fig.suptitle(
        f"Training with a mix of clean and blurred images\n"
        f"{split.title()} · {count:,} crops · 10 backbones · 5 seeds per configuration",
        fontsize=14, fontweight="bold",
    )
    for model, ax in zip(MODELS, axes, strict=True):
        panel = [row for row in rows if row["model"] == model and row["metric"] == "macro_f1"]
        for field, label, color, marker in (
            ("clean_training_mean", "Clean-only training", "#356886", "o"),
            ("blur_training_mean", "Mixed-blur training", "#9f512e", "D"),
        ):
            ax.plot(BLUR_RADII, [row[field] for row in panel], label=label,
                    color=color, marker=marker, linewidth=2.2)
        ax.set(
            title=MODEL_LABELS[model], xlabel="Camera condition",
            xticks=BLUR_RADII, xticklabels=BLUR_LABELS, ylim=(0, 1.04),
        )
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean macro-F1")
    axes[0].legend(loc="lower left", frameon=False)
    for suffix in (".png", ".svg"):
        fig.savefig(path.with_suffix(suffix), dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    parser.add_argument("--baseline", type=Path, default=ROOT / "runs" / "model-benchmark")
    parser.add_argument("--augmented", type=Path, default=ROOT / "runs" / "blur-augmented")
    args = parser.parse_args()
    if args.baseline.resolve() == args.augmented.resolve():
        parser.error("Use distinct baseline and augmentation runs.")
    clean = read_scores(args.baseline, args.split)
    mixed = read_scores(args.augmented, args.split)
    summarize(clean)
    summarize(mixed)
    comparisons = paired_scores(clean, mixed)
    aggregated = averages(comparisons)
    pooled = next(row for row in clean if row["scene"] == "all")
    count = int(pooled["cars"]) + int(pooled["pedestrians"])
    write_csv(args.augmented / f"{args.split}_training_comparison.csv", comparisons)
    write_csv(args.augmented / f"{args.split}_training_averages.csv", aggregated)
    plot_comparison(aggregated, args.split, count, args.augmented / f"{args.split}_training_comparison")
    print(f"Compared clean and mixed-blur training on {count} {args.split} crops.")


if __name__ == "__main__":
    main()
