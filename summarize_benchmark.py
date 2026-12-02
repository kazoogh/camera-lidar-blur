"""Create the benchmark tables, comparison figure, and trained-weights archive."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from benchmark_models import BACKBONES, SEEDS
from experiment import BLUR_RADII, MODELS, MODEL_LABELS, ROOT, write_csv

METRICS = ("macro_f1", "pedestrian_recall", "car_recall", "accuracy")
BLUR_LABELS = ("Clean", "Mild", "Moderate", "Heavy")


def read_scores(directory, split):
    combined = []
    for backbone in BACKBONES:
        path = directory / backbone / f"{split}_metrics.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or any(row["backbone"] != backbone or row["split"] != split for row in rows):
            raise ValueError(f"Invalid backbone or split in {path}.")
        combined.extend(rows)
    return combined


def summarize(scores):
    indexed = {
        (r["backbone"], r["scene"], int(r["blur_radius"]), int(r["seed"]), r["model"]): r
        for r in scores
    }
    scenes = sorted({r["scene"] for r in scores})
    expected = set(product(BACKBONES, scenes, BLUR_RADII, SEEDS, MODELS))
    if len(indexed) != len(scores) or set(indexed) != expected or "all" not in scenes:
        raise ValueError("The benchmark has missing or duplicate conditions.")

    supports = {}
    for (_, scene, _, _, _), row in indexed.items():
        support = (int(row["cars"]), int(row["pedestrians"]))
        if supports.setdefault(scene, support) != support:
            raise ValueError(f"The number of crops changes between runs in {scene}.")

    summary = []
    for backbone, scene, radius in product(BACKBONES, scenes, BLUR_RADII):
        camera_rows = [indexed[backbone, scene, radius, seed, MODELS[0]] for seed in SEEDS]
        fusion_rows = [indexed[backbone, scene, radius, seed, MODELS[1]] for seed in SEEDS]
        for metric in METRICS:
            camera = [float(row[metric]) for row in camera_rows]
            fusion = [float(row[metric]) for row in fusion_rows]
            deltas = [b - a for a, b in zip(camera, fusion, strict=True)]
            summary.append({
                "backbone": backbone, "name": BACKBONES[backbone][0], "scene": scene,
                "metric": metric, "blur_radius": radius, "seeds": len(SEEDS),
                "cars": supports[scene][0], "pedestrians": supports[scene][1],
                "camera_mean": mean(camera), "camera_min": min(camera), "camera_max": max(camera),
                "fusion_mean": mean(fusion), "fusion_min": min(fusion), "fusion_max": max(fusion),
                "delta_mean": mean(deltas), "delta_min": min(deltas), "delta_max": max(deltas),
                "seeds_fusion_better": sum(value > 0 for value in deltas),
            })
    return summary


def plot_comparison(summary, path):
    scores = {(row["backbone"], row["blur_radius"]): row for row in summary
              if row["scene"] == "all" and row["metric"] == "macro_f1"}
    heaviest = BLUR_RADII[-1]
    ranked = sorted(BACKBONES, key=lambda name: scores[name, heaviest]["fusion_mean"], reverse=True)
    changes = np.array([[100 * scores[name, blur]["delta_mean"] for blur in BLUR_RADII] for name in ranked])
    camera = [scores[name, heaviest]["camera_mean"] for name in ranked]
    fusion = [scores[name, heaviest]["fusion_mean"] for name in ranked]
    count = scores[ranked[0], heaviest]["cars"] + scores[ranked[0], heaviest]["pedestrians"]

    fig, (heatmap, dots) = plt.subplots(
        1, 2, figsize=(11.2, 6.6), sharey=True, width_ratios=(1.07, 1), layout="constrained",
    )
    fig.suptitle(f"Does LiDAR help when the camera gets blurry?\n"
                 f"10 image backbones · {count:,} held-out crops · Means across 5 training seeds",
                 fontsize=15, fontweight="bold")
    scale = max(1, float(np.max(np.abs(changes))))
    colors = LinearSegmentedColormap.from_list("fusion_gain", ["#a85028", "#faf9f5", "#246784"])
    heatmap.imshow(changes, cmap=colors, norm=TwoSlopeNorm(0, -scale, scale), aspect="auto")
    heatmap.set(
        title="Change in macro-F1 with LiDAR\n(percentage points)",
        xticks=list(range(len(BLUR_RADII))), xticklabels=BLUR_LABELS,
        yticks=list(range(len(ranked))), yticklabels=[BACKBONES[name][0] for name in ranked],
    )
    for i, j in np.ndindex(changes.shape):
        change = float(changes[i, j])
        text = "0.0" if abs(change) < 0.05 else f"{change:+.1f}"
        heatmap.text(j, i, text, ha="center", va="center",
                     color="white" if abs(change) > scale * 0.65 else "#17252d")
    heatmap.tick_params(length=0, pad=6)

    y = np.arange(len(ranked))
    dots.hlines(y, np.minimum(camera, fusion), np.maximum(camera, fusion), color="#829196", linewidth=1.5)
    dots.scatter(camera, y, color="#4a6980", marker="o", s=40, label=MODEL_LABELS[MODELS[0]])
    dots.scatter(fusion, y, color="#ae5431", marker="D", s=35, label=MODEL_LABELS[MODELS[1]])
    dots.set(title="Performance under heavy blur", xlabel="Macro-F1", xlim=(0, 1), ylim=(len(ranked) - 0.5, -0.5))
    dots.tick_params(axis="y", length=0, labelleft=False)
    dots.grid(axis="x", alpha=0.22)
    dots.legend(loc="lower center", bbox_to_anchor=(0.5, -0.20), ncols=2, frameon=False)
    fig.savefig(path.with_suffix(".png"), dpi=220)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def archive_weights(directory):
    run_metadata = []
    model_paths = []
    manifest_hashes = set()
    for backbone in BACKBONES:
        path = directory / backbone / "models.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        protocol = saved["protocol"]
        if protocol["backbone"] != backbone or set(saved["variants"]) != set(SEEDS):
            raise ValueError(f"Unexpected backbone or seeds in {path}.")
        if any(set(heads) != set(MODELS) for heads in saved["variants"].values()):
            raise ValueError(f"Missing trained head in {path}.")
        manifest_hashes.add(protocol["manifest_sha256"])
        run_metadata.append({
            **protocol, "frozen_parameters": saved["encoder_parameters"],
            "trained_heads": len(SEEDS) * len(MODELS), "fit_seconds": saved["fit_seconds"],
        })
        model_paths.append(path)
    if len(manifest_hashes) != 1:
        raise ValueError("The runs used different dataset manifests.")

    metadata = {
        "pytorch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "checkpoint_contents": "Trained heads, LiDAR normalization, and exact frozen backbone weight identifiers.",
        "backbones": run_metadata,
    }
    archive_path = directory / "trained_weights.zip"
    temporary = archive_path.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr("benchmark_manifest.json", json.dumps(metadata, indent=2) + "\n")
        for path in model_paths:
            bundle.write(path, path.relative_to(directory).as_posix())
    temporary.replace(archive_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs" / "model-benchmark")
    parser.add_argument("--split", required=True, choices=("validation", "test"))
    args = parser.parse_args()
    scores = read_scores(args.runs, args.split)
    rows = summarize(scores)
    write_csv(args.runs / f"{args.split}_scores_all_seeds.csv", scores)
    write_csv(args.runs / f"{args.split}_summary.csv", rows)
    if args.split == "test":
        plot_comparison(rows, args.runs / "test_comparison")
        archive_weights(args.runs)
    print(f"Saved {len(scores):,} per-seed scores and {len(rows):,} summaries in {args.runs}.")


if __name__ == "__main__":
    main()
