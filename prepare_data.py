"""Prepare identical camera crops and projected LiDAR features for both models."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import view_points
from nuscenes.utils.splits import mini_train, mini_val
from PIL import ImageDraw

ROOT = Path(__file__).resolve().parent
CLASSES = ("car", "pedestrian")
PEDESTRIAN_CATEGORIES = {
    "human.pedestrian.adult", "human.pedestrian.child",
    "human.pedestrian.construction_worker", "human.pedestrian.police_officer",
}
LIDAR_FEATURES = (
    "log_point_count", "depth_p10", "depth_median", "depth_p90",
    "depth_std", "x_spread", "y_spread",
)
FIELDS = (
    "sample_id", "crop", "split", "scene", "camera", "instance_token",
    "label", "point_count", *LIDAR_FEATURES,
)


def class_name(category):
    if category == "vehicle.car":
        return "car"
    if category in PEDESTRIAN_CATEGORIES:
        return "pedestrian"
    return None


def image_bounds(box, intrinsics, width, height):
    corners = box.corners()
    if np.any(corners[2] <= 1):
        return None
    x, y = view_points(corners, intrinsics, normalize=True)[:2]
    x0, y0 = max(0, int(np.floor(x.min()))), max(0, int(np.floor(y.min())))
    x1, y1 = min(width, int(np.ceil(x.max()))), min(height, int(np.ceil(y.max())))
    if x1 - x0 < 18 or y1 - y0 < 18:
        return None
    return x0, y0, x1, y1


def summarize_points(points, depths, bounds):
    x0, y0, x1, y1 = bounds
    x, y = points[:2]
    inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    depth = depths[inside]
    count = len(depth)
    if not count:
        return count, (0.0,) * len(LIDAR_FEATURES), inside

    p10, median, p90 = np.percentile(depth, (10, 50, 90))
    values = (
        np.log1p(count), p10, median, p90, depth.std(),
        x[inside].std() / (x1 - x0), y[inside].std() / (y1 - y0),
    )
    return count, values, inside


def save_alignment_preview(image, projected, bounds, destination):
    overlay = image.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    for x, y in projected[:2].T:
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill="#33f1d2")
    draw.rectangle(bounds, outline="#ffbf47", width=3)
    x0, y0, x1, y1 = bounds
    pad_x = max(140, x1 - x0)
    pad_y = max(100, (y1 - y0) // 2)
    overlay = overlay.crop((
        max(0, x0 - pad_x), max(0, y0 - pad_y),
        min(image.width, x1 + pad_x), min(image.height, y1 + pad_y),
    ))
    overlay.thumbnail((1000, 600))
    overlay.save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "nuScenes")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "prepared")
    parser.add_argument("--validation-scene", nargs="+", default=["scene-0061"], choices=mini_train)
    parser.add_argument("--cameras", nargs="+", default=["CAM_FRONT"], choices=[
        "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK",
        "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
    ])
    args = parser.parse_args()
    if len(set(args.cameras)) != len(args.cameras):
        parser.error("Specify each camera at most once.")
    if len(set(args.validation_scene)) >= len(mini_train):
        parser.error("Leave at least one official mini training scene for fitting.")

    nusc = NuScenes(version="v1.0-mini", dataroot=str(args.raw), verbose=False)
    scene_names = {scene["token"]: scene["name"] for scene in nusc.scene}
    train_scenes = set(mini_train) - set(args.validation_scene)
    scene_splits = {scene: "train" for scene in train_scenes}
    scene_splits.update({scene: "validation" for scene in args.validation_scene})
    scene_splits.update({scene: "test" for scene in mini_val})
    crop_dir = args.out / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    preview_labels = set()
    rows = []

    for sample in nusc.sample:
        scene = scene_names[sample["scene_token"]]
        split = scene_splits[scene]
        if not sample["prev"]:
            print(f"Preparing {scene} ({split}).", flush=True)
        lidar_token = sample["data"]["LIDAR_TOP"]
        annotations = {
            token: nusc.get("sample_annotation", token)
            for token in sample["anns"]
        }
        selected_tokens = [
            token for token, annotation in annotations.items()
            if class_name(annotation["category_name"]) and annotation["visibility_token"] != "1"
        ]
        if not selected_tokens:
            continue

        assigned_tokens = set()
        for camera in args.cameras:
            camera_token = sample["data"][camera]
            _, boxes, intrinsics = nusc.get_sample_data(
                camera_token, selected_anntokens=selected_tokens,
            )
            if not boxes:
                continue
            points, depths, image = nusc.explorer.map_pointcloud_to_image(lidar_token, camera_token)
            width, height = image.size
            with image:
                for box in boxes:
                    if box.token in assigned_tokens:
                        continue
                    bounds = image_bounds(box, intrinsics, width, height)
                    if bounds is None:
                        continue
                    annotation = annotations[box.token]
                    label = class_name(annotation["category_name"])
                    sample_id = f"{box.token}_{camera}"
                    relative_crop = f"crops/{sample_id}.jpg"
                    count, features, inside = summarize_points(points, depths, bounds)
                    image.crop(bounds).convert("RGB").save(args.out / relative_crop, quality=95)
                    rows.append({
                        "sample_id": sample_id, "crop": relative_crop, "split": split,
                        "scene": scene, "camera": camera, "instance_token": annotation["instance_token"],
                        "label": label, "point_count": count, **dict(zip(LIDAR_FEATURES, features)),
                    })
                    assigned_tokens.add(box.token)
                    x0, y0, x1, y1 = bounds
                    clearly_framed = (
                        width * 0.05 < x0 < x1 < width * 0.95
                        and height * 0.05 < y0 < y1 < height * 0.95
                        and x1 - x0 >= 44 and y1 - y0 >= 50
                        and annotation["visibility_token"] == "4"
                    )
                    if split == "train" and label not in preview_labels and count >= 25 and clearly_framed:
                        save_alignment_preview(
                            image, points[:, inside], bounds, args.out / f"alignment_{label}.png",
                        )
                        preview_labels.add(label)

    label_counts = Counter((row["split"], row["label"]) for row in rows)
    counts_by_split = {
        split: {name: label_counts[split, name] for name in CLASSES}
        for split in ("train", "validation", "test")
    }
    for split, counts in counts_by_split.items():
        if not all(counts.values()):
            raise RuntimeError(f"Both classes are required in {split}. Found {counts}.")
    tracks_by_split = {
        split: {r["instance_token"] for r in rows if r["split"] == split}
        for split in counts_by_split
    }
    if any(tracks_by_split[a] & tracks_by_split[b] for a, b in (
        ("train", "validation"), ("train", "test"), ("validation", "test"),
    )):
        raise RuntimeError("An object track crossed a dataset split.")

    manifest = args.out / "samples.csv"
    temporary = manifest.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(manifest)
    summary = {
        "cameras": args.cameras,
        "counts_by_split": counts_by_split,
        "scenes": scene_splits,
        "tracks_by_split": {split: len(tracks) for split, tracks in tracks_by_split.items()},
        "zero_point_crops": sum(row["point_count"] == 0 for row in rows),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
