"""Rebuild the camera and LiDAR examples in the project poster."""

import csv

from nuscenes.nuscenes import NuScenes
from PIL import Image, ImageDraw, ImageFilter

from prepare_data import ROOT, image_bounds, summarize_points

SAMPLE_IDS = {
    "car": "d23f2dd5e5da4013a50f537c8025fc38_CAM_FRONT",
    "pedestrian": "cefb2a06a7f342bda4bd1a4ecec8fa87_CAM_FRONT",
}


def render_example(nusc, prepared, assets, row):
    label = row["label"]
    annotation_token = row["sample_id"].split("_", 1)[0]
    annotation = nusc.get("sample_annotation", annotation_token)
    sample = nusc.get("sample", annotation["sample_token"])
    camera_token = sample["data"][row["camera"]]
    _, boxes, intrinsics = nusc.get_sample_data(camera_token, selected_anntokens=[annotation_token])
    points, depths, frame = nusc.explorer.map_pointcloud_to_image(sample["data"]["LIDAR_TOP"], camera_token)
    with frame:
        bounds = image_bounds(boxes[0], intrinsics, frame.width, frame.height)
    if bounds is None:
        raise ValueError("The poster example could not be projected into the front camera.")
    x0, y0, x1, y1 = bounds

    with Image.open(prepared / row["crop"]) as image:
        crop = image.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR)
    clean = crop.resize((480, 480), Image.Resampling.BICUBIC)
    blur = crop.filter(ImageFilter.GaussianBlur(10)).resize((480, 480), Image.Resampling.BICUBIC)
    clean.save(assets / f"{label}-clean.png")
    blur.save(assets / f"{label}-blur.png")

    overlay = Image.blend(clean, Image.new("RGB", clean.size, "#112331"), 0.40)
    draw = ImageDraw.Draw(overlay)
    _, _, mask = summarize_points(points, depths, bounds)
    for x, y in points[:2, mask].T:
        u = (x - x0) * 480 / (x1 - x0)
        v = (y - y0) * 480 / (y1 - y0)
        draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill="#62f4e8")
    overlay.save(assets / f"{label}-lidar.png")


def main():
    prepared = ROOT / "data" / "prepared"
    assets = ROOT / "runs" / "poster-assets"
    assets.mkdir(parents=True, exist_ok=True)
    with (prepared / "samples.csv").open(newline="", encoding="utf-8") as manifest:
        rows = {
            row["label"]: row for row in csv.DictReader(manifest)
            if row["sample_id"] == SAMPLE_IDS.get(row["label"])
        }
    if rows.keys() != SAMPLE_IDS.keys():
        raise ValueError("Rebuild the prepared dataset with prepare_data.py and the default settings.")

    nusc = NuScenes(version="v1.0-mini", dataroot=str(ROOT / "data" / "nuScenes"), verbose=False)
    for row in rows.values():
        render_example(nusc, prepared, assets, row)
    print(f"Saved the poster examples to {assets}.")


if __name__ == "__main__":
    main()
