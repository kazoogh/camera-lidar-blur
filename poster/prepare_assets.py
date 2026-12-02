"""Rebuild the camera and LiDAR examples in the project poster."""

import csv

from nuscenes.nuscenes import NuScenes
from PIL import Image, ImageDraw, ImageFilter

from prepare_data import ROOT, image_bounds, summarize_points

SAMPLE_ID = "d23f2dd5e5da4013a50f537c8025fc38_CAM_FRONT"


def main():
    prepared = ROOT / "data" / "prepared"
    assets = ROOT / "runs" / "poster-assets"
    assets.mkdir(parents=True, exist_ok=True)
    with (prepared / "samples.csv").open(newline="", encoding="utf-8") as manifest:
        row = next((row for row in csv.DictReader(manifest) if row["sample_id"] == SAMPLE_ID), None)
    if row is None:
        raise ValueError("Rebuild the prepared dataset with prepare_data.py and the default settings.")

    nusc = NuScenes(version="v1.0-mini", dataroot=str(ROOT / "data" / "nuScenes"), verbose=False)
    annotation_token = SAMPLE_ID.split("_", 1)[0]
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
    clean.save(assets / "clean.png")
    blur.save(assets / "blur.png")

    overlay = Image.blend(clean, Image.new("RGB", clean.size, "#112331"), 0.40)
    draw = ImageDraw.Draw(overlay)
    _, _, mask = summarize_points(points, depths, bounds)
    for x, y in points[:2, mask].T:
        u = (x - x0) * 480 / (x1 - x0)
        v = (y - y0) * 480 / (y1 - y0)
        draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill="#62f4e8")
    overlay.save(assets / "lidar.png")
    print(f"Saved the poster examples to {assets}.")


if __name__ == "__main__":
    main()
