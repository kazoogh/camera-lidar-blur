"""Train or evaluate the camera blur experiment; each action is explicit."""

import argparse
import csv
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from prepare_data import CLASSES, LIDAR_FEATURES, ROOT

IMAGE_SIZE = 160
BLUR_RADII = (0, 2, 5, 10)
MODELS = ("camera", "camera_lidar")
MODEL_LABELS = {"camera": "Camera only", "camera_lidar": "Camera + LiDAR"}
ENCODER_WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1


class CropDataset(Dataset):
    def __init__(self, directory, rows, blur_radius):
        self.directory = directory
        self.rows = rows
        self.blur_radius = blur_radius

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.directory / self.rows[index]["crop"]) as original:
            image = original.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        if self.blur_radius:
            image = image.filter(ImageFilter.GaussianBlur(radius=self.blur_radius))
        return torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1)


def load_encoder(device):
    torch.hub.set_dir(str(ROOT / ".cache" / "torch"))
    encoder = mobilenet_v3_small(weights=ENCODER_WEIGHTS)
    encoder.classifier = nn.Identity()
    return encoder.eval().to(device)


@torch.inference_mode()
def encode(directory, rows, blur_radius, encoder, device, batch_size, encoder_size=IMAGE_SIZE):
    batches = DataLoader(
        CropDataset(directory, rows, blur_radius),
        batch_size=batch_size,
        pin_memory=device.type == "cuda",
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    features = []
    for images in batches:
        images = images.to(device, non_blocking=True).float() / 255
        if encoder_size != IMAGE_SIZE:
            images = F.interpolate(images, size=(encoder_size, encoder_size), mode="bilinear", align_corners=False)
        features.append(encoder((images - mean) / std).float().cpu())
    return torch.cat(features).clone()


def inputs_for(rows):
    lidar = torch.tensor([[float(row[name]) for name in LIDAR_FEATURES] for row in rows])
    labels = torch.tensor([CLASSES.index(row["label"]) for row in rows])
    return lidar, labels


def classifier_inputs(image_features, lidar_features, mean, scale, model_name):
    lidar_features = (lidar_features - mean) / scale
    if model_name == "camera":
        lidar_features = torch.zeros_like(lidar_features)
    return torch.cat((image_features, lidar_features), dim=1)


def make_head(input_size):
    return nn.Sequential(nn.Linear(input_size, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, len(CLASSES)))


@torch.inference_mode()
def predict(model, features, device):
    model.eval()
    return model(features.to(device)).argmax(dim=1).cpu()


def metrics(labels, predictions):
    return {
        "macro_f1": float(f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "pedestrian_recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "car_recall": float(recall_score(labels, predictions, pos_label=0, zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
    }


def fit_head(train_x, train_y, validation_x, validation_y, device, epochs, seed, name, *, verbose=True):
    torch.manual_seed(seed)
    model = make_head(train_x.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    class_weights = train_y.bincount(minlength=len(CLASSES)).float().reciprocal()
    loss_function = nn.CrossEntropyLoss(weight=class_weights.to(device))
    shuffle_generator = torch.Generator().manual_seed(seed)
    augmented = train_x.ndim == 3
    if augmented:
        # A random starting severity per crop covers every severity once in each cycle.
        crop_indices = torch.arange(len(train_y))
        severity_count = train_x.shape[0]
        offsets = torch.randint(severity_count, (len(train_y),), generator=torch.Generator().manual_seed(seed))
    best_score = -1.0
    for epoch in range(1, epochs + 1):
        epoch_features = train_x
        if augmented:
            severity = (offsets + epoch - 1) % severity_count
            epoch_features = train_x[severity, crop_indices]
        batches = DataLoader(
            TensorDataset(epoch_features, train_y), batch_size=64, shuffle=True,
            generator=shuffle_generator,
        )
        model.train()
        for features, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            batch_loss = loss_function(model(features.to(device)), labels.to(device))
            batch_loss.backward()
            optimizer.step()
        scores = metrics(validation_y, predict(model, validation_x, device))
        if verbose:
            print(f"{name} epoch {epoch:02d} | clean validation macro-F1 {scores['macro_f1']:.3f}", flush=True)
        if scores["macro_f1"] > best_score:
            best_score = scores["macro_f1"]
            best_epoch = epoch
            best_weights = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
    return {"weights": best_weights, "validation_macro_f1": best_score, "epoch": best_epoch}


def train(args, directory, rows, manifest_hash, device):
    checkpoint = args.run / "models.pt"
    if checkpoint.exists():
        raise SystemExit(f"{checkpoint} already exists. Choose a new --run folder to keep it.")
    encoder = load_encoder(device)
    train_rows = [row for row in rows if row["split"] == "train"]
    validation_rows = [row for row in rows if row["split"] == "validation"]
    print(f"Encoding {len(train_rows)} training and {len(validation_rows)} clean validation crops.", flush=True)
    train_images = encode(directory, train_rows, 0, encoder, device, args.image_batch)
    validation_images = encode(directory, validation_rows, 0, encoder, device, args.image_batch)
    train_lidar, train_y = inputs_for(train_rows)
    validation_lidar, validation_y = inputs_for(validation_rows)
    mean = train_lidar.mean(dim=0)
    scale = train_lidar.std(dim=0, unbiased=False).clamp_min(1e-6)

    variants = {}
    for name in MODELS:
        train_x = classifier_inputs(train_images, train_lidar, mean, scale, name)
        validation_x = classifier_inputs(validation_images, validation_lidar, mean, scale, name)
        variants[name] = fit_head(train_x, train_y, validation_x, validation_y, device, args.epochs, args.seed, name)
    args.run.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".pt.tmp")
    torch.save({
        "variants": variants, "lidar_mean": mean, "lidar_scale": scale,
        "input_size": train_x.shape[1], "manifest_sha256": manifest_hash,
        "seed": args.seed, "epochs": args.epochs,
    }, temporary)
    temporary.replace(checkpoint)
    print(f"Saved the two trained variants to {checkpoint}.")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_chart(path, score_rows, split):
    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    for model_name in MODELS:
        values = [
            row["macro_f1"] for row in score_rows
            if row["model"] == model_name and row["scene"] == "all"
        ]
        ax.plot(BLUR_RADII, values, marker="o", linewidth=2, label=MODEL_LABELS[model_name])
    ax.set(
        title=f"Car and pedestrian classification under camera blur ({split})",
        xlabel=f"Gaussian blur radius (pixels on a {IMAGE_SIZE} px crop)",
        ylabel="Macro-F1",
        xticks=BLUR_RADII,
        ylim=(0, 1.03),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(path, dpi=200)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def evaluate(args, directory, rows, manifest_hash, device):
    checkpoint = args.run / "models.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"Train the two classifiers first. Expected {checkpoint}.")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["manifest_sha256"] != manifest_hash:
        raise SystemExit("The data manifest has changed since training. Fit a new run for this dataset.")
    rows = [row for row in rows if row["split"] == args.split]
    lidar, labels = inputs_for(rows)
    scenes = sorted({row["scene"] for row in rows})
    groups = {"all": torch.ones(len(rows), dtype=torch.bool)}
    groups.update({scene: torch.tensor([row["scene"] == scene for row in rows]) for scene in scenes})
    encoder = load_encoder(device)
    models = {}
    for name in MODELS:
        model = make_head(saved["input_size"]).to(device)
        model.load_state_dict(saved["variants"][name]["weights"])
        models[name] = model

    score_rows, prediction_rows = [], []
    for radius in BLUR_RADII:
        print(f"Encoding {len(rows)} {args.split} crops at blur radius {radius}.", flush=True)
        images = encode(directory, rows, radius, encoder, device, args.image_batch)
        for name, model in models.items():
            features = classifier_inputs(images, lidar, saved["lidar_mean"], saved["lidar_scale"], name)
            predictions = predict(model, features, device)
            for scene, mask in groups.items():
                score_rows.append({
                    "split": args.split, "scene": scene, "model": name, "blur_radius": radius,
                    "cars": int((labels[mask] == 0).sum()), "pedestrians": int((labels[mask] == 1).sum()),
                    **metrics(labels[mask], predictions[mask]),
                })
            for row, prediction in zip(rows, predictions.tolist()):
                prediction_rows.append({
                    "sample_id": row["sample_id"], "crop": row["crop"], "scene": row["scene"],
                    "label": row["label"], "model": name, "blur_radius": radius,
                    "prediction": CLASSES[prediction],
                })

    write_csv(args.run / f"{args.split}_metrics.csv", score_rows)
    write_csv(args.run / f"{args.split}_predictions.csv", prediction_rows)
    save_chart(args.run / f"{args.split}_blur_curve.png", score_rows, args.split)
    print(f"Saved {args.split} scores, predictions and chart to {args.run}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--epochs", type=int, default=16)
    train_parser.add_argument("--seed", type=int, default=42)
    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--split", choices=("validation", "test"), default="validation")
    for subparser in (train_parser, evaluate_parser):
        subparser.add_argument("--data", type=Path, default=ROOT / "data" / "prepared")
        subparser.add_argument("--run", type=Path, default=ROOT / "runs" / "baseline")
        subparser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
        subparser.add_argument("--image-batch", type=int, default=64)
    args = parser.parse_args()
    if args.image_batch < 1 or (args.action == "train" and args.epochs < 1):
        parser.error("Batch size and epochs must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("PyTorch cannot access CUDA.")
    kind = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(kind)
    print(f"Using {torch.cuda.get_device_name(device) if kind == 'cuda' else 'CPU'}.", flush=True)

    manifest = args.data / "samples.csv"
    if not manifest.is_file():
        parser.error(f"Missing {manifest}. Run prepare_data.py first.")
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    action = train if args.action == "train" else evaluate
    action(args, args.data, rows, manifest_hash, device)


if __name__ == "__main__":
    main()
