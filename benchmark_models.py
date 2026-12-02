"""Train and evaluate paired camera and camera–LiDAR heads on ten image encoders."""

import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torchvision.models import get_model, get_model_weights

from experiment import (
    BLUR_RADII, IMAGE_SIZE, MODELS, classifier_inputs, encode, fit_head, inputs_for,
    make_head, metrics, predict, write_csv,
)
from prepare_data import CLASSES, ROOT

BACKBONES = {
    "mobilenet_v3_small": ("MobileNetV3-Small", "classifier"),
    "resnet18": ("ResNet-18", "fc"),
    "densenet121": ("DenseNet-121", "classifier"),
    "efficientnet_b0": ("EfficientNet-B0", "classifier"),
    "shufflenet_v2_x1_0": ("ShuffleNetV2 1.0×", "fc"),
    "squeezenet1_1": ("SqueezeNet 1.1", "spatial"),
    "regnet_y_400mf": ("RegNetY-400MF", "fc"),
    "convnext_tiny": ("ConvNeXt-Tiny", "last"),
    "vit_b_16": ("ViT-B/16", "heads"),
    "swin_t": ("Swin-T", "head"),
}
SEEDS = (42, 17, 73, 101, 133)
ENCODER_SIZE = 224


def load_backbone(name, weights, device):
    model = get_model(name, weights=weights)
    _, readout = BACKBONES[name]
    if readout == "spatial":
        model.classifier = nn.AdaptiveAvgPool2d((1, 1))
    elif readout == "last":
        model.classifier[-1] = nn.Identity()
    else:
        setattr(model, readout, nn.Identity())
    model.requires_grad_(False)
    return model.eval().to(device)


def fit_backbone(args, name, protocol, training, validation, encoder, device):
    start = perf_counter()
    train_images = []
    train_radii = BLUR_RADII if args.augment_blur else (0,)
    for radius in train_radii:
        print(f"  {name} | encoding {len(training)} training crops | blur {radius}", flush=True)
        train_images.append(encode(args.data, training, radius, encoder, device, args.batch_size, ENCODER_SIZE))
    validation_images = encode(args.data, validation, 0, encoder, device, args.batch_size, ENCODER_SIZE)
    train_lidar, train_labels = inputs_for(training)
    validation_lidar, validation_labels = inputs_for(validation)
    mean = train_lidar.mean(dim=0)
    scale = train_lidar.std(dim=0, unbiased=False).clamp_min(1e-6)
    variants = {seed: {} for seed in SEEDS}
    for variant in MODELS:
        features_by_radius = [
            classifier_inputs(features, train_lidar, mean, scale, variant) for features in train_images
        ]
        train_features = torch.stack(features_by_radius) if args.augment_blur else features_by_radius[0]
        validation_features = classifier_inputs(validation_images, validation_lidar, mean, scale, variant)
        for seed in SEEDS:
            variants[seed][variant] = fit_head(
                train_features, train_labels, validation_features, validation_labels,
                device, args.epochs, seed, variant, verbose=False,
            )
            result = variants[seed][variant]
            print(
                f"  {name} | {variant} | seed {seed} | "
                f"epoch {result['epoch']} | clean validation F1 {result['validation_macro_f1']:.3f}",
                flush=True,
            )
    saved = {
        "protocol": protocol,
        "input_size": train_features.shape[-1], "variants": variants,
        "lidar_mean": mean, "lidar_scale": scale,
        "encoder_parameters": sum(parameter.numel() for parameter in encoder.parameters()),
        "fit_seconds": perf_counter() - start,
    }
    return saved, validation_images


def evaluate_backbone(args, name, split, rows, saved, encoder, device, clean_images=None):
    lidar, labels = inputs_for(rows)
    groups = {"all": torch.ones(len(rows), dtype=torch.bool)}
    scene_names = sorted({row["scene"] for row in rows})
    groups.update({scene: torch.tensor([row["scene"] == scene for row in rows]) for scene in scene_names})
    support = {scene: ((labels[mask] == 0).sum().item(), (labels[mask] == 1).sum().item())
               for scene, mask in groups.items()}
    heads = {}
    for seed, variants in saved["variants"].items():
        for variant, trained in variants.items():
            head = make_head(saved["input_size"]).to(device)
            head.load_state_dict(trained["weights"])
            heads[seed, variant] = head

    score_rows, prediction_rows = [], []
    for radius in BLUR_RADII:
        print(f"  {name} | {split} | {len(rows)} crops | blur {radius}", flush=True)
        if radius == 0 and clean_images is not None:
            images = clean_images
        else:
            images = encode(args.data, rows, radius, encoder, device, args.batch_size, ENCODER_SIZE)
        features = {
            variant: classifier_inputs(images, lidar, saved["lidar_mean"], saved["lidar_scale"], variant)
            for variant in MODELS
        }
        for (seed, variant), head in heads.items():
            predictions = predict(head, features[variant], device)
            for scene, mask in groups.items():
                cars, pedestrians = support[scene]
                score_rows.append({
                    "backbone": name, "split": split, "scene": scene, "seed": seed,
                    "model": variant, "blur_radius": radius, "cars": cars, "pedestrians": pedestrians,
                    **metrics(labels[mask], predictions[mask]),
                })
            prediction_rows.extend({
                "sample_id": row["sample_id"], "crop": row["crop"], "scene": row["scene"],
                "label": row["label"], "seed": seed, "model": variant,
                "blur_radius": radius, "prediction": CLASSES[prediction],
            } for row, prediction in zip(rows, predictions.tolist(), strict=True))
    return score_rows, prediction_rows


def run_backbone(args, name, manifest_hash, rows_by_split, device):
    fit = args.stage == "fit"
    split = "validation" if fit else "test"
    run = args.out / name
    checkpoint = run / "models.pt"
    scores_path = run / f"{split}_metrics.csv"
    predictions_path = run / f"{split}_predictions.csv"
    weights = get_model_weights(name).DEFAULT
    protocol = {
        "backbone": name, "pretrained_weights": str(weights), "pretrained_url": weights.url,
        "manifest_sha256": manifest_hash, "seeds": list(SEEDS), "epochs": args.epochs,
        "crop_size": IMAGE_SIZE, "encoder_size": ENCODER_SIZE, "blur_radii": list(BLUR_RADII),
    }
    if args.augment_blur:
        protocol["training_blur"] = {
            "radii": list(BLUR_RADII),
            "schedule": "seeded per-crop start, then one severity per epoch in rotation",
        }
    saved = None
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["protocol"] != protocol:
            raise SystemExit(f"Settings differ from {checkpoint}. Use a new --out folder.")
        if scores_path.is_file() and predictions_path.is_file():
            print(f"{name} already has complete {split} outputs.", flush=True)
            return
    if not fit and (saved is None or not (run / "validation_metrics.csv").is_file()):
        raise SystemExit(f"Complete fitting and validation for {name} before testing.")

    print(f"{BACKBONES[name][0]} | {weights} | {args.stage}", flush=True)
    run.mkdir(parents=True, exist_ok=True)
    encoder = load_backbone(name, weights, device)
    clean_images = None
    if saved is None:
        saved, clean_images = fit_backbone(
            args, name, protocol, rows_by_split["train"], rows_by_split["validation"], encoder, device,
        )
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save(saved, temporary)
        temporary.replace(checkpoint)
        print(f"  Saved ten trained heads in {saved['fit_seconds']:.1f} seconds.", flush=True)

    scores, predictions = evaluate_backbone(args, name, split, rows_by_split[split],
                                             saved, encoder, device, clean_images)
    for path, rows in ((predictions_path, predictions), (scores_path, scores)):
        temporary = path.with_suffix(".csv.tmp")
        write_csv(temporary, rows)
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "prepared")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "model-benchmark")
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    parser.add_argument(
        "--augment-blur", action="store_true",
        help="Rotate each training crop through the four blur levels.",
    )
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("PyTorch cannot access CUDA.")
    device = torch.device(args.device)
    torch.hub.set_dir(str(ROOT / ".cache" / "torch"))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    manifest = args.data / "samples.csv"
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows_by_split = {
        split: [row for row in rows if row["split"] == split]
        for split in ("train", "validation", "test")
    }
    print(f"{args.stage.title()} on {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}.", flush=True)
    for name in args.backbones:
        run_backbone(args, name, manifest_hash, rows_by_split, device)


if __name__ == "__main__":
    main()
