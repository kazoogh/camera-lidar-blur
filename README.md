# Can LiDAR help when the camera gets blurry?

This project measures how well classifiers recognize cars and pedestrians as camera crops get blurrier. Each image encoder is paired with two classifier heads. The fusion version also sees basic statistics from LiDAR points projected into each 2D crop.

## Poster, results, and weights

- [Presentation poster](output/pdf/camera-lidar-blur-poster.pdf)
- [Clean-only benchmark results](output/results/model-benchmark/) and [trained weights](output/weights/clean-only-trained-weights.zip)
- [Mixed-blur benchmark results](output/results/blur-augmented/) and [trained weights](output/weights/mixed-blur-trained-weights.zip)
- [Clean-only vs. mixed-blur comparison figure](output/results/blur-augmented/test_training_comparison.svg)

Each weights archive contains 100 trained classifier heads, LiDAR normalization values, and the exact references for the frozen image encoders. The original datasets and pretrained encoders are downloaded during setup.

## Set up a fresh clone on Windows

Use Python 3.12 and an NVIDIA GPU with a CUDA-compatible driver. From the cloned folder, verify that `python --version` shows Python 3.12, then create the environment and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" --extra-index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install "nuscenes-devkit==1.2.0" "scikit-learn==1.9.1"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

Download the 4.2 GB nuScenes Mini archive from its publisher, extract it, and generate the prepared data locally.

```powershell
New-Item -ItemType Directory -Force data/nuScenes | Out-Null
curl.exe --fail --location --retry 3 --output data/v1.0-mini.tgz https://www.nuscenes.org/data/v1.0-mini.tgz
tar.exe -xf data/v1.0-mini.tgz -C data/nuScenes
.\.venv\Scripts\python.exe prepare_data.py
```

Training fetches the pretrained TorchVision weights if they are missing. The dataset, generated crops, environment, and weights cache are local to each clone.

## Prepared data

The front-camera setup produces 2,405 annotated crops from ten driving scenes.

| Split | Scenes | Cars | Pedestrians | Total |
|---|---:|---:|---:|---:|
| Train | 7 | 987 | 360 | 1,347 |
| Validation | 1 | 94 | 173 | 267 |
| Held-out test | 2 | 585 | 206 | 791 |

## Ten-backbone benchmark

The expanded experiment compares MobileNetV3-Small, ResNet-18, DenseNet-121, EfficientNet-B0, ShuffleNetV2 1.0×, SqueezeNet 1.1, RegNetY-400MF, ConvNeXt-Tiny, ViT-B/16, and Swin-T. The pretrained image encoders stay frozen. The camera-only and camera-plus-LiDAR heads each train for 16 epochs with five matched seeds per pair.

The 160-pixel camera inputs receive Gaussian blur at radii 0, 2, 5, and 10. All encoders receive the same 224-pixel resized input. The LiDAR values and crop regions stay fixed across the blur sweep. Training uses clean crops, and clean validation macro-F1 selects each head's checkpoint.

```powershell
.\.venv\Scripts\python.exe benchmark_models.py fit
.\.venv\Scripts\python.exe summarize_benchmark.py --split validation
.\.venv\Scripts\python.exe benchmark_models.py test
.\.venv\Scripts\python.exe summarize_benchmark.py --split test
```

The outputs are in `runs/model-benchmark/`. The PNG and SVG figures compare all ten models. The score and summary CSVs include pooled and per-scene macro-F1, car recall, pedestrian recall, and accuracy. Each backbone folder has its individual predictions and both heads for all five seeds. The `trained_weights.zip` archive includes the trained heads, LiDAR normalization, and exact TorchVision weight identifiers and URLs needed to reconstruct the frozen encoders. The benchmark test split is the same two scenes used for the MobileNetV3 pilot.

## Training with blurred images

This experiment exposes each training crop to clean, mild, moderate, and heavy blur once every four epochs. The starting blur level is randomly assigned per crop and training seed. Both sensor configurations see the same sequence. The number of training examples per epoch, class weights, seeds, backbones, and clean-validation checkpoint rule match the clean-only benchmark.

```powershell
.\.venv\Scripts\python.exe benchmark_models.py fit --augment-blur --out runs/blur-augmented
.\.venv\Scripts\python.exe compare_training.py --split validation
.\.venv\Scripts\python.exe benchmark_models.py test --augment-blur --out runs/blur-augmented
.\.venv\Scripts\python.exe summarize_benchmark.py --split test --runs runs/blur-augmented
.\.venv\Scripts\python.exe compare_training.py --split test
```

The new checkpoints, paired comparison tables, and figures are saved in `runs/blur-augmented/`. The evaluation reuses the original benchmark scenes and simulated blur settings so the results can be compared directly.

## Where things are

| Item | Location |
|---|---|
| Official nuScenes Mini archive and extracted files | `data/v1.0-mini.tgz` and `data/nuScenes/` |
| Prepared camera crops, labels, and LiDAR features | `data/prepared/` |
| Split and class counts | `data/prepared/summary.json` |
| Visual checks of camera–LiDAR alignment | `data/prepared/alignment_car.png` and `data/prepared/alignment_pedestrian.png` |
| Project Python and cached pretrained weights | `.venv/` and `.cache/torch/` |
| Expanded benchmark weights and results | `runs/model-benchmark/` |
| Original MobileNetV3 pilot | `runs/baseline/` |

## Reproduce the original MobileNetV3 pilot

Run these from PowerShell in this folder. The first command trains both classifier heads on clean crops and selects one checkpoint per model using clean validation macro-F1. The second compares both models on the validation scene at blur radii of 0, 2, 5, and 10 pixels on a 160-pixel resized crop.

```powershell
.\.venv\Scripts\python.exe experiment.py train --device cuda
.\.venv\Scripts\python.exe experiment.py evaluate --split validation --device cuda
```

Once you have settled on the experiment settings, use the two held-out scenes for the final results.

```powershell
.\.venv\Scripts\python.exe experiment.py evaluate --split test --device cuda
```

Evaluation exports a macro-F1 line chart in PNG and SVG, a CSV with macro-F1, pedestrian recall and accuracy, and a prediction CSV for choosing example cases. The metrics CSV includes pooled scores and scores for each individual scene. To keep different training attempts, pass the same new `--run runs/<name>` to the train and evaluate commands.

The repeated comparison uses seeds 42 (the default run), 17, 73, 101, and 133. To reproduce it, train and evaluate each of the additional seeds in its own run folder, then combine them with the default run.

```powershell
foreach ($seed in 17, 73, 101, 133) {
    .\.venv\Scripts\python.exe experiment.py train --device cuda --seed $seed --run "runs/seed-$seed"
    .\.venv\Scripts\python.exe experiment.py evaluate --device cuda --split validation --run "runs/seed-$seed"
}
.\.venv\Scripts\python.exe summarize_runs.py --split validation runs/baseline runs/seed-17 runs/seed-73 runs/seed-101 runs/seed-133
```

Use `--split test` for each evaluation and the summary after finalizing the protocol. The summary reports paired score differences and writes a chart with the mean and observed range across training seeds. This range describes differences between training runs on the same scenes.

To rebuild the prepared crops and manifest from the extracted archive, run `.\.venv\Scripts\python.exe prepare_data.py`. The default uses the front camera and reserves one official mini training scene for validation. The official mini validation scenes serve as this project’s held-out test scenes. Frames and object tracks stay within their scene split. The data includes crops with no projected LiDAR returns.

The labeled 2D crops are projected from dataset annotations and are given to both models. The experiment measures classification with known object locations. LiDAR statistics come from raw points within the 2D crop, which can include background points. The blur is simulated and the scene count is small.

## Rebuild the poster

With the default prepared data and Segoe UI installed on Windows, run the following commands. The poster uses the committed benchmark results.

```powershell
.\.venv\Scripts\python.exe -m pip install reportlab
.\.venv\Scripts\python.exe -m poster.prepare_assets
.\.venv\Scripts\python.exe -m poster.build_poster
```

The poster examples are adapted from Motional's nuScenes Mini. The example images are cropped, resized, blurred, and overlaid with projected LiDAR points. The [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/) applies to those examples, and use of the dataset and data-derived material is subject to the [nuScenes terms](https://www.nuscenes.org/terms-of-use).

## Sources

- [Caesar et al., nuScenes: A Multimodal Dataset for Autonomous Driving, CVPR 2020](https://arxiv.org/abs/1903.11027)
- [nuScenes Mini download](https://www.nuscenes.org/data/v1.0-mini.tgz)
- [Official nuScenes tutorial](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/tutorials/nuscenes_tutorial.ipynb)
- [Torchvision MobileNetV3 Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)
- [TorchVision pretrained backbones](https://docs.pytorch.org/vision/stable/models.html)
