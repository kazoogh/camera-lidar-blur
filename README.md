# Can LiDAR help when the camera gets blurry?

This project measures how well two classifiers recognize cars and pedestrians as camera crops get blurrier. Both use the same frozen pretrained MobileNetV3 image encoder and the same classifier-head architecture. The fusion version also sees basic statistics from LiDAR points projected into each 2D crop.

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

The first training run fetches the pretrained MobileNetV3 weights if they are missing. The dataset, generated crops, environment, and weights cache are local to each clone.

## Prepared data

The front-camera setup produces 2,405 annotated crops from ten driving scenes.

| Split | Scenes | Cars | Pedestrians | Total |
|---|---:|---:|---:|---:|
| Train | 7 | 987 | 360 | 1,347 |
| Validation | 1 | 94 | 173 | 267 |
| Held-out test | 2 | 585 | 206 | 791 |

## Where things are

| Item | Location |
|---|---|
| Official nuScenes Mini archive and extracted files | `data/v1.0-mini.tgz` and `data/nuScenes/` |
| Prepared camera crops, labels, and LiDAR features | `data/prepared/` |
| Split and class counts | `data/prepared/summary.json` |
| Visual checks of camera–LiDAR alignment | `data/prepared/alignment_car.png` and `data/prepared/alignment_pedestrian.png` |
| Project Python and cached pretrained weights | `.venv/` and `.cache/torch/` |
| Future trained models and results | `runs/baseline/` |

## When you are ready to train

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

To rebuild the prepared crops and manifest from the extracted archive, run `.\.venv\Scripts\python.exe prepare_data.py`. The default uses the front camera and reserves one official mini training scene for validation. The official mini validation scenes serve as this project’s held-out test scenes. Frames and object tracks stay within their scene split. The data includes crops with no projected LiDAR returns.

The labeled 2D crops are projected from dataset annotations and are given to both models. The experiment measures classification with known object locations. LiDAR statistics come from raw points within the 2D crop, which can include background points. The blur is simulated and the scene count is small.

## Sources

- [Caesar et al., nuScenes: A Multimodal Dataset for Autonomous Driving, CVPR 2020](https://arxiv.org/abs/1903.11027)
- [nuScenes Mini download](https://www.nuscenes.org/data/v1.0-mini.tgz)
- [Official nuScenes tutorial](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/tutorials/nuscenes_tutorial.ipynb)
- [Torchvision MobileNetV3 Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)
