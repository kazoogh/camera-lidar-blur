import csv
from pathlib import Path
from statistics import mean

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "runs" / "poster-assets"
DEST = ROOT / "output" / "pdf" / "camera-lidar-blur-poster.pdf"
TITLE = "How does LiDAR affect autonomous driving when the camera is blurred?"
W, H = 1920, 1080
SCALE = 1.8
NAVY = "#122a3a"
INK = "#172d3a"
MUTED = "#415966"
SOFT = "#d9e2e4"
PALE = "#edf3f3"
PAPER = "#f9fbfa"
GREEN = "#146859"
ORANGE = "#a3452c"
RED = "#e00122"
WHITE = "#ffffff"

for name, filename in (("Body", "segoeui.ttf"), ("Strong", "seguisb.ttf"), ("Bold", "segoeuib.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(Path("C:/Windows/Fonts") / filename)))

DEST.parent.mkdir(parents=True, exist_ok=True)
c = Canvas(str(DEST), pagesize=(W * SCALE, H * SCALE), pageCompression=1)
c.setTitle(TITLE)
c.setAuthor("Chris Farah, Colin Hill, Cyrus Speicher, Jack Keller, Jason Galanie, Kevin Chu")
c.setSubject(
    "University of Cincinnati Deep Learning project poster. "
    "Example imagery from nuScenes Mini (Motional), with crop, blur, and overlay adjustments. "
    "CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/."
)
c.scale(SCALE, SCALE)


def rect(x, top, width, height, fill):
    c.setFillColor(HexColor(fill))
    c.rect(x, H - top - height, width, height, fill=1, stroke=0)


def line(x0, y0, x1, y1, color=SOFT, width=1):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x0, H - y0, x1, H - y1)


def text(x, top, value, size=20, font="Body", color=INK, align="left"):
    c.setFont(font, size)
    c.setFillColor(HexColor(color))
    draw = {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align]
    draw(x, H - top - size * 0.83, value)


def para(x, top, width, content, size=19, leading=26, color=MUTED):
    for i, row in enumerate(simpleSplit(content, "Body", size, width)):
        text(x, top + i * leading, row, size, color=color)


def read_csv(name):
    folder = ROOT / "output" / "results" / "blur-augmented"
    with (folder / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


training = read_csv("test_training_averages.csv")
fusion = read_csv("test_summary.csv")
radii = ("0", "2", "5", "10")
sensor_names = {"camera": "Camera Only", "camera_lidar": "Camera + LiDAR"}
heavy = sorted(
    (r for r in fusion if r["scene"] == "all" and r["metric"] == "macro_f1" and r["blur_radius"] == "10"),
    key=lambda r: float(r["delta_mean"]),
    reverse=True,
)
assert len(heavy) == 10
transformer_ids = {"vit_b_16", "swin_t"}
backbone_names = {row["backbone"]: row["name"] for row in heavy}
backbone_colors = dict(zip(backbone_names, (
    "#0069a8", "#a1401a", "#325e2a", "#7550a4", "#8d165c",
    "#007b79", "#4f5360", "#9c5900", "#606820", "#564538",
), strict=True))
curves = {
    (row["backbone"], row["model"], row["blur_radius"]): row
    for row in read_csv("test_training_comparison.csv")
    if row["scene"] == "all" and row["metric"] == "macro_f1"
}
assert set(curves) == {
    (backbone, sensor, radius)
    for backbone in backbone_names for sensor in sensor_names for radius in radii
}

rect(0, 0, W, H, PAPER)
rect(0, 0, W, 192, NAVY)
rect(0, 0, W, 7, RED)
text(48, 24, "UNIVERSITY OF CINCINNATI  /  CS 6073 DEEP LEARNING", 17, "Strong", "#c5d7de")
text(46, 52, TITLE, 52, "Bold", WHITE)
text(49, 115, "A benchmark across ten image backbones on cars and pedestrians in nuScenes Mini", 25, "Body", "#d8e8eb")
text(49, 153, "Chris Farah, Colin Hill, Cyrus Speicher, Jack Keller, Jason Galanie, Kevin Chu", 21, "Strong", WHITE)
line(462, 216, 462, 998)
line(1301, 216, 1301, 998)

left, mid, right = 48, 486, 1324
text(left, 216, "Data and Task", 29, "Bold")
para(left, 260, 398, "Given a front-camera crop from nuScenes Mini [1], classify the object as a car or pedestrian.")
rect(left, 315, 392, 27, PALE)
for x, label, align in ((left + 9, "Scene Split", "left"), (left + 257, "Scenes", "right"), (left + 379, "Crops", "right")):
    text(x, 321, label, 16, "Strong", MUTED, align)
for i, (split, scenes, crops) in enumerate((("Training", "7", "1,347"), ("Validation", "1", "267"), ("Test", "2", "791"))):
    top = 342 + i * 27
    line(left, top + 27, left + 392, top + 27)
    text(left + 9, top + 4, split, 18)
    text(left + 257, top + 4, scenes, 18, align="right")
    text(left + 379, top + 4, crops, 18, align="right")
for i, (split, cars, pedestrians) in enumerate((
    ("Training", 987, 360), ("Validation", 94, 173), ("Test", 585, 206),
)):
    text(left, 431 + i * 20, f"{split} - {cars} Cars / {pedestrians} Pedestrians", 16, color=MUTED)

text(left, 498, "Camera and LiDAR Inputs", 27, "Bold")
columns = (("clean", "Clean Camera"), ("blur", "Heavy Blur"), ("lidar", "LiDAR Overlay"))
for i, (_, label) in enumerate(columns):
    x = left + 82 + i * 104
    text(x + 48.5, 534, label, 15, "Strong", MUTED, "center")
for j, subject in enumerate(("car", "pedestrian")):
    y = 558 + j * 105
    text(left, y + 39, subject.capitalize(), 16, "Strong")
    for i, (variant, _) in enumerate(columns):
        x = left + 82 + i * 104
        c.drawImage(ImageReader(ASSETS / f"{subject}-{variant}.png"), x, H - y - 97, width=97, height=97)
text(left, 800, "Paired Training", 27, "Bold")
text(left, 837, "Ten frozen pretrained encoders feed paired heads.", 17, color=MUTED)
text(left, 860, "Fusion adds seven LiDAR statistics per crop.", 17, color=MUTED)
para(left, 890, 398, "Five seeds and 16 epochs per configuration. Clean validation macro-F1 selects checkpoints.", 17, 23)
para(left, 943, 398, "Mixed-blur training cycles through Gaussian radii of 0, 2, 5 and 10 px on 160-px crops.", 16, 21)

text(mid, 216, "Training with Blur Improves Robustness", 30, "Bold")
text(mid, 260, "Macro-F1 averaged over five seeds for each backbone and sensor setup", 18, color=MUTED)


def stroke_curve(points, color, width, dashed=False):
    c.saveState()
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.setLineJoin(1)
    if dashed:
        c.setDash(4, 2.6)
    path = c.beginPath()
    x, y = points[0]
    path.moveTo(x, H - y)
    for x, y in points[1:]:
        path.lineTo(x, H - y)
    c.drawPath(path, stroke=1)
    c.restoreState()


def plot(field, heading, x0, x1, with_ticks):
    top, bottom = 319, 452
    minimum, maximum = 0.2, 1
    xs = [x0 + 16 + i * (x1 - x0 - 32) / 3 for i in range(4)]
    text((x0 + x1) / 2, 287, heading, 19, "Strong", INK, "center")
    for tick in (0.2, 0.4, 0.6, 0.8, 1):
        y = bottom - (tick - minimum) / (maximum - minimum) * (bottom - top)
        line(x0, y, x1, y, SOFT, 1)
        if with_ticks:
            text(x0 - 9, y - 7, f"{tick:.1f}", 13, color=MUTED, align="right")
    for model in sensor_names:
        for backbone, color in backbone_colors.items():
            scores = [float(curves[backbone, model, radius][field]) for radius in radii]
            assert all(minimum <= score <= maximum for score in scores)
            ys = [bottom - (score - minimum) / (maximum - minimum) * (bottom - top) for score in scores]
            stroke_curve(list(zip(xs, ys, strict=True)), color, 1.75, dashed=model == "camera_lidar")
    for x, label in zip(xs, ("Clean", "Mild", "Moderate", "Heavy"), strict=True):
        text(x, 460, label, 15, color=MUTED, align="center")


plot("clean_training_mean", "Clean-Only Training", 530, 866, True)
plot("blur_training_mean", "Mixed-Blur Training", 922, 1257, False)
for i, (backbone, name) in enumerate(backbone_names.items()):
    row, column = divmod(i, 5)
    x, y = mid + 4 + column * 157, 484 + row * 19
    line(x, y + 7, x + 16, y + 7, backbone_colors[backbone], 2.8)
    text(x + 22, y, name, 13.2, "Strong", MUTED)
for x, model in zip((714, 894), sensor_names, strict=True):
    stroke_curve([(x, 528), (x + 27, 528)], INK, 2, dashed=model == "camera_lidar")
    text(x + 33, 520, sensor_names[model], 15, color=MUTED)
rect(mid, 545, 790, 77, PALE)
text(mid + 13, 553, "Heavy-Blur Accuracy", 19, "Bold")
text(mid + 13, 578, "Same 791 test crops in both columns.", 15, color=MUTED)
text(mid + 13, 599, "Accuracy is the share of crops labeled correctly.", 15, color=MUTED)
line(mid + 340, 556, mid + 340, 611, "#c8d8db")
text(1100, 553, "Clean-Only Training", 15, "Strong", MUTED, "right")
text(1262, 553, "Mixed-Blur Training", 15, "Strong", MUTED, "right")
for j, model in enumerate(sensor_names):
    value = next(r for r in training if r["model"] == model and r["metric"] == "accuracy" and r["blur_radius"] == "10")
    y = 574 + j * 22
    text(mid + 354, y + 2, sensor_names[model], 16, "Strong")
    text(1100, y, f"{float(value['clean_training_mean']):.1%}", 19, "Strong", INK, "right")
    text(1262, y, f"{float(value['blur_training_mean']):.1%}", 19, "Bold", GREEN, "right")

text(mid, 632, "LiDAR Effect by Backbone", 27, "Bold")
text(1274, 641, "T = Transformer", 15, color=MUTED, align="right")
text(mid, 668, "Heavy blur after mixed-blur training. Table shows mean macro-F1 and change with LiDAR.", 17, color=MUTED)
rect(mid, 696, 790, 30, PALE)
headers = (
    (mid + 10, "Backbone", "left"),
    (843, "Camera Only", "right"),
    (984, "Camera + LiDAR", "right"),
    (1105, "Δ F1 (pp)", "right"),
    (1260, "Seeds Improved", "right"),
)
for x, name, align in headers:
    text(x, 703, name, 16, "Strong", MUTED, align)
column_maxima = {
    key: max(float(row[key]) for row in heavy)
    for key in ("camera_mean", "fusion_mean", "delta_mean", "seeds_fusion_better")
}
for i, row in enumerate(heavy):
    y = 726 + i * 26
    if i % 2 == 0:
        rect(mid, y, 790, 26, "#f0f5f5")
    delta = 100 * float(row["delta_mean"])
    leading = {key for key, maximum in column_maxima.items() if float(row[key]) == maximum}
    kind = "T" if row["backbone"] in transformer_ids else "CNN"
    text(mid + 10, y + 4, f"{row['name']} - {kind}", 18, "Strong" if i < 2 else "Body")
    text(843, y + 4, f"{float(row['camera_mean']):.3f}", 18,
         "Bold" if "camera_mean" in leading else "Body", align="right")
    text(984, y + 4, f"{float(row['fusion_mean']):.3f}", 18,
         "Bold" if "fusion_mean" in leading else "Body", align="right")
    text(1105, y + 4, f"{delta:+.1f}", 18,
         "Bold" if "delta_mean" in leading else "Strong", GREEN if delta > 0 else ORANGE, "right")
    text(1260, y + 4, f"{row['seeds_fusion_better']} / 5", 18,
         "Bold" if "seeds_fusion_better" in leading else "Body", align="right")

text(right, 216, "Who benefits from LiDAR?", 29, "Bold")
text(right, 260, "Heavy blur after mixed-blur training", 18, color=MUTED)
text(right, 288, "5 of 10", 69, "Bold", GREEN)
text(right + 232, 307, "backbones improved", 25, "Strong")
text(right + 232, 338, "on average with LiDAR", 21, color=MUTED)
text(right, 361, "Mean macro-F1 rose from 0.731 to 0.735 with LiDAR.", 16, color=MUTED)
line(right, 383, 1870, 383)


def recall_cell(metric, label, x):
    rows = [r for r in fusion if r["scene"] == "all" and r["metric"] == metric and r["blur_radius"] == "10"]
    assert len(rows) == 10
    before = sum(float(r["camera_mean"]) for r in rows) / len(rows)
    after = sum(float(r["fusion_mean"]) for r in rows) / len(rows)
    text(x, 404, label, 19, "Strong")
    text(x, 430, f"{before:.1%}  →  {after:.1%}", 31, "Bold", GREEN if after > before else ORANGE)


recall_cell("pedestrian_recall", "Pedestrian Recall", right)
recall_cell("car_recall", "Car Recall", right + 275)
text(right, 474, "Camera Only → Camera + LiDAR. Means across ten backbones.", 16, color=MUTED)
line(right, 502, 1870, 502)

text(right, 518, "CNNs and Transformers", 25, "Bold")
text(right, 552, "Mean macro-F1 under heavy blur after mixed-blur training", 17, color=MUTED)
rect(right, 579, 546, 26, PALE)
text(right + 9, 585, "Model Family", 15, "Strong", MUTED)
text(1688, 585, "Camera Only", 15, "Strong", MUTED, "right")
text(1860, 585, "Camera + LiDAR", 15, "Strong", MUTED, "right")
family_groups = (
    ("CNNs", [row for row in heavy if row["backbone"] not in transformer_ids]),
    ("Transformers", [row for row in heavy if row["backbone"] in transformer_ids]),
)
for index, (family, rows) in enumerate(family_groups):
    y = 605 + index * 26
    if index == 1:
        rect(right, y, 546, 26, "#f0f5f5")
    text(right + 9, y + 4, f"{len(rows)} {family}", 17)
    for x, key in ((1688, "camera_mean"), (1860, "fusion_mean")):
        score = mean(float(row[key]) for row in rows)
        text(x, y + 4, f"{score:.4f}", 17, "Bold" if index == 1 else "Body", align="right")

text(right, 670, "CNNs averaged higher under heavy blur with clean-only training.", 17, color=MUTED)
line(right, 705, 1870, 705)

text(right, 724, "Why Clean-Trained Fusion Scored Lower", 22, "Bold")
para(right, 757, 542, "LiDAR improved pedestrian recall and lowered car recall. Cars made up 74% of the test crops, so lower car recall pulled accuracy down.", 17, 22)

text(right, 831, "Limits and Next Experiment", 23, "Bold")
para(right, 869, 542, "Two test drives, simulated blur, and known 2D object locations. Projected LiDAR points can include background returns.", 17, 22)
para(right, 930, 541, "A learned spatial LiDAR encoder could test whether preserving point layout improves fusion [2, 3].", 17, 22)

line(48, 1019, 1872, 1019)
text(48, 1038, "REFERENCES", 14, "Bold", MUTED)
for x, label, url in (
    (159, "[1] Caesar et al., nuScenes, CVPR 2020", "https://arxiv.org/abs/1903.11027"),
    (650, "[2] Liu et al., BEVFusion, ICRA 2023", "https://arxiv.org/abs/2205.13542"),
    (1140, "[3] Yan et al., Cross Modal Transformer, ICCV 2023", "https://arxiv.org/abs/2301.01283"),
):
    text(x, 1038, label, 15, "Body", MUTED)
    width = pdfmetrics.stringWidth(label, "Body", 15)
    c.linkURL(url, (x, H - 1058, x + width, H - 1034), relative=1, thickness=0)

c.showPage()
c.save()
print(DEST)
