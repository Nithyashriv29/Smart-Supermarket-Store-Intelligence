import pathlib, shutil, zipfile, yaml, cv2
import numpy as np
from ultralytics import YOLO

ROOT = pathlib.Path(r"d:\WIPRO_project\Retail_Analytics_CV")
MODEL_PATH = ROOT / "models" / "billing_yolov8.pt"
DS_DIR = ROOT / "data" / "billing_dataset"
OUT_PRED = ROOT / "data" / "outputs" / "eval_predictions"
VIDEO_OUT = ROOT / "data" / "raw_videos" / "checkout.mp4"

# 1. Locate dataset in Downloads (extracted folder or zip)
home = pathlib.Path.home()
candidates = [
    home / "Downloads",
    home / "OneDrive" / "Documents" / "Downloads",
    home / "OneDrive" / "Downloads",
]

if not (DS_DIR / "data.yaml").exists():
    DS_DIR.mkdir(parents=True, exist_ok=True)
    found = False
    for folder in candidates:
        extracted = folder / "Supermarket Products.v1i.yolov8"
        zip_file = folder / "Supermarket Products.v1i.yolov8.zip"
        if extracted.exists() and (extracted / "data.yaml").exists():
            shutil.copytree(extracted, DS_DIR, dirs_exist_ok=True)
            found = True
            break
        elif zip_file.exists():
            with zipfile.ZipFile(zip_file, "r") as zf:
                zf.extractall(DS_DIR)
            found = True
            break
    if not found:
        raise FileNotFoundError("Supermarket Products.v1i.yolov8 dataset not found in Downloads!")

# 2. Fix local paths inside data.yaml for Windows validation
yaml_path = DS_DIR / "data.yaml"
cfg = yaml.safe_load(yaml_path.read_text())
cfg["path"] = str(DS_DIR.resolve())
cfg["train"] = "train/images"
cfg["val"] = "valid/images"
cfg["test"] = "test/images"
yaml_path.write_text(yaml.safe_dump(cfg))

# 3. Load trained custom YOLOv8 model
print("\n" + "=" * 60)
print(f"Loading Custom Model: {MODEL_PATH}")
model = YOLO(str(MODEL_PATH))

# 4. Run validation to compute exact Accuracy Metrics (Precision, Recall, mAP)
print("\n--- RUNNING MODEL ACCURACY EVALUATION (VALIDATION SET) ---")
metrics = model.val(data=str(yaml_path), split="val", verbose=False)
print(f"Overall Precision : {metrics.box.mp * 100:.2f}%")
print(f"Overall Recall    : {metrics.box.mr * 100:.2f}%")
print(f"mAP@0.50          : {metrics.box.map50 * 100:.2f}%")
print(f"mAP@0.50:0.95     : {metrics.box.map * 100:.2f}%")

# 5. Run automated detection on unseen Test + Valid images & print per-item accuracy
test_imgs = sorted((DS_DIR / "test" / "images").glob("*.*"))
if not test_imgs:
    test_imgs = sorted((DS_DIR / "valid" / "images").glob("*.*"))

print(f"\n--- RUNNING AUTOMATED DETECTION ON {len(test_imgs)} TEST IMAGES ---")
results = model.predict(
    source=[str(p) for p in test_imgs],
    conf=0.50,
    save=True,
    project=str(ROOT / "data" / "outputs"),
    name="eval_predictions",
    exist_ok=True,
    verbose=False,
)

for img_path, res in zip(test_imgs, results):
    if res.boxes is not None and len(res.boxes) > 0:
        dets = [
            f"{model.names[int(c)]} ({float(conf)*100:.1f}% accuracy)"
            for c, conf in zip(res.boxes.cls, res.boxes.conf)
        ]
        print(f"  {img_path.name:<35} -> {', '.join(dets)}")
    else:
        print(f"  {img_path.name:<35} -> No object detected")

print(f"\nAnnotated test images saved to: {OUT_PRED}")

# 6. Auto-generate checkout.mp4 from test images for hands-free pipeline & dashboard demo
VIDEO_OUT.parent.mkdir(parents=True, exist_ok=True)
writer = cv2.VideoWriter(str(VIDEO_OUT), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1280, 720))
for img_path in test_imgs:
    img = cv2.imread(str(img_path))
    if img is None:
        continue
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    resized = cv2.resize(img, (560, 340))
    canvas[190:530, 360:920] = resized  # centered inside checkout_zone
    for _ in range(15):  # 1.5s per product (> 8 confirm_frames)
        writer.write(canvas)
writer.release()
print(f"Hands-free demo video created at: {VIDEO_OUT}")
print("=" * 60 + "\n")