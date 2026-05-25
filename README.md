# Traffic Sign Detection with YOLOv8

A desktop application for end-to-end traffic sign detection built on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) with a Tkinter GUI. Covers the full pipeline — data preprocessing, model training, evaluation, and inference — across 58 traffic sign classes.

---

## Features

- Load and preprocess annotated CSV data (imputation, YOLO coordinate normalisation, encoding)
- K-Means clustering to visualise bounding-box size distribution
- Configurable train / val / test splits (80/10/10, 85/10/5, 90/10/0, 70/15/15)
- One-click YOLOv8 training in a background thread
- In-app metrics (precision, recall, F1, mAP@0.5, mAP@0.5:0.95) and training plots
- Single-image inference with progressive zoom (1×, 1.5×, 2×) for small signs

---

## Requirements

```bash
pip install ultralytics opencv-python pillow pandas numpy scikit-learn matplotlib
```

---

## Usage

```bash
python Traffic_Road_Sign_Detection.py
```

Then follow the GUI steps in order:

1. **Import File** — load `annotations.csv`
2. **Missing Value Handling → Scaling → Encoding** — preprocess the data
3. **K-Means Clustering** — (optional) inspect sign-size clusters
4. **Split** — choose a train/val/test ratio
5. **Train** — trains for 50 epochs at 640 px, batch 16
6. **Show Metrics / Show Graphs** — evaluate the trained model
7. **Test Image** — run inference on a single image

---

## Dataset

`annotations.csv` contains 6 164 bounding-box annotations across 5 998 images.

| Column | Description |
|---|---|
| `file_name` | Image filename |
| `width`, `height` | Image dimensions (pixels) |
| `x1`, `y1`, `x2`, `y2` | Bounding box corners (pixels) |
| `category` | Class ID (0 – 57) |

---

## Project Structure

```
├── Traffic_Road_Sign_Detection.py  # GUI application
├── YOLO_model.py                   # Training, evaluation & inference
├── annotations.csv                 # Annotations
├── yolov8n.pt                      # Pre-trained YOLOv8 Nano weights
├── images/                         # Raw dataset images
├── yolo_dataset/                   # Auto-generated YOLO-format dataset
└── runs/detect/train2/weights/     # Trained model checkpoint (best.pt)
```
