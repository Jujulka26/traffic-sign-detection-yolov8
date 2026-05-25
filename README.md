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

- Python: 3.10+

```bash
pip install -r requirements.txt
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

## Quickstart

1. Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the application:

```bash
python Traffic_Road_Sign_Detection.py
```

Expected: the Tkinter GUI opens; use the steps under **Usage** to preprocess, train, and test.

## Notes

- The repository currently includes `yolov8n.pt` (pre-trained weights). Consider using Git LFS for large model files, or remove the file and provide a download link to keep the repository lightweight.
- Training reproductions depend on hardware; GPU (CUDA) is strongly recommended for reasonable training times. Default training settings: 50 epochs, 640 px, batch 16 (as used by the GUI).
- For reproducible installs, pin dependency versions in `requirements.txt`.

## License

This project is released under a permissive license — add a `LICENSE` file to choose a specific license (e.g., MIT, Apache-2.0) or replace this line with your preferred terms.
