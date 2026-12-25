# Traffic Sign Detection with YOLOv8

A desktop application for end-to-end traffic sign detection built on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) with a Tkinter GUI. Covers the full pipeline — data preprocessing, model training, evaluation, and inference — across 58 traffic sign classes.

---

## Features

- Load and preprocess annotated CSV or Excel data (imputation, YOLO coordinate normalisation, encoding)
- Dataset cleaning: leaves out copied pictures and annotations that belong to another picture
- K-Means clustering to visualise bounding-box size distribution
- Configurable train / val / test splits (80/10/10, 85/10/5, 90/10/0, 70/15/15) that never put photos of the same sign in two parts
- One-click YOLOv8 training in a background thread
- In-app metrics (precision, recall, F1, mAP@0.5, mAP@0.5:0.95) and training plots
- Single-image inference with progressive zoom (1×, 1.5×, 2×) for small signs

---

## Results

Measured on 238 pictures of signs the model was not trained on:

| Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| 0.923 | 0.872 | 0.897 | 0.932 | 0.885 |

In the app, the best guess is right for 227 of these 238 pictures. The test covers 50 of the 58 classes. The other 8 have too few different signs to keep one apart, so all their pictures are used for training.

An earlier version scored 0.995 mAP@0.5. That score was too good to be true: 84% of the test pictures were exact copies of training pictures. **Show Metrics** repeats the measurement above.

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
5. **Start Train** — trains for 40 epochs at 224 px, batch 16 (about 2 hours without a graphics card)
6. **Show Metrics / Show Graphs** — evaluate the trained model
7. **Test Image** — run inference on a single image

The trained model is included, so steps 6 and 7 work straight away. After your own training the app uses your newest model.

### Tests

```bash
python -m unittest discover tests
```

---

## Dataset

`annotations.csv` contains 6 164 bounding-box annotations across 5 998 images. 2 398 of these images are different, the rest are exact copies. 166 annotations have a size that does not match their image. The app leaves both out when it splits the data.

| Column | Description |
|---|---|
| `file_name` | Image filename |
| `width`, `height` | Image dimensions (pixels) |
| `x1`, `y1`, `x2`, `y2` | Bounding box corners (pixels) |
| `category` | Class ID (0 – 57) |

---

## Project Structure

```
├── Traffic_Road_Sign_Detection.py  # The window
├── YOLO_model.py                   # Training, evaluation & inference
├── dataset.py                      # Cleaning, splitting & YOLO format
├── annotations.csv                 # Annotations
├── images/                         # Raw dataset images
├── yolov8n.pt                      # Pre-trained YOLOv8 Nano weights
├── model/                          # The trained model, its history & its split
├── tests/                          # Tests
├── yolo_dataset/                   # Made by the app when training (not in git)
└── runs/                           # Your own trainings (not in git)
```
