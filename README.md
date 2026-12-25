<div align="center">

# Traffic Sign Detection

**A desktop app that finds and names 58 kinds of traffic signs with YOLOv8**

<p>
  <a href="https://github.com/Jujulka26/traffic-sign-detection-yolov8/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Jujulka26/traffic-sign-detection-yolov8/ci.yml?branch=main&style=flat-square&label=CI"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python%203.11-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="YOLOv8" src="https://img.shields.io/badge/YOLOv8-111F68?style=flat-square&logo=ultralytics&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white">
  <img alt="mAP50 93.2%" src="https://img.shields.io/badge/mAP50%2093.2%25-2E7D32?style=flat-square&logo=&logoColor=white">
</p>

<p>
  <a href="#results">Results</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#dataset">Dataset</a>
</p>

</div>


![Eight test pictures with the detected signs](docs/detections.png)

<p align="center"><i>Signs from the test set, which the model did not see in training</i></p>

The app covers the whole path: clean the data, split it, train, measure and test on your own picture. The trained model is included, so you can try it straight away.

## Results

Measured on 238 pictures of signs the model was not trained on:

| Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| 0.923 | 0.872 | 0.897 | 0.932 | 0.885 |

In the app, the best guess is right for 227 of these 238 pictures. The test covers 50 of the 58 classes. The other 8 have too few different signs to keep one apart, so all their pictures are used for training.

![Loss and mAP during training](docs/training.png)

### Why not 99%?

An earlier version scored 0.995 mAP@0.5. That was too good to be true: 84% of the test pictures were exact copies of training pictures, so the model was tested on what it had memorised.

This version leaves out copies, keeps all photos of the same sign in one part, and was trained again. The new score is lower, and it says how the model does on signs it has never seen. **Show Metrics** in the app repeats the measurement.

## Getting started

```bash
git clone https://github.com/Jujulka26/traffic-sign-detection-yolov8.git
cd traffic-sign-detection-yolov8
pip install ultralytics opencv-python pillow pandas numpy scikit-learn matplotlib
python Traffic_Road_Sign_Detection.py
```

**Try the model:** click **Test Image** and choose a picture.

**Train your own:** follow the steps in the window.

![The app window with the imported table](docs/window.png)

1. **Import File** — load `annotations.csv`
2. **Missing Value Handling → Scaling → Encoding** — preprocess the data
3. **K-Means Clustering** — (optional) inspect sign-size clusters
4. **Split** — choose a train/val/test ratio
5. **Start Train** — trains for 40 epochs at 224 px, batch 16 (about 2 hours without a graphics card)
6. **Show Metrics / Show Graphs** — evaluate the trained model
7. **Test Image** — run inference on a single image

The trained model is included, so steps 6 and 7 also work without training. After your own training the app uses your newest model.

## How it works

```mermaid
flowchart LR
    csv["annotations.csv<br/>and images"] --> clean["Clean<br/>no copies, no wrong sizes"]
    clean --> group["Group photos<br/>of the same sign"]
    group --> split["Split<br/>train, val, test"]
    split --> train["Train<br/>YOLOv8 nano, 224 px"]
    train --> eval["Measure<br/>on unseen signs"]
    train --> detect["Detect<br/>zoom 1x, 1.5x, 2x"]
```

- **No mirrored pictures in training:** a mirrored "turn left" is a "turn right"
- **Progressive zoom:** if nothing is found, the app looks again closer to the middle, for small signs
- **K-Means clustering** shows which sign sizes the data has

## Dataset

`annotations.csv` contains 6 164 bounding-box annotations across 5 998 images. 2 398 of these images are different, the rest are exact copies. 166 annotations have a size that does not match their image. The app leaves both out when it splits the data.

| Column | Description |
|---|---|
| `file_name` | Image filename |
| `width`, `height` | Image dimensions (pixels) |
| `x1`, `y1`, `x2`, `y2` | Bounding box corners (pixels) |
| `category` | Class ID (0 – 57) |

## Tests

```bash
python -m unittest discover tests
```

## Project structure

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
