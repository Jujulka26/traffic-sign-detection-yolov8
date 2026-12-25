"""Training, evaluation and detection with YOLOv8. No window code in here."""
import glob
import os
import tempfile

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

import dataset

FOLDER = os.path.dirname(os.path.abspath(__file__))
START_WEIGHTS = os.path.join(FOLDER, "yolov8n.pt")
DATASET_DIR = os.path.join(FOLDER, "yolo_dataset")
RUNS_DIR = os.path.join(FOLDER, "runs", "detect")
SHIPPED_MODEL = os.path.join(FOLDER, "model")  # the trained model in this repo

IMAGE_SIZE = 224  # most pictures are smaller than this
EPOCHS = 40
ZOOM_LEVELS = (1.0, 1.5, 2.0)

class_names = {
    0: "speed_limit_5",
    1: "speed_limit_15",
    2: "speed_limit_30",
    3: "speed_limit_40",
    4: "speed_limit_50",
    5: "speed_limit_60",
    6: "speed_limit_70",
    7: "speed_limit_80",
    8: "do_not_proceed_straight_and_no_left_turn",
    9: "do_not_proceed_straight_and_no_right_turn",
    10: "do_not_proceed_straight",
    11: "no_left_turn",
    12: "no_left_and_right_turn",
    13: "no_right_turn",
    14: "no_overtaking",
    15: "no_u_turn",
    16: "no_motor_vehicles",
    17: "no_honking",
    18: "end_of_speed_limit_40",
    19: "end_of_speed_limit_50",
    20: "proceed_straight_and_turn_right",
    21: "proceed_straight",
    22: "turn_left",
    23: "left_or_right_turn",
    24: "turn_right",
    25: "keep_left",
    26: "keep_right",
    27: "roundabout",
    28: "limited_access_road",
    29: "honking_allowed",
    30: "bicycles_only",
    31: "u_turn",
    32: "turn_left_or_right_to_detour",
    33: "stoplights_ahead",
    34: "caution",
    35: "pedestrian_crossing_ahead",
    36: "cyclists",
    37: "children_ahead",
    38: "curve_right",
    39: "curve_left",
    40: "steep_descent",
    41: "steep_ascent",
    42: "slow",
    43: "side_road_junction_right",
    44: "side_road_junction_left",
    45: "cross_village_junction",
    46: "double_curve_right_then_left",
    47: "railway_crossing_ahead_without_barrier",
    48: "roadworks_ahead",
    49: "multiple_curves",
    50: "railway_crossing_ahead_with_barrier",
    51: "accident_area",
    52: "stop",
    53: "no_entry_for_both_vehicular_traffic_and_pedestrians",
    54: "no_stopping",
    55: "no_entry_for_vehicular_traffic",
    56: "give_way",
    57: "security_check"
}


def model_folder():
    """The newest finished training on this computer, or the shipped model."""
    results = glob.glob(os.path.join(RUNS_DIR, "train*", "results.csv"))
    finished = [
        os.path.dirname(path)
        for path in results
        if os.path.isfile(os.path.join(os.path.dirname(path), "finished"))
    ]
    return max(finished, key=os.path.getmtime) if finished else SHIPPED_MODEL


def weights_path():
    folder = model_folder()
    trained = os.path.join(folder, "weights", "best.pt")
    return trained if os.path.isfile(trained) else os.path.join(folder, "best.pt")


def train(train_df, val_df, test_df, image_dir, epochs=EPOCHS):
    parts = {"train": train_df, "val": val_df, "test": test_df}
    data_path = dataset.write(parts, image_dir, DATASET_DIR, class_names)
    model = YOLO(START_WEIGHTS)
    # fliplr=0: a mirrored "turn left" sign is a "turn right" sign
    model.train(
        data=data_path, epochs=epochs, imgsz=IMAGE_SIZE, batch=16,
        fliplr=0, seed=42, workers=0, project=RUNS_DIR, name="train",
    )
    # Remembers which pictures were kept apart, so the scores stay fair later
    folder = str(model.trainer.save_dir)
    split = pd.concat(rows.assign(part=name) for name, rows in parts.items() if len(rows))
    split["image_dir"] = os.path.abspath(image_dir)
    split.to_csv(os.path.join(folder, "split.csv"), index=False)
    # Only a training that reached the end replaces the model in use
    open(os.path.join(folder, "finished"), "w").close()


def evaluate():
    """Scores the model on the pictures that were kept apart from its training."""
    split = pd.read_csv(os.path.join(model_folder(), "split.csv"))
    part = "test" if (split["part"] == "test").any() else "val"
    rows = split[split["part"] == part]
    image_dir = os.path.join(FOLDER, "images")
    if "image_dir" in split.columns:
        image_dir = split["image_dir"].iloc[0]

    with tempfile.TemporaryDirectory() as folder:
        parts = {"train": rows.head(0), "val": rows, "test": rows.head(0)}
        data_path = dataset.write(parts, image_dir, folder, class_names)
        box = YOLO(weights_path()).val(
            data=data_path, imgsz=IMAGE_SIZE, workers=0, project=RUNS_DIR,
            name="val", exist_ok=True, verbose=False,
        ).box
    precision, recall = float(box.mp), float(box.mr)
    return {
        "pictures": len(rows),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "map50": float(box.map50),
        "map50_95": float(box.map),
    }


def training_history():
    df = pd.read_csv(os.path.join(model_folder(), "results.csv"))
    return df.rename(columns=str.strip)


def read_image(path):
    """cv2.imread cannot open paths with letters such as é or 路 on Windows."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("This file is not a picture that can be opened.")
    return image


def zoom_crop(image, zoom):
    """The middle of the picture, and where it starts."""
    height, width = image.shape[:2]
    new_width, new_height = int(width / zoom), int(height / zoom)
    x, y = (width - new_width) // 2, (height - new_height) // 2
    return image[y:y + new_height, x:x + new_width], (x, y)


def detect(model, image):
    """Finds signs. Zooms in on the middle when nothing is found at first."""
    for zoom in ZOOM_LEVELS:
        crop, (left, top) = zoom_crop(image, zoom)
        boxes = model.predict(crop, imgsz=IMAGE_SIZE, conf=0.25, verbose=False)[0].boxes
        if len(boxes):
            return [
                {
                    "name": class_names[int(box.cls[0])],
                    "confidence": float(box.conf[0]),
                    "box": (
                        int(box.xyxy[0][0]) + left, int(box.xyxy[0][1]) + top,
                        int(box.xyxy[0][2]) + left, int(box.xyxy[0][3]) + top,
                    ),
                }
                for box in boxes
            ]
    return []


def draw(image, signs):
    image = image.copy()
    for sign in signs:
        x1, y1, x2, y2 = sign["box"]
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image, f"{sign['name']} {sign['confidence'] * 100:.1f}%", (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
        )
    return image
