"""Turns the annotation table into a YOLO dataset. No window code in here."""
import hashlib
import os
import random
import shutil

import numpy as np
import pandas as pd
from PIL import Image

BOX_COLUMNS = ["width", "height", "x1", "y1", "x2", "y2"]
REQUIRED_COLUMNS = ["file_name", *BOX_COLUMNS, "category"]
YOLO_COLUMNS = ["x_center", "y_center", "w", "h"]

# Two photos closer than this (average colour difference, 0-255) are treated as
# photos of the same sign. Checked by eye: neighbouring shots land together.
SAME_SIGN_DISTANCE = 20


def read_annotations(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif ext == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError("Please choose a CSV or Excel file.")
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"The file has no column named: {', '.join(missing)}")
    return df


def fill_missing_values(df):
    """Average for the sizes, most common value for the class. A row without a
    file name cannot be repaired and is left out."""
    df = df.dropna(subset=["file_name"]).copy()
    df[BOX_COLUMNS] = df[BOX_COLUMNS].fillna(df[BOX_COLUMNS].mean())
    if df["category"].isnull().any():
        df["category"] = df["category"].fillna(df["category"].mode()[0])
    return df


def add_yolo_columns(df):
    """YOLO wants the box centre and size as a share of the picture."""
    df = df.copy()
    df["x_center"] = (df["x1"] + df["x2"]) / 2 / df["width"]
    df["y_center"] = (df["y1"] + df["y2"]) / 2 / df["height"]
    df["w"] = (df["x2"] - df["x1"]) / df["width"]
    df["h"] = (df["y2"] - df["y1"]) / df["height"]
    return df


def clean(df, image_dir):
    """Keeps one row per different picture and says what was left out.

    The table describes some file names twice, for two different pictures, while
    only one of them exists. The row whose size matches the file is the right one.
    Many pictures are also stored under two or more names.
    """
    keep, thumbnails, seen = [], [], set()
    skipped = {"missing picture": 0, "wrong size": 0, "exact copy": 0}
    for index, row in df.iterrows():
        path = os.path.join(image_dir, str(row["file_name"]))
        if not os.path.isfile(path):
            skipped["missing picture"] += 1
            continue
        with open(path, "rb") as file:
            digest = hashlib.md5(file.read()).hexdigest()
        with Image.open(path) as image:
            if image.size != (int(row["width"]), int(row["height"])):
                skipped["wrong size"] += 1
                continue
            if digest in seen:
                skipped["exact copy"] += 1
                continue
            seen.add(digest)
            keep.append(index)
            thumbnails.append(_thumbnails(image, row))
    result = df.loc[keep].copy()
    result["sign"] = _group_same_signs(result["category"].to_numpy(), thumbnails)
    return result, skipped


def _thumbnails(image, row):
    image = image.convert("RGB")
    sign = image.crop(tuple(int(row[column]) for column in ("x1", "y1", "x2", "y2")))
    return [
        np.asarray(part.resize((16, 16), Image.BILINEAR), dtype=np.float32).ravel()
        for part in (image, sign)
    ]


def _group_same_signs(categories, thumbnails):
    """Gives photos of the same physical sign the same number."""
    parent = list(range(len(categories)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for category in np.unique(categories):
        members = np.flatnonzero(categories == category)
        for part in range(2):  # the whole picture, then only the sign
            pixels = np.stack([thumbnails[i][part] for i in members])
            for a, i in enumerate(members):
                distance = np.abs(pixels[:a] - pixels[a]).mean(axis=1)
                for b in np.flatnonzero(distance < SAME_SIGN_DISTANCE):
                    parent[find(i)] = find(members[b])
    return [find(i) for i in range(len(categories))]


def split(df, val_share, test_share, seed=42):
    """Splits every class by sign, so no sign is in two parts.

    Otherwise the model is tested on signs it has already seen and the scores
    look far better than they are. A class with too few different signs stays in
    train completely.
    """
    parts = {"train": [], "val": [], "test": []}
    chooser = random.Random(seed)
    wanted = {"val": val_share, "test": test_share}
    wanted = {name: share for name, share in wanted.items() if share > 0}

    for _, rows in df.groupby("category", sort=True):
        signs = [list(group.index) for _, group in rows.groupby("sign", sort=True)]
        chooser.shuffle(signs)
        signs.sort(key=len)  # the sign with most photos goes to train
        if len(signs) > len(wanted):
            for name, share in wanted.items():
                target = max(1, round(len(rows) * share))
                taken = [signs.pop(0)]
                while len(signs) > len(wanted) and sum(map(len, taken)) + len(signs[0]) <= target:
                    # Not always the smallest ones, or val would get only odd signs
                    fitting = [s for s in signs[:-1] if sum(map(len, taken)) + len(s) <= target]
                    choice = chooser.choice(fitting) if fitting else signs[0]
                    signs.remove(choice)
                    taken.append(choice)
                parts[name] += [index for sign in taken for index in sign]
        parts["train"] += [index for sign in signs for index in sign]
    return tuple(df.loc[parts[name]] for name in ("train", "val", "test"))


def write(parts, image_dir, output_dir, class_names):
    """Writes the pictures, labels and data.yaml. Returns the path of data.yaml."""
    output_dir = os.path.abspath(output_dir)
    for kind in ("images", "labels"):
        shutil.rmtree(os.path.join(output_dir, kind), ignore_errors=True)

    for name, rows in parts.items():
        images = os.path.join(output_dir, "images", name)
        labels = os.path.join(output_dir, "labels", name)
        os.makedirs(images)
        os.makedirs(labels)
        for row in rows.to_dict("records"):
            shutil.copy2(os.path.join(image_dir, row["file_name"]), images)
            box = " ".join(str(row[column]) for column in YOLO_COLUMNS)
            stem = os.path.splitext(row["file_name"])[0]
            with open(os.path.join(labels, stem + ".txt"), "w") as file:
                file.write(f"{int(row['category'])} {box}\n")

    data_path = os.path.join(output_dir, "data.yaml")
    with open(data_path, "w", encoding="utf-8") as file:
        quoted = output_dir.replace("'", "''")
        file.write(f"path: '{quoted}'\ntrain: images/train\nval: images/val\n")
        if len(parts["test"]):
            file.write("test: images/test\n")
        file.write("names:\n")
        file.writelines(f"  {number}: {name}\n" for number, name in class_names.items())
    return data_path
