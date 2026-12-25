"""Run with: python -m unittest discover tests"""
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dataset


def row(name, size=(40, 40), category=0):
    return {"file_name": name, "width": size[0], "height": size[1],
            "x1": 10, "y1": 5, "x2": 30, "y2": 35, "category": category}


class DatasetTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.random = np.random.default_rng(1)

    def picture(self, name, pixels=None, size=(40, 40)):
        if pixels is None:
            # big blocks of colour, so two pictures are clearly different
            pixels = self.random.integers(0, 256, (4, 4, 3)).repeat(size[1] // 4, 0).repeat(size[0] // 4, 1)
        Image.fromarray(pixels.astype("uint8")).save(os.path.join(self.folder, name))
        return pixels

    def test_yolo_columns(self):
        result = dataset.add_yolo_columns(pd.DataFrame([row("a.png")])).iloc[0]
        self.assertEqual([result[c] for c in dataset.YOLO_COLUMNS], [0.5, 0.5, 0.5, 0.75])

    def test_missing_values(self):
        df = pd.DataFrame([row("a.png", category=3), row("b.png", category=3), row("c.png", category=9), row(None)])
        df.loc[0, "x1"] = None
        df.loc[1, "category"] = None
        result = dataset.fill_missing_values(df)
        self.assertEqual(len(result), 3)
        self.assertEqual(result.loc[0, "x1"], 10)
        self.assertIn(result.loc[1, "category"], (3, 9))

    def test_a_table_without_the_right_columns_is_refused(self):
        path = os.path.join(self.folder, "a.csv")
        pd.DataFrame({"file_name": ["a.png"]}).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "category"):
            dataset.read_annotations(path)

    def test_clean_leaves_out_copies_wrong_sizes_and_missing_pictures(self):
        pixels = self.picture("a.png")
        self.picture("copy.png", pixels)
        self.picture("b.png")
        df = pd.DataFrame([row("a.png"), row("a.png", (80, 60)), row("copy.png"), row("b.png"), row("gone.png")])
        result, skipped = dataset.clean(df, self.folder)
        self.assertEqual(list(result["file_name"]), ["a.png", "b.png"])
        self.assertEqual(skipped, {"missing picture": 1, "wrong size": 1, "exact copy": 1})

    def test_a_sign_is_never_in_two_parts(self):
        rows = []
        for category in range(3):
            for sign in range(12):
                pixels = self.picture(f"{category}_{sign}_0.png")
                rows.append(row(f"{category}_{sign}_0.png", category=category))
                darker = np.clip(pixels.astype(int) - 6, 0, 255)
                self.picture(f"{category}_{sign}_1.png", darker)
                rows.append(row(f"{category}_{sign}_1.png", category=category))
        df, _ = dataset.clean(pd.DataFrame(rows), self.folder)
        parts = dataset.split(df, 0.15, 0.15)
        self.assertEqual(sum(map(len, parts)), len(df))
        names = [{name.rsplit("_", 1)[0] for name in part["file_name"]} for part in parts]
        self.assertFalse(names[0] & names[1] or names[0] & names[2] or names[1] & names[2])
        for part in parts:
            self.assertEqual(part["category"].nunique(), 3)

    def test_a_class_with_one_sign_stays_in_train(self):
        self.picture("a.png")
        df, _ = dataset.clean(pd.DataFrame([row("a.png")]), self.folder)
        self.assertEqual([len(part) for part in dataset.split(df, 0.1, 0.1)], [1, 0, 0])

    def test_write(self):
        self.picture("a.png")
        df, _ = dataset.clean(dataset.add_yolo_columns(pd.DataFrame([row("a.png", category=7)])), self.folder)
        output = os.path.join(self.folder, "it's here")
        path = dataset.write({"train": df, "val": df, "test": df.head(0)}, self.folder, output, {7: "turn"})
        with open(os.path.join(output, "labels", "val", "a.txt")) as file:
            self.assertEqual(file.read(), "7 0.5 0.5 0.5 0.75\n")
        with open(path) as file:
            text = file.read()
        self.assertIn("it''s here", text)
        self.assertNotIn("test:", text)


if __name__ == "__main__":
    unittest.main()
