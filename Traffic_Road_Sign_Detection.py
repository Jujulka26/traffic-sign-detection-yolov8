"""The window: import the table, prepare it, train, check the scores and test."""
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageTk
from sklearn.cluster import KMeans
from ultralytics import YOLO

import dataset
import YOLO_model

SPLITS = ["80:10:10", "85:10:5", "90:10:0", "70:15:15"]


def center_window(window, width, height):
    x = (window.winfo_screenwidth() - width) // 2
    y = (window.winfo_screenheight() - height) // 2
    window.geometry(f"{width}x{height}+{max(x, 0)}+{max(y, 0)}")


class App:
    def __init__(self, root):
        self.root = root
        self.df = pd.DataFrame()
        self.image_dir = ""
        self.parts = None  # train, val and test after a split
        self.tables = {}

        root.title("Traffic Road Sign Recognition")
        center_window(root, 1250, 575)

        # ===================== TOP FRAME =====================
        top_frame = ttk.Frame(root, padding=10)
        top_frame.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(
            top_frame, text="Traffic Road Sign Recognition", font=("Helvetica", 24, "bold")
        ).pack()

        # ===================== LEFT FRAME =====================
        left_frame = ttk.Frame(root, padding=(20, 10))
        left_frame.pack(side=tk.LEFT, fill=tk.Y)

        # ----- File Import -----
        file_frame = self.section(left_frame, "File Import")
        self.button(file_frame, "Import File", self.import_file, width=20).pack(side=tk.LEFT, padx=5)
        self.file_name = tk.StringVar(value="No file selected")
        ttk.Label(file_frame, textvariable=self.file_name).pack(side=tk.LEFT, padx=10)

        # ----- Preprocessing -----
        preprocess_frame = self.section(left_frame, "Preprocessing Controls")
        self.data_buttons = [
            self.button(preprocess_frame, "Missing Value Handling", self.missing_value_handling),
            self.button(preprocess_frame, "Scaling", self.scaling),
            self.button(preprocess_frame, "Encoding", self.encoding),
            self.button(preprocess_frame, "K-Means Clustering", self.kmeans_clustering),
        ]
        for number, button in enumerate(self.data_buttons):
            button.grid(row=number // 3, column=number % 3, padx=5, pady=5)

        # ----- Train/Test Split -----
        split_frame = self.section(left_frame, "Train / Val / Test Split")
        self.split_choice = ttk.Combobox(split_frame, values=SPLITS, state="readonly", width=23)
        self.split_choice.current(0)
        self.split_choice.pack(side=tk.LEFT, padx=5)
        split_button = self.button(split_frame, "Split", self.split)
        split_button.pack(side=tk.LEFT, padx=5)
        self.data_buttons.append(split_button)

        # ----- Model Training -----
        train_frame = self.section(left_frame, "Model Training")
        self.train_button = self.button(train_frame, "Start Train", self.train)
        self.train_button.pack(pady=5)

        # ----- Evaluation -----
        eval_frame = self.section(left_frame, "Evaluation")
        for column, (text, command) in enumerate([
            ("Show Metrics", self.show_metrics),
            ("Show Graphs", self.show_graphs),
            ("Test Image", self.test_image),
        ]):
            self.button(eval_frame, text, command).grid(row=0, column=column, padx=5, pady=5)

        # ===================== RIGHT FRAME =====================
        self.right_frame = ttk.Frame(root, padding=(20, 10))
        self.right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.enable_buttons()

    # ---------- building blocks ----------

    def section(self, parent, title):
        frame = ttk.LabelFrame(parent, text=title, padding=(10, 10))
        frame.pack(fill=tk.X, pady=10)
        return frame

    def button(self, parent, text, command, width=25):
        return ttk.Button(parent, text=text, width=width, command=command)

    def enable_buttons(self):
        for button in self.data_buttons:
            button.config(state=tk.NORMAL if len(self.df) else tk.DISABLED)
        self.train_button.config(state=tk.NORMAL if self.parts else tk.DISABLED)

    def show_table(self, slot, title, df):
        """Shows a table on the right. The same slot is replaced, not repeated."""
        if slot in self.tables:
            frame = self.tables[slot]
            for child in frame.winfo_children():
                child.destroy()
        else:
            frame = self.tables[slot] = tk.Frame(self.right_frame)
            frame.pack(fill=tk.X, pady=5)

        tk.Label(frame, text=title, font=("Arial", 12)).pack(anchor="nw")
        tree = ttk.Treeview(frame, show="headings", height=5, columns=list(df.columns))
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        tree.pack(side=tk.LEFT, fill=tk.X, expand=True)
        for column in df.columns:
            tree.heading(column, text=column)
            tree.column(column, width=90, anchor="center")
        for row in df.itertuples(index=False):
            tree.insert("", "end", values=list(row))

    def show_data(self):
        missing = int(self.df.isnull().sum().sum())
        rows, columns = self.df.shape
        self.show_table("data", f"Missing value: {missing} Row: {rows} Column: {columns}", self.df)

    def in_background(self, title, text, work, done):
        """Runs slow work without freezing the window, then done(result)."""
        popup = tk.Toplevel(self.root)
        popup.title(title)
        center_window(popup, 300, 120)
        popup.resizable(False, False)
        popup.transient(self.root)
        popup.grab_set()  # Block main window interaction
        popup.protocol("WM_DELETE_WINDOW", lambda: None)
        tk.Label(popup, text=f"{text}\nPlease wait ⏳", font=("Arial", 11), pady=10).pack()
        progress = ttk.Progressbar(popup, mode="indeterminate", length=220)
        progress.pack(pady=10)
        progress.start(10)

        outcome = {}

        def run():
            try:
                outcome["result"] = work()
            except Exception as error:
                outcome["error"] = error

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        # The window may only be touched from here, so look whether it is done
        def check():
            if thread.is_alive():
                self.root.after(100, check)
                return
            progress.stop()
            popup.destroy()
            if "error" in outcome:
                messagebox.showerror("Error", f"{title} failed:\n{outcome['error']}")
            else:
                done(outcome["result"])

        check()

    # ---------- data ----------

    def import_file(self):
        path = filedialog.askopenfilename(
            title="Select a file",
            filetypes=[
                ("CSV and Excel files", "*.csv *.xlsx *.xls"),
                ("All Files", "*.*"),
            ],
        )
        if not path:
            return
        try:
            self.df = dataset.read_annotations(path)
        except Exception as error:
            messagebox.showerror("Error", f"Failed to read file: {error}")
            return
        self.image_dir = os.path.join(os.path.dirname(path), "images")
        self.parts = None
        self.file_name.set("File Import: " + os.path.basename(path))
        if "boxes" in self.tables:
            self.tables.pop("boxes").destroy()
        self.show_data()
        self.enable_buttons()

    def change_data(self, df):
        self.df = df
        self.parts = None  # an earlier split no longer fits the data
        self.enable_buttons()

    def missing_value_handling(self):
        if not self.df.isnull().any().any():
            messagebox.showinfo("Info", "No missing values found.")
            return
        self.change_data(dataset.fill_missing_values(self.df))
        self.show_data()
        messagebox.showinfo(
            "Info", "Missing sizes were filled with the average, missing classes with the most common one."
        )

    def scaling(self):
        self.change_data(dataset.add_yolo_columns(self.df))
        self.show_table("boxes", "Bounding Boxes", self.df[dataset.YOLO_COLUMNS])

    def encoding(self):
        columns = [
            column for column in self.df.columns
            if column != "file_name" and not pd.api.types.is_numeric_dtype(self.df[column])
        ]
        if not columns:
            messagebox.showinfo("Info", "No categorical columns need encoding.")
            return
        df = self.df.copy()
        numbers = {name: number for number, name in YOLO_model.class_names.items()}
        for column in columns:
            if column == "category" and df[column].isin(numbers).all():
                df[column] = df[column].map(numbers)  # the model's own class numbers
            else:
                df[column] = df[column].astype("category").cat.codes
        self.change_data(df)
        self.show_data()
        messagebox.showinfo("Info", "Encoding applied to categorical columns.")

    def kmeans_clustering(self):
        if "w" not in self.df.columns:
            messagebox.showerror("Error", "Please apply scaling before clustering.")
            return
        sizes = self.df[["w", "h"]]
        if sizes.isnull().any().any():
            messagebox.showerror("Error", "Please handle the missing values and scale again first.")
            return
        clusters = KMeans(n_clusters=min(5, len(sizes)), random_state=42, n_init=10).fit_predict(sizes)

        plt.figure(figsize=(8, 6))
        points = plt.scatter(sizes["w"], sizes["h"], c=clusters, cmap="tab10", alpha=0.7)
        plt.xlabel("Bounding Box Width (w)")
        plt.ylabel("Bounding Box Height (h)")
        plt.title("K-Means Clustering of Traffic Signs (Width vs Height)")
        plt.colorbar(points, label="Cluster ID")
        plt.grid(True)
        plt.show()

    def split(self):
        if self.df[dataset.REQUIRED_COLUMNS].isnull().any().any():
            messagebox.showerror("Error", "Please handle the missing values first.")
            return
        if not pd.api.types.is_numeric_dtype(self.df["category"]):
            messagebox.showerror("Error", "Please apply encoding first.")
            return
        train_share, val_share, test_share = (int(part) / 100 for part in self.split_choice.get().split(":"))
        df = dataset.add_yolo_columns(self.df)

        def work():
            cleaned, skipped = dataset.clean(df, self.image_dir)
            if cleaned.empty:
                raise ValueError(f"None of the pictures were found in\n{self.image_dir}")
            return dataset.split(cleaned, val_share, test_share), skipped

        def done(result):
            self.parts, skipped = result
            self.enable_buttons()
            train, val, test = self.parts
            left_out = "".join(f"\n{reason}: {count}" for reason, count in skipped.items() if count)
            messagebox.showinfo(
                "Info",
                f"Data split completed:\nTrain: {len(train)}\nVal: {len(val)}\nTest: {len(test)}"
                + (f"\n\nLeft out:{left_out}" if left_out else ""),
            )

        self.in_background("Split", "Checking the pictures...", work, done)

    # ---------- model ----------

    def train(self):
        self.in_background(
            "Training", "Training model...",
            lambda: YOLO_model.train(*self.parts, self.image_dir),
            lambda _: messagebox.showinfo("Success", "YOLO training completed!"),
        )

    def show_metrics(self):
        def done(scores):
            messagebox.showinfo(
                "Evaluation Metrics",
                f"Precision       : {scores['precision']:.4f}\n"
                f"Recall          : {scores['recall']:.4f}\n"
                f"F1-score        : {scores['f1']:.4f}\n"
                f"mAP@0.5         : {scores['map50']:.4f}\n"
                f"mAP@0.5:0.95    : {scores['map50_95']:.4f}\n\n"
                f"On {scores['pictures']} pictures of signs the model was not trained on.",
            )

        self.in_background("Evaluation", "Calculating metrics...", YOLO_model.evaluate, done)

    def show_graphs(self):
        try:
            history = YOLO_model.training_history()
        except OSError as error:
            messagebox.showerror("Error", f"The training results could not be opened:\n{error}")
            return
        plt.figure(figsize=(10, 4))
        for number, (title, label, columns) in enumerate([
            ("Training Loss", "Loss", {
                "train/box_loss": "Box Loss", "train/cls_loss": "Class Loss", "train/dfl_loss": "DFL Loss",
            }),
            ("Detection Performance (mAP)", "mAP", {
                "metrics/mAP50(B)": "mAP@0.5", "metrics/mAP50-95(B)": "mAP@0.5:0.95",
            }),
        ], start=1):
            plt.subplot(1, 2, number)
            for column, name in columns.items():
                plt.plot(history["epoch"], history[column], label=name)
            plt.title(title)
            plt.xlabel("Epoch")
            plt.ylabel(label)
            plt.legend()
        plt.tight_layout()
        plt.show()

    def test_image(self):
        path = filedialog.askopenfilename(
            title="Select an image", filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return

        def work():
            image = YOLO_model.read_image(path)
            return image, YOLO_model.detect(YOLO(YOLO_model.weights_path()), image)

        self.in_background("Test Image", "Looking for signs...", work, self.show_signs)

    def show_signs(self, result):
        image, signs = result
        # Fit the screen first, so the labels stay readable on tiny and huge pictures
        height, width = image.shape[:2]
        scale = min(
            self.root.winfo_screenwidth() * 0.6 / width, self.root.winfo_screenheight() * 0.6 / height
        )
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
        signs = [{**sign, "box": tuple(round(value * scale) for value in sign["box"])} for sign in signs]
        drawn = cv2.cvtColor(YOLO_model.draw(image, signs), cv2.COLOR_BGR2RGB)

        window = tk.Toplevel(self.root)
        window.title("YOLO Detection Result")
        picture = ImageTk.PhotoImage(Image.fromarray(drawn), master=window)
        label = tk.Label(window, image=picture)
        label.image = picture  # keep it, or Tkinter shows an empty box
        label.pack(pady=10)
        found = ", ".join(f"{sign['name']} ({sign['confidence'] * 100:.1f}%)" for sign in signs)
        tk.Label(window, text=found or "No traffic sign found.", font=("Arial", 12), wraplength=drawn.shape[1]).pack()
        center_window(window, drawn.shape[1] + 120, drawn.shape[0] + 120)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
