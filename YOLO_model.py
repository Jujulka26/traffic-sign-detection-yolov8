import os, shutil, pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from tkinter import messagebox, Toplevel, Label, ttk
import threading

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
    43: "side_road_juction_right",
    44: "side_road_juction_left",
    45: "cross_village_juction",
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

def start(train_df, val_df, test_df):
    base_dir = os.path.abspath("yolo_dataset")
    img_src = "images"

    folders = [
        f"{base_dir}/images/train",
        f"{base_dir}/images/val",
        f"{base_dir}/images/test",
        f"{base_dir}/labels/train",
        f"{base_dir}/labels/val",
        f"{base_dir}/labels/test"
    ]

    # Delete folders if they exist
    for folder in folders:
        if os.path.exists(folder):
            shutil.rmtree(folder)

    # Create folders fresh
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        
    # Copy images
    copy_images(train_df, "train", img_src, base_dir)
    copy_images(val_df, "val", img_src, base_dir)
    copy_images(test_df, "test", img_src, base_dir)

    # Write labels
    write_yolo_labels(train_df, f"{base_dir}/labels/train")
    write_yolo_labels(val_df, f"{base_dir}/labels/val")
    write_yolo_labels(test_df, f"{base_dir}/labels/test")

    # Create data.yaml
    yaml_path = os.path.join(base_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"train: {os.path.join(base_dir, 'images', 'train')}\n")
        f.write(f"val: {os.path.join(base_dir, 'images', 'val')}\n")
        f.write(f"test: {os.path.join(base_dir, 'images', 'test')}\n")
        f.write(f"nc: {len(class_names)}\n")
        f.write("names:\n")
        for k, v in class_names.items():
            f.write(f"  {k}: {v}\n")

    # Train YOLO
    model = YOLO("yolov8n.pt")
    model.train(data=yaml_path, epochs=50, imgsz=640)

def copy_images(df_subset, subset_name, img_src, base_dir):
    if df_subset.empty:
        return
    dst_dir = os.path.join(base_dir, "images", subset_name)
    os.makedirs(dst_dir, exist_ok=True)

    for _, row in df_subset.iterrows():
        src = os.path.join(img_src, row["file_name"])
        dst = os.path.join(dst_dir, row["file_name"])
        if os.path.exists(src):
            shutil.copy2(src, dst)


def write_yolo_labels(df_subset, label_dir):
    if df_subset.empty:
        return
    os.makedirs(label_dir, exist_ok=True)
    for _, row in df_subset.iterrows():
        label_path = os.path.join(label_dir, os.path.splitext(row["file_name"])[0] + ".txt")
        with open(label_path, "w") as f:
            f.write(f"{int(row['category'])} {row['x_center']} {row['y_center']} {row['w']} {row['h']}\n")


def show_metrics(root):
    popup = Toplevel(root)
    popup.title("Evaluating...")
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    x = (screen_width // 2) - (300 // 2)
    y = (screen_height // 2) - (120 // 2)
    popup.geometry(f"{300}x{120}+{x}+{y}")
    popup.transient(root)
    popup.grab_set()  # Block main window interaction
    Label(popup, text="Calculating metrics...\nPlease wait ⏳", font=("Arial", 12)).pack(pady=20)
    progress = ttk.Progressbar(popup, mode="indeterminate", length=200)
    progress.pack(pady=5)
    progress.start(10)
    
    def run_metrics():
        try:
            model = YOLO("runs/detect/train2/weights/best.pt")
            results = model.val(data="yolo_dataset/data.yaml") 
            
            precision = results.box.mp 
            recall = results.box.mr 
            map50 = results.box.map50 
            map95 = results.box.map

            f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

            # Close popup and show results
            root.after(0, lambda: popup.destroy())
            root.after(0, lambda: messagebox.showinfo(
                "Evaluation Metrics",
                f"Precision       : {precision:.4f}\n"
                f"Recall          : {recall:.4f}\n"
                f"F1-score        : {f1:.4f}\n"
                f"mAP@0.5         : {map50:.4f}\n"
                f"mAP@0.5:0.95    : {map95:.4f}"
            ))
        except Exception as e:
            root.after(0, lambda: popup.destroy())
            root.after(0, lambda: messagebox.showerror("Error", f"Failed to evaluate metrics:\n{e}"))

    threading.Thread(target=run_metrics, daemon=True).start()
def show_graphs():
    df = pd.read_csv("runs/detect/train2/results.csv")

    plt.figure(figsize=(10, 4))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(df["train/box_loss"], label="Box Loss")
    plt.plot(df["train/cls_loss"], label="Class Loss")
    plt.plot(df["train/dfl_loss"], label="DFL Loss")
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    # mAP
    plt.subplot(1, 2, 2)
    plt.plot(df["metrics/mAP50(B)"], label="mAP@0.5")
    plt.plot(df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95")
    plt.title("Detection Performance (mAP)")
    plt.xlabel("Epoch")
    plt.ylabel("mAP")
    plt.legend()

    plt.tight_layout()
    plt.show()