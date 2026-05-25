import os, pandas as pd, tkinter as tk, YOLO_model
from tkinter import ttk, filedialog, messagebox
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import threading
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO

def center_window(root, width, height):
    # Get screen width and height
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()

    # Calculate position x and y coordinates
    x = (screen_width // 2) - (width // 2)
    y = (screen_height // 2) - (height // 2)

    root.geometry(f"{width}x{height}+{x}+{y}")

def main(root):
    global file_name, b1, b2, b3, b4, btn_split, btn_train, right_frame, df

    right_frame = None
    df = pd.DataFrame()

    # ===================== TOP FRAME =====================
    top_frame = ttk.Frame(root, padding=10)
    top_frame.pack(side=tk.TOP, fill=tk.X)
    title_label = ttk.Label(top_frame, text="Traffic Road Sign Recognition", font=("Helvetica", 24, "bold"))
    title_label.pack()

    # ===================== LEFT FRAME =====================
    left_frame = ttk.Frame(root, padding=(20,10))
    left_frame.pack(side=tk.LEFT, fill=tk.Y)

    # ----- File Import -----
    file_frame = ttk.LabelFrame(left_frame, text="File Import", padding=(10,10))
    file_frame.pack(fill=tk.X, pady=10)

    top_row = ttk.Frame(file_frame)
    top_row.pack(fill=tk.X)

    btn_upload = ttk.Button(top_row, text="Import File", width=20, command=import_file)
    btn_upload.pack(side=tk.LEFT, padx=5)

    file_name = tk.StringVar(value="No file selected")
    lbl_file = ttk.Label(top_row, textvariable=file_name)
    lbl_file.pack(side=tk.LEFT, padx=10)

    # ----- Preprocessing -----
    preprocess_frame = ttk.LabelFrame(left_frame, text="Preprocessing Controls", padding=(10,10))
    preprocess_frame.pack(fill=tk.X, pady=10)

    b1 = ttk.Button(preprocess_frame, text="Missing Value Handling", width=25, command=missing_value_handling, state=tk.DISABLED)
    b2 = ttk.Button(preprocess_frame, text="Scaling", width=25, command=scaling, state=tk.DISABLED)
    b3 = ttk.Button(preprocess_frame, text="Encoding", width=25, command=encoding, state=tk.DISABLED)
    b4 = ttk.Button(preprocess_frame, text="K-Mean Clustering", width=25, command=kmeans_clustering, state=tk.DISABLED)

    b1.grid(row=0, column=0, padx=5, pady=5)
    b2.grid(row=0, column=1, padx=5, pady=5)
    b3.grid(row=0, column=2, padx=5, pady=5)
    b4.grid(row=1, column=0, padx=5, pady=5)

    # ----- Train/Test Split -----
    split_frame = ttk.LabelFrame(left_frame, text="Train / Val / Test Split", padding=(10,10))
    split_frame.pack(fill=tk.X, pady=10)

    drpdown_split = ttk.Combobox(split_frame, values=["80:10:10", "85:10:5", "90:10:0", "70:15:15"], state="readonly", width=23)
    drpdown_split.current(0)
    drpdown_split.pack(side=tk.LEFT, padx=5)

    btn_split = ttk.Button(split_frame, text="Split", width=25, command=lambda: split(drpdown_split.get()), state=tk.DISABLED)
    btn_split.pack(side=tk.LEFT, padx=5)

    # ----- Model Training -----
    train_frame = ttk.LabelFrame(left_frame, text="Model Training", padding=(10,10))
    train_frame.pack(fill=tk.X, pady=10)

    btn_train = ttk.Button(train_frame, text="Start Train", width=25, command=train, state=tk.DISABLED)
    btn_train.pack(pady=5)

    # ----- Evaluation -----
    eval_frame = ttk.LabelFrame(left_frame, text="Evaluation", padding=(10,10))
    eval_frame.pack(fill=tk.X, pady=10)

    btn_metrics = ttk.Button(eval_frame, text="Show Metrics", width=25, command=lambda: YOLO_model.show_metrics(root))
    btn_graphs = ttk.Button(eval_frame, text="Show Graphs", width=25, command=YOLO_model.show_graphs)
    btn_test = ttk.Button(eval_frame, text="Test Image", width=25, command=test_image)

    btn_metrics.grid(row=0, column=0, padx=5, pady=5)
    btn_graphs.grid(row=0, column=1, padx=5, pady=5)
    btn_test.grid(row=0, column=2, padx=5, pady=5)

    # ===================== RIGHT FRAME =====================
    right_frame = ttk.Frame(root, padding=(20,10))
    right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

def import_file():
    filepath = filedialog.askopenfilename(
        title="Select a file",
        filetypes=[
        ("Excel files", "*.xlsx *.xls"),
        ("CSV files", "*.csv"),
        ("All Files", "*.*")
        ]
    )
    if filepath:
        file_name.set("File Import: " + os.path.basename(filepath))
        b1.config(state=tk.NORMAL)
        b2.config(state=tk.NORMAL)
        b3.config(state=tk.NORMAL)
        b4.config(state=tk.NORMAL)
        read_file(filepath)

def read_file(filepath):
    global df
    ext = os.path.splitext(filepath)[1].lower()
    try:
        if ext in [".xlsx", ".xls"]:
            df = pd.read_excel(filepath)
        elif ext == ".csv":
            df = pd.read_csv(filepath)
        else:
            messagebox.showerror("Error", "Unsupported file format")
            return
        update_table(df)
        
    except Exception as e:
        messagebox.showerror("Error", f"Failed to read file: {e}")

def update_table(df):
    table_label = tk.Label(right_frame, text=f"Missing value: {df.isnull().sum().sum()} Row: {df.shape[0]} Column: {df.shape[1]} ", font=("Arial", 12))
    table_label.pack(anchor="nw")

    tree_frame = tk.Frame(right_frame)
    tree_frame.pack(fill=tk.X, pady=5)

    tree = ttk.Treeview(tree_frame, show="headings", height=5)
    tree["columns"] = list(df.columns)

    # Scrollbar
    scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
    tree.configure(yscroll=scrollbar.set)

    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    tree.pack(side=tk.LEFT, fill=tk.X, expand=True)

    # Insert data into table columns and rows
    for col in df.columns:
        tree.heading(col, text=col)
        tree.column(col, width=90, anchor="center")

    for _, row in df.iterrows():
        tree.insert("", "end", values=list(row))

def missing_value_handling():
    btn_split.config(state=tk.NORMAL)
    # Check for missing values
    if(df.isnull().sum().sum() > 0):
        df.fillna(df.mean(), inplace=True)
        update_table(df)
        messagebox.showinfo("Info", "Missing values handled by mean imputation.")
    else:
        messagebox.showinfo("Info", "No missing values found.")

def scaling():    
    btn_split.config(state=tk.NORMAL)
    # Create new YOLO columns
    df['x_center'] = ((df['x1'] + df['x2']) / 2) / df['width']
    df['y_center'] = ((df['y1'] + df['y2']) / 2) / df['height']
    df['w'] = (df['x2'] - df['x1']) / df['width']
    df['h'] = (df['y2'] - df['y1']) / df['height']

    table_label = tk.Label(right_frame, text=f"Bounding Boxes ", font=("Arial", 12))
    table_label.pack(anchor="nw")
    
    tree_frame = tk.Frame(right_frame)
    tree_frame.pack(fill=tk.X, pady=5)

    columns = (df.columns[8], df.columns[9], df.columns[10], df.columns[11])
    tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=5)

    # Scrollbar
    scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
    tree.configure(yscroll=scrollbar.set)

    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    tree.pack(side=tk.LEFT, fill=tk.X, expand=True)

    # Insert data into table columns and rows
    for col in columns:
        tree.heading(col, text=col)
        tree.column(col, width=100,anchor="center")

    for _, row in df.iterrows():
        tree.insert("", "end", values=(
            row["x_center"],
            row["y_center"],
            row["w"],
            row["h"]
        ))

def encoding():
    btn_split.config(state=tk.NORMAL)
    # Identify categorical columns excluding 'file_name'
    categorical_cols = [col for col in df.select_dtypes(include=['object']).columns if col != 'file_name']
    # If no categorical columns found
    if len(categorical_cols) == 0:
        messagebox.showinfo("Info", "No categorical columns need encoding.")
        return
    
    for col in categorical_cols:
        df[col] = df[col].astype('category').cat.codes
    update_table(df)
    messagebox.showinfo("Info", "Encoding applied to categorical columns.")

def kmeans_clustering():
    btn_split.config(state=tk.NORMAL)

    required_cols = ["x_center", "y_center", "w", "h"]
    for col in required_cols:
        if col not in df.columns:
            messagebox.showerror("Error", "Please apply scaling before clustering.")
            return

    # Feature selection
    X = df[["w", "h"]].copy()

    # Number of clusters
    k = 5
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X)

    # Visualization (w vs h)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        df["w"],
        df["h"],
        c=df["cluster"],
        cmap="tab10",
        alpha=0.7
    )

    plt.xlabel("Bounding Box Width (w)")
    plt.ylabel("Bounding Box Height (h)")
    plt.title("K-Means Clustering of Traffic Signs (Width vs Height)")
    plt.colorbar(scatter, label="Cluster ID")
    plt.legend()
    plt.grid(True)
    plt.show()

def split(split_ratio):
    global train_df, val_df, test_df
    try:
        btn_train.config(state=tk.NORMAL)
        parts = list(map(int, split_ratio.split(":")))

        if len(parts) != 3:
            raise ValueError("Split must be in Train:Val:Test format")

        train_pct, val_pct, test_pct = parts
        total = train_pct + val_pct + test_pct

        # Convert to ratios
        val_ratio = val_pct / total
        test_ratio = test_pct / total

        # First split: Train vs (Val + Test)
        train_df, temp_df = train_test_split(
            df,
            test_size=(val_ratio + test_ratio),
            random_state=42
        )

        # Second split: Val vs Test
        if test_ratio > 0:
            val_df, test_df = train_test_split(
                temp_df,
                test_size=(test_ratio / (val_ratio + test_ratio)),
                random_state=42
            )
        else:
            val_df = temp_df  # No test set selected
            test_df = pd.DataFrame()

        messagebox.showinfo(
            "Info",
            f"Data split completed:\n"
            f"Train: {len(train_df)}\n"
            f"Val: {len(val_df)}\n"
            f"Test: {len(test_df)}"
        )

    except Exception as e:
        messagebox.showerror("Error", f"Failed to split data: {e}")

def train():
    btn_train.config(state=tk.DISABLED)
    popup, progress = show_training_popup()

    def run_training():
        try:
            YOLO_model.start(train_df, val_df, test_df)
            root.after(0, lambda: training_success(popup, progress))
        except Exception as e:
            root.after(0, lambda e=e: training_error(popup, progress, e))

    threading.Thread(target=run_training, daemon=True).start()

def show_training_popup():
    popup = tk.Toplevel(root)
    popup.title("Training YOLOv8 Model")
    center_window(popup, 300, 120)
    popup.resizable(False, False)
    popup.transient(root)
    popup.grab_set()           # Block main window interaction

    tk.Label(
        popup,
        text="Training model...\nPlease wait ⏳",
        font=("Arial", 11),
        pady=10
    ).pack()

    progress = ttk.Progressbar(
        popup,
        mode="indeterminate",
        length=220
    )
    progress.pack(pady=10)
    progress.start(10)

    # Disable closing
    popup.protocol("WM_DELETE_WINDOW", lambda: None)

    return popup, progress

def training_success(popup, progress):
    progress.stop()
    popup.destroy()
    btn_train.config(state=tk.NORMAL)
    messagebox.showinfo("Success", "YOLO training completed!")

def training_error(popup, progress, error):
    progress.stop()
    popup.destroy()
    btn_train.config(state=tk.NORMAL)
    messagebox.showerror("Error", f"Training failed:\n{error}")

def test_image():
    # Ask user to select an image
    filepath = filedialog.askopenfilename(
        title="Select an image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
    )
    if not filepath:
        return

    # Load YOLO model
    model = YOLO("runs/detect/train2/weights/best.pt")

    # Load original image
    img_orig = cv2.imread(filepath)
    img_orig = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)

    # -----------------------------
    # Zoom crop function
    # -----------------------------
    def zoom_crop(img, zoom):
        h, w, _ = img.shape
        new_w = int(w / zoom)
        new_h = int(h / zoom)

        x1 = (w - new_w) // 2
        y1 = (h - new_h) // 2
        x2 = x1 + new_w
        y2 = y1 + new_h

        crop = img[y1:y2, x1:x2]
        return crop, (x1, y1)

    # -----------------------------
    # Progressive zoom detection
    # -----------------------------
    zoom_levels = [1.0, 1.5, 2.0]
    offset = (0, 0)
    results = None

    for zoom in zoom_levels:
        if zoom == 1.0:
            img_detect = img_orig
            offset = (0, 0)
        else:
            img_detect, offset = zoom_crop(img_orig, zoom)

        results = model.predict(img_detect, imgsz=640, conf=0.25)

        if len(results[0].boxes) > 0:
            break

    # -----------------------------
    # Draw bounding boxes + labels
    # -----------------------------
    img_draw = img_orig.copy()

    if results and len(results[0].boxes) > 0:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            # Map back to original image
            x1 += offset[0]
            x2 += offset[0]
            y1 += offset[1]
            y2 += offset[1]

            label = f"{model.names[cls_id]} {conf*100:.1f}%"

            # Draw rectangle
            cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label on box
            cv2.putText(
                img_draw,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    # -----------------------------
    # Convert to PIL and resize
    # -----------------------------
    im_pil = Image.fromarray(img_draw)

    scale_factor = 1.3
    w, h = im_pil.size
    im_pil = im_pil.resize(
        (int(w * scale_factor), int(h * scale_factor)),
        Image.LANCZOS
    )

    # -----------------------------
    # Tkinter window
    # -----------------------------
    win = tk.Toplevel(root)
    win.title("YOLO Detection Result")

    img_tk = ImageTk.PhotoImage(im_pil)
    img_label = tk.Label(win, image=img_tk)
    img_label.image = img_tk
    img_label.pack(pady=10)

    center_window(win, im_pil.width + 120, im_pil.height + 120)

# Initialize main window
root = tk.Tk()
root.title("Mini Project")
center_window(root, 1250, 575)

# Start application
main(root)
root.mainloop()