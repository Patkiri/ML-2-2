import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # folder of this .py file
DATA_FILE = os.path.join(BASE_DIR, "ECG_dataset", "mitbih_train.csv")
FIG_DIR = os.path.join(BASE_DIR, "figures")
RESULT_DIR = os.path.join(BASE_DIR, "results")

CLASS_NAMES = {
    0: "N - Normal",
    1: "S - Supraventricular ectopic",
    2: "V - Ventricular ectopic",
    3: "F - Fusion",
    4: "Q - Unknown"
    }
SHORT_NAMES = ["N", "S", "V", "F", "Q"]

def load_csv(path = DATA_FILE):
    # no header in this file, last column is the class label
    df = pd.read_csv(path, header=None)
    return df

def split_xy(df):
    x = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values.astype(int)
    return x, y

def check_data_file(path = DATA_FILE):
    # stop with a clear message if the dataset is not downloaded yet
    if not os.path.exists(path):
        print("ERROR: dataset file not found ->", path)
        print("1. Download the dataset from https://www.kaggle.com/datasets/shayanfazeli/heartbeat")
        print("2. Put mitbih_train.csv here -> ECG_dataset/mitbih_train.csv")
        sys.exit(1)

def load_data(path = DATA_FILE):
    check_data_file(path)
    df = load_csv(path)
    x, y = split_xy(df)
    return x, y

def show_summary(x, y):
    print("x shape:", x.shape, "(rows = heartbeats, columns = signal points)")
    print("y shape:", y.shape)
    print("Missing values:", np.isnan(x).sum())

    print("\nNumber of heartbeats per class:")
    counts = pd.Series(y).value_counts().sort_index()
    for label in counts.index:
        percent = counts[label] / len(y) * 100
        print(" ", label, CLASS_NAMES[label], ":", counts[label], "(%.1f%%)" % percent)

    print("\nSignal min:", x.min(), " max:", x.max())

def save_class_count(y, out_path):
    counts = pd.Series(y).value_counts().sort_index()
    table = pd.DataFrame({
        "label": counts.index,
        "class": [CLASS_NAMES[i] for i in counts.index],
        "count": counts.values,
        "percent": (counts.values / len(y) * 100).round(2)
    })
    table.to_csv(out_path, index=False)
    print("Saved ->", out_path)

def plot_class_count(y, out_path):
    counts = pd.Series(y).value_counts().sort_index()
    plt.figure(figsize=(7, 4))
    plt.bar(SHORT_NAMES, counts.values, color="steelblue")
    for i, v in enumerate(counts.values):
        plt.text(i, v, str(v), ha="center", va="bottom")
    plt.title("Number of heartbeats per class (mitbih_train.csv)")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)

def plot_one_per_class(x, y, out_path):
    plt.figure(figsize=(10, 5))
    for label in CLASS_NAMES:
        idx = np.where(y == label)[0][0]   # first heartbeat of this class
        plt.plot(x[idx], label=CLASS_NAMES[label])
    plt.title("Example heartbeat of each class (MIT-BIH)")
    plt.xlabel("Sample point")
    plt.ylabel("Amplitude (normalized)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    x, y = load_data()
    show_summary(x, y)
    save_class_count(y, os.path.join(RESULT_DIR, "class_count.csv"))
    plot_class_count(y, os.path.join(FIG_DIR, "1_class_count.png"))
    plot_one_per_class(x, y, os.path.join(FIG_DIR, "2_raw_signal.png"))
