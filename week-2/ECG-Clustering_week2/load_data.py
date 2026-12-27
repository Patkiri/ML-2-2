import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # folder of this .py file
DATA_FILE = os.path.join(BASE_DIR, "ECG_dataset", "mitbih_train.csv")
FIG_DIR = os.path.join(BASE_DIR, "figures")

CLASS_NAMES = {
    0:"N - Normal", 
    1:"S-Supraventricular ectopic", 
    2:"V-Ventricular ectopic", 
    3:"F-Fusion", 
    4:"Q-Unknown"
    }

def load_csv(path = DATA_FILE):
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

def count_trailing_zeros(row):
    n = 0
    for value in row[::-1]:
        if value == 0:
            n += 1
        else:
            break
    return n

def show_summary(x, y):
    print("x shape:", x.shape, "(rows = heartbeats, columns = signal points)")
    print("y shape:", y.shape)

    print("\nNumber of heartbeats per class:")
    counts = pd.Series(y).value_counts().sort_index()
    for label in counts.index:
        percent = counts[label] / len(y) * 100
        print(" ", label, CLASS_NAMES[label], ":", counts[label], "(%.1f%%)" % percent)

    print("\nSignal min:", x.min(), " max:", x.max())

    padding = [count_trailing_zeros(row) for row in x]
    print("Zero padding at the end: mean %.1f points, max %d points" % (np.mean(padding), np.max(padding)))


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

    x, y = load_data()
    show_summary(x, y)
    plot_one_per_class(x, y, os.path.join(FIG_DIR, "1_raw_signal.png"))