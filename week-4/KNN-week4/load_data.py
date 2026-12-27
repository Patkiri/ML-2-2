# load_data.py
# ขั้นที่ 1: โหลดข้อมูล ECG (MIT-BIH จาก Kaggle: shayanfazeli/heartbeat)
#   - 1 แถว = การเต้นของหัวใจ 1 ครั้ง มี 187 จุด + label 1 คอลัมน์ (คอลัมน์สุดท้าย)
#   - ผลลัพธ์: results/class_count.csv, figures/1_class_count.png, figures/2_raw_signal.png

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # โฟลเดอร์ของไฟล์ .py นี้
DATA_FILE = os.path.join(BASE_DIR, "ECG_dataset", "mitbih_train.csv")
FIG_DIR = os.path.join(BASE_DIR, "figures")
RESULT_DIR = os.path.join(BASE_DIR, "results")

# เลข label -> ชื่อคลาส
CLASS_NAMES = {
    0: "N - Normal",
    1: "S - Supraventricular ectopic",
    2: "V - Ventricular ectopic",
    3: "F - Fusion",
    4: "Q - Unknown"
    }
SHORT_NAMES = ["N", "S", "V", "F", "Q"]


def check_data_file(path = DATA_FILE):
    # ถ้ายังไม่ได้โหลด dataset ให้บอกวิธีแล้วหยุดโปรแกรม (ไม่ต้องโชว์ error ยาว ๆ)
    if not os.path.exists(path):
        print("ERROR: dataset file not found ->", path)
        print("1. Download the dataset from https://www.kaggle.com/datasets/shayanfazeli/heartbeat")
        print("2. Put mitbih_train.csv here -> ECG_dataset/mitbih_train.csv")
        sys.exit(1)


def load_data(path = DATA_FILE):
    # ไฟล์นี้ไม่มีหัวตาราง -> header=None
    check_data_file(path)
    df = pd.read_csv(path, header=None)
    x = df.iloc[:, :-1].values               # ทุกคอลัมน์ยกเว้นตัวสุดท้าย = สัญญาณ
    y = df.iloc[:, -1].values.astype(int)    # คอลัมน์สุดท้าย = คลาส
    return x, y


def show_summary(x, y):
    print("x shape:", x.shape, "(แถว = จำนวนการเต้น, คอลัมน์ = จุดของสัญญาณ)")
    print("Missing values:", np.isnan(x).sum())
    counts = pd.Series(y).value_counts().sort_index()
    for label in counts.index:
        percent = counts[label] / len(y) * 100
        print(" ", label, CLASS_NAMES[label], ":", counts[label], "(%.1f%%)" % percent)


def save_class_count(y, out_path):
    # บันทึกจำนวนแต่ละคลาสเป็นตาราง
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
    # กราฟแท่งจำนวนแต่ละคลาส -> เห็นชัดว่าข้อมูลไม่สมดุล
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
    # วาดตัวอย่างคลาสละ 1 เส้น
    plt.figure(figsize=(10, 5))
    for label in CLASS_NAMES:
        idx = np.where(y == label)[0][0]   # แถวแรกของคลาสนี้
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
