# plot_result.py
# ขั้นที่ 5: วาดกราฟจากไฟล์ csv ใน results/
#   3 = F1 ของแต่ละ k / 4 = ทำไม StandardScaler ถึงแย่ลง / 5 = confusion matrix
#   6 = เทียบโมเดล / 7 = F1 รายคลาส KNN vs Decision Tree

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from load_data import FIG_DIR, RESULT_DIR, SHORT_NAMES
from preprocess import preprocess, SCALERS
from knn_test import WEEK3_DIR


def save(out_path):
    # เซฟรูปแล้วปิด (ไม่เปิดหน้าต่างกราฟ)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


def plot_k_curve(out_path):
    # แกน x = k, แกน y = F1 macro บน validation แยกเส้นตามวิธี scale และ weights
    table = pd.read_csv(os.path.join(RESULT_DIR, "tuning_result.csv"))
    plt.figure(figsize=(8, 5))
    for method in SCALERS:
        for weights, style in [("uniform", "o--"), ("distance", "o-")]:
            part = table[(table["scaler"] == method) & (table["weights"] == weights)]
            plt.plot(part["k"], part["val_f1_macro"], style, label=method + " / " + weights)
    plt.title("KNN: k vs validation F1 (macro)")
    plt.xlabel("k (number of neighbors)")
    plt.ylabel("F1 macro")
    plt.xticks(sorted(table["k"].unique()))
    plt.grid(alpha=0.3)
    plt.legend()
    save(out_path)


def plot_scaler_effect(x_train, out_path):
    # อธิบายว่าทำไม StandardScaler ทำให้ KNN แย่ลงเล็กน้อย
    # ช่วงท้ายของสัญญาณส่วนใหญ่เป็น 0 (zero padding) -> std ของคอลัมน์นั้นเล็กมาก
    # StandardScaler หารด้วย std -> ค่าเล็ก ๆ ตรงท้ายถูกขยายใหญ่ แล้วมีผลกับระยะห่างมากเกินจริง
    std = x_train.std(axis=0)
    mean = x_train.mean(axis=0)
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(std, color="red", label="Std of each point")
    ax1.plot(mean, color="gray", label="Mean of each point")
    ax1.set_xlabel("Sample point")
    ax1.set_ylabel("Value (raw data)")
    ax2 = ax1.twinx()
    ax2.plot(1 / (std + 1e-6), color="blue", alpha=0.5, label="Scale factor 1/std")
    ax2.set_yscale("log")
    ax2.set_ylabel("1 / std (log)")
    plt.title("StandardScaler enlarges the end of the beat (mostly zero padding)")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.88))
    save(out_path)


def plot_confusion(out_path):
    cm = pd.read_csv(os.path.join(RESULT_DIR, "confusion_knn.csv"), index_col=0)
    cm_percent = cm.values / cm.values.sum(axis=1, keepdims=True) * 100   # % ของคลาสจริงแต่ละแถว
    plt.figure(figsize=(6, 5))
    plt.imshow(cm_percent, cmap="Blues", vmin=0, vmax=100)
    plt.colorbar(label="% of true class")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_percent[i, j] > 50 else "black"
            plt.text(j, i, "%d\n(%.1f%%)" % (cm.values[i, j], cm_percent[i, j]),
                     ha="center", va="center", fontsize=8, color=color)
    plt.xticks(range(5), SHORT_NAMES)
    plt.yticks(range(5), SHORT_NAMES)
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.title("Confusion matrix - KNN (test set)")
    save(out_path)


def plot_compare(out_path):
    scores = pd.read_csv(os.path.join(RESULT_DIR, "compare_models.csv"))
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    x = np.arange(len(metrics))
    width = 0.8 / len(scores)
    plt.figure(figsize=(9, 5))
    for i, row in scores.iterrows():
        values = [row[m] for m in metrics]
        bars = plt.bar(x + i * width, values, width, label=row["model"])
        for b, v in zip(bars, values):
            plt.text(b.get_x() + b.get_width() / 2, v, "%.2f" % v, ha="center", va="bottom", fontsize=7)
    plt.xticks(x + width * (len(scores) - 1) / 2, metrics)
    plt.ylim(0, 1.1)
    plt.ylabel("Score")
    plt.title("Dummy vs Decision Tree vs KNN (same test set)")
    plt.legend()
    save(out_path)


def plot_f1_per_class(out_path):
    knn = pd.read_csv(os.path.join(RESULT_DIR, "report_knn.csv"), index_col=0)
    x = np.arange(5)
    width = 0.35
    plt.figure(figsize=(8, 5))
    dt_file = os.path.join(WEEK3_DIR, "report_tuned.csv")
    if os.path.exists(dt_file):
        dt = pd.read_csv(dt_file, index_col=0)
        plt.bar(x, dt.loc[SHORT_NAMES, "f1-score"], width, label="Decision Tree (week 3)")
    plt.bar(x + width, knn.loc[SHORT_NAMES, "f1-score"], width, label="KNN")
    plt.xticks(x + width / 2, SHORT_NAMES)
    plt.ylim(0, 1.05)
    plt.ylabel("F1-score")
    plt.title("F1-score per class (test set)")
    plt.legend()
    save(out_path)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    x_train, x_test, y_train, y_test = preprocess()

    plot_k_curve(os.path.join(FIG_DIR, "3_k_curve.png"))
    plot_scaler_effect(x_train, os.path.join(FIG_DIR, "4_scaler_effect.png"))
    plot_confusion(os.path.join(FIG_DIR, "5_confusion_knn.png"))
    plot_compare(os.path.join(FIG_DIR, "6_compare_models.png"))
    plot_f1_per_class(os.path.join(FIG_DIR, "7_f1_per_class.png"))
