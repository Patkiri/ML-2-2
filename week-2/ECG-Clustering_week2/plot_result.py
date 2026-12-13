# plot_result.py
# Step 5: Read every .csv result and plot the figures
# Input : results/*.csv  (+ preprocess() for the heartbeat signals)
# Output: figures/*.png

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from load_data import CLASS_NAMES
from preprocess import preprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")

COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def plot_elbow():
    elbow = pd.read_csv(os.path.join(RESULT_DIR, "elbow_result.csv"))

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method and Silhouette score")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_elbow.png"), dpi=150)
    plt.close()


def plot_mean_waveform():
    # average heartbeat of each true class and of each cluster (k=5)
    # use the signal before scaling so the shape is easy to read
    x_raw, y = preprocess(use_scaler=False)
    res = pd.read_csv(os.path.join(RESULT_DIR, "cluster_result.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)

    for label in CLASS_NAMES:
        axes[0].plot(x_raw[y == label].mean(axis=0), color=COLORS[label], label=CLASS_NAMES[label])
    axes[0].set_title("Average heartbeat of each true class")
    axes[0].set_xlabel("Sample point")
    axes[0].set_ylabel("Amplitude (normalized)")
    axes[0].legend(fontsize=8)

    cluster = res["cluster_k5"].values
    for c in sorted(np.unique(cluster)):
        n = (cluster == c).sum()
        axes[1].plot(x_raw[cluster == c].mean(axis=0), color=COLORS[c],
                     label="Cluster " + str(c) + " (n=" + str(n) + ")")
    axes[1].set_title("Average heartbeat of each K-Means cluster (k=5)")
    axes[1].set_xlabel("Sample point")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_mean_waveform.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    res = pd.read_csv(os.path.join(RESULT_DIR, "cluster_result.csv"))

    # k = 5: true label vs cluster
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True, sharey=True)
    for label in CLASS_NAMES:
        sub = res[res["label"] == label]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=8, alpha=0.6, color=COLORS[label], label=CLASS_NAMES[label])
    axes[0].set_title("True label (N, S, V, F, Q)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=8)

    for c in sorted(res["cluster_k5"].unique()):
        sub = res[res["cluster_k5"] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=8, alpha=0.6, color=COLORS[c], label="Cluster " + str(c))
    axes[1].set_title("K-Means result (k=5)")
    axes[1].set_xlabel("PC1")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "4_cluster_pca_k5.png"), dpi=150)
    plt.close()

    # k = 2: cluster, with true normal beats circled
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in sorted(res["cluster_k2"].unique()):
        sub = res[res["cluster_k2"] == c]
        ax.scatter(sub["pc1"], sub["pc2"], s=8, alpha=0.6, color=COLORS[c], label="Cluster " + str(c))
    normal = res[res["label"] == 0]
    ax.scatter(normal["pc1"], normal["pc2"], s=25, facecolors="none",
               edgecolors="black", linewidths=0.5, label="True normal (class 0)")
    ax.set_title("K-Means result (k=2)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "5_cluster_pca_k2.png"), dpi=150)
    plt.close()


def plot_crosstab(file_name, title, out_name, row_names=None):
    ct = pd.read_csv(os.path.join(RESULT_DIR, file_name), index_col=0)

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(["Cluster " + str(c) for c in ct.columns])
    ax.set_yticks(range(len(ct.index)))
    if row_names is None:
        ax.set_yticklabels(ct.index)
    else:
        ax.set_yticklabels([row_names[i] for i in ct.index])
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            color = "white" if v > ct.values.max() / 2 else "black"
            ax.text(j, i, str(v), ha="center", va="center", color=color)
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def plot_evaluation():
    ev = pd.read_csv(os.path.join(RESULT_DIR, "evaluation.csv"))
    metrics = ["silhouette", "ARI", "NMI", "purity"]

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = range(len(metrics))
    for i in range(len(ev)):
        values = ev.loc[i, metrics].values.astype(float)
        pos = [p + i * width for p in x]
        bars = ax.bar(pos, values, width, label=ev.loc[i, "model"])
        for b, v in zip(bars, values):
            y_text = v + 0.01 if v >= 0 else v - 0.04
            ax.text(b.get_x() + b.get_width() / 2, y_text, str(round(v, 2)), ha="center", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks([p + width / 2 for p in x])
    ax.set_xticklabels(metrics)
    ax.set_ylim(min(-0.1, ev[metrics].values.min() - 0.05), 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Clustering evaluation")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_evaluation.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    # figure 1_raw_signal.png comes from load_data.py
    plot_elbow()
    plot_mean_waveform()
    plot_cluster_pca()
    plot_crosstab("crosstab_k5.csv", "True label vs Cluster (k=5)", "6_crosstab_k5.png", CLASS_NAMES)
    plot_crosstab("crosstab_k2.csv", "Normal/Abnormal vs Cluster (k=2)", "7_crosstab_k2.png")
    plot_evaluation()

    print("Saved all figures in folder:", FIG_DIR)
