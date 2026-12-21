# Step 6: make graphs from the csv files and the saved models
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

from load_data import load_data, FIG_DIR, RESULT_DIR, SHORT_NAMES, CLASS_NAMES
from decision_tree import MODEL_DIR


def plot_depth_curve(out_path):
    curve = pd.read_csv(os.path.join(RESULT_DIR, "depth_curve.csv"))
    plt.figure(figsize=(8, 5))
    plt.plot(curve["max_depth"], curve["train_accuracy"], "o-", label="Train accuracy")
    plt.plot(curve["max_depth"], curve["val_accuracy"], "o-", label="Validation accuracy")
    plt.plot(curve["max_depth"], curve["val_f1_macro"], "o-", label="Validation F1 (macro)")
    plt.title("Decision Tree: max_depth vs score")
    plt.xlabel("max_depth")
    plt.ylabel("Score")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


def plot_confusion(name, out_path):
    cm = pd.read_csv(os.path.join(RESULT_DIR, "confusion_" + name + ".csv"), index_col=0)
    # percent of each true class (row)
    cm_percent = cm.values / cm.values.sum(axis=1, keepdims=True) * 100

    plt.figure(figsize=(6, 5))
    plt.imshow(cm_percent, cmap="Blues", vmin=0, vmax=100)
    plt.colorbar(label="% of true class")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_percent[i, j] > 50 else "black"
            plt.text(j, i, "%d\n(%.1f%%)" % (cm.values[i, j], cm_percent[i, j]),
                     ha="center", va="center", fontsize=8, color=color)
    plt.xticks(range(len(SHORT_NAMES)), SHORT_NAMES)
    plt.yticks(range(len(SHORT_NAMES)), SHORT_NAMES)
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.title("Confusion matrix - " + name)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


def plot_compare(out_path):
    scores = pd.read_csv(os.path.join(RESULT_DIR, "compare_models.csv"))
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    x = np.arange(len(metrics))
    width = 0.35

    plt.figure(figsize=(8, 5))
    for i, row in scores.iterrows():
        values = [row[m] for m in metrics]
        bars = plt.bar(x + i * width, values, width, label=row["model"])
        for b, v in zip(bars, values):
            plt.text(b.get_x() + b.get_width() / 2, v, "%.3f" % v, ha="center", va="bottom", fontsize=8)
    plt.xticks(x + width / 2, metrics)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Baseline vs Tuned Decision Tree (test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


def plot_f1_per_class(out_path):
    plt.figure(figsize=(8, 5))
    x = np.arange(len(SHORT_NAMES))
    width = 0.35
    for i, name in enumerate(["baseline", "tuned"]):
        report = pd.read_csv(os.path.join(RESULT_DIR, "report_" + name + ".csv"), index_col=0)
        values = report.loc[SHORT_NAMES, "f1-score"].values
        plt.bar(x + i * width, values, width, label=name)
    plt.xticks(x + width / 2, SHORT_NAMES)
    plt.ylim(0, 1.05)
    plt.ylabel("F1-score")
    plt.title("F1-score per class (test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved ->", out_path)


def plot_feature_importance(model, x, y, out_path):
    # which signal points the tree uses the most
    importance = model.feature_importances_
    mean_beat = x[y == 0].mean(axis=0)   # average normal heartbeat for reference

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(range(len(importance)), importance, color="orange", label="Feature importance")
    ax1.set_xlabel("Sample point")
    ax1.set_ylabel("Importance")
    ax2 = ax1.twinx()
    ax2.plot(mean_beat, color="gray", label="Mean normal beat")
    ax2.set_ylabel("Amplitude")
    plt.title("Feature importance of tuned tree vs average normal heartbeat")
    fig.legend(loc="upper right")
    fig.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    top = pd.DataFrame({"point": np.arange(len(importance)), "importance": importance})
    top = top.sort_values("importance", ascending=False).head(10).round(4)
    top.to_csv(os.path.join(RESULT_DIR, "top10_feature_importance.csv"), index=False)
    print("Saved ->", out_path)


def plot_tree_top(model, out_path):
    # the full tree is too big, show only the first 3 levels
    names = ["p" + str(i) for i in range(model.n_features_in_)]
    plt.figure(figsize=(24, 10))
    plot_tree(model, feature_names=names, class_names=SHORT_NAMES,
              filled=True, rounded=True, max_depth=3, fontsize=8)
    plt.title("Tuned Decision Tree (first 3 levels)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print("Saved ->", out_path)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_depth_curve(os.path.join(FIG_DIR, "3_depth_curve.png"))
    plot_confusion("baseline", os.path.join(FIG_DIR, "4_confusion_baseline.png"))
    plot_confusion("tuned", os.path.join(FIG_DIR, "5_confusion_tuned.png"))
    plot_compare(os.path.join(FIG_DIR, "6_compare_models.png"))
    plot_f1_per_class(os.path.join(FIG_DIR, "7_f1_per_class.png"))

    model = joblib.load(os.path.join(MODEL_DIR, "dt_tuned.pkl"))
    x, y = load_data()
    plot_feature_importance(model, x, y, os.path.join(FIG_DIR, "8_feature_importance.png"))
    plot_tree_top(model, os.path.join(FIG_DIR, "9_tree_top.png"))
