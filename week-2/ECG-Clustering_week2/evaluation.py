import os
import pandas as pd
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score)

from preprocess import preprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")


def purity_score(true_label, cluster):
    # for each cluster take the most common true label, then count correct
    table = pd.crosstab(cluster, true_label)
    return table.max(axis=1).sum() / table.values.sum()


def evaluate(x, true_label, cluster, name):
    return {
        "model": name,
        "n_clusters": len(set(cluster)),
        "silhouette": silhouette_score(x, cluster),
        "davies_bouldin": davies_bouldin_score(x, cluster),
        "calinski_harabasz": calinski_harabasz_score(x, cluster),
        "ARI": adjusted_rand_score(true_label, cluster),
        "NMI": normalized_mutual_info_score(true_label, cluster),
        "purity": purity_score(true_label, cluster),
    }


if __name__ == "__main__":
    x, y = preprocess()
    result = pd.read_csv(os.path.join(RESULT_DIR, "cluster_result.csv"))

    # make sure rows are in the same order as k_mean.py
    if not (result["label"].values == y).all():
        raise ValueError("Row order does not match. Run k_mean.py again.")

    # label for 5 classes (0-4)
    label_5 = result["label"]
    # label for 2 classes: 0 = normal, others = abnormal
    label_2 = result["label"].apply(lambda v: "normal" if v == 0 else "abnormal")

    scores = []
    scores.append(evaluate(x, label_5, result["cluster_k5"], "KMeans k=5 vs N,S,V,F,Q"))
    scores.append(evaluate(x, label_2, result["cluster_k2"], "KMeans k=2 vs normal/abnormal"))
    scores = pd.DataFrame(scores).round(4)
    scores.to_csv(os.path.join(RESULT_DIR, "evaluation.csv"), index=False)

    print("=== Evaluation ===")
    print(scores.to_string(index=False))

    # crosstab: true label vs cluster
    ct5 = pd.crosstab(label_5, result["cluster_k5"])
    ct2 = pd.crosstab(label_2, result["cluster_k2"])
    ct5.to_csv(os.path.join(RESULT_DIR, "crosstab_k5.csv"))
    ct2.to_csv(os.path.join(RESULT_DIR, "crosstab_k2.csv"))

    print("\n=== True label vs Cluster (k=5) ===")
    print(ct5)
    print("\n=== Normal/Abnormal vs Cluster (k=2) ===")
    print(ct2)
    print("\nSaved -> results/evaluation.csv, results/crosstab_k5.csv, results/crosstab_k2.csv")