import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from preprocess import preprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")

K_MAIN = 5
RANDOM_STATE = 67

def run_elbow(x, k_min=2, k_max=10):
    result = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(x)
        sil = silhouette_score(x, labels)
        result.append([k, model.inertia_, sil])
        print("k =", k, " inertia =", round(model.inertia_, 2), " silhouette =", round(sil, 4))
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])

def train_kmeans(x, k):
    model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = model.fit_predict(x)
    return model, labels

if __name__ == "__main__":
    os.makedirs(RESULT_DIR, exist_ok=True)

    x, y = preprocess()
    print("Data shape:", x.shape)

    # elbow method
    print("\n--- Elbow method ---")
    elbow = run_elbow(x)
    elbow.to_csv(os.path.join(RESULT_DIR, "elbow_result.csv"), index=False)

    # K-Means k = 5
    print("\n--- Train K-Means k =", K_MAIN, "---")
    km5, cluster_k5 = train_kmeans(x, K_MAIN)

    # K-Means k = 2 (normal vs abnormal)
    print("--- Train K-Means k = 2 ---")
    km2, cluster_k2 = train_kmeans(x, 2)

    # PCA 2D for plotting
    pca = PCA(n_components=2)
    x_pca = pca.fit_transform(x)
    print("PCA explained variance:", pca.explained_variance_ratio_.round(3))

    # save result
    result = pd.DataFrame({
        "label": y,
        "cluster_k5": cluster_k5,
        "cluster_k2": cluster_k2,
        "pc1": x_pca[:, 0],
        "pc2": x_pca[:, 1],
    })
    result.to_csv(os.path.join(RESULT_DIR, "cluster_result.csv"), index=False)

    print("\nCluster size (k=5):")
    print(result["cluster_k5"].value_counts().sort_index())
    print("\nLabel vs cluster (k=5):")
    print(pd.crosstab(result["label"], result["cluster_k5"]))
    print("\nSaved -> results/elbow_result.csv, results/cluster_result.csv")