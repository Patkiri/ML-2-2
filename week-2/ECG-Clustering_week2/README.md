# ECG-Clustering

ECG Clustering is a Python project that uses K-Means to group single heartbeats from ECG signals by the shape of the signal. It includes data loading, class balancing, scaling, clustering, performance evaluation, and plotting. The results are saved as .csv files and shown as graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), file `mitbih_train.csv` (MIT-BIH Arrhythmia) |
| Raw data | 87,554 heartbeats, 187 signal points each, values already in 0–1, zero padding at the end of short beats |
| Classes | 0 N normal (82.8%) · 1 S supraventricular ectopic (2.5%) · 2 V ventricular ectopic (6.6%) · 3 F fusion (0.7%) · 4 Q unknown (7.3%) |
| Balancing | Random sample of 600 beats per class (class F has only 641) → 3,000 beats, seed = 67 |
| Scaling | StandardScaler (mean 0, std 1 for each signal point) |
| Algorithm | K-Means, n_init=10, random_state=67 |
| Models | k = 5 (classes N, S, V, F, Q) and k = 2 (normal vs abnormal) |
| Choosing k | Elbow method (inertia) + silhouette score, k = 2–10 |
| Visualization | PCA to 2D (PC1 + PC2 explain 54.2% of the variance) |

## Workflow

```mermaid
flowchart LR
    A[mitbih_train.csv] --> B[load_data.py<br/>split X, y]
    B --> C[preprocess.py<br/>600 beats per class<br/>StandardScaler]
    C --> D[k_mean.py<br/>elbow k=2..10<br/>K-Means k=5, k=2<br/>PCA 2D]
    D --> E[evaluation.py<br/>Silhouette, DB, CH<br/>ARI, NMI, Purity]
    D --> F[plot_result.py<br/>figures/*.png]
    E --> F
```

## Project Structure

```text
ECG-Clustering_week2/
├── run_all.py            # Runs the whole project.
├── load_data.py          # Step 1: read csv -> X (signal), y (class) + figures/1_raw_signal.png
├── preprocess.py         # Step 2: 600 beats per class + StandardScaler
├── k_mean.py             # Step 3: elbow + K-Means + PCA -> results/cluster_result.csv
├── evaluation.py         # Step 4: metrics -> results/evaluation.csv
├── plot_result.py        # Step 5: read csv -> figures/*.png
├── requirements.txt      # Python packages
├── ECG_dataset/          # Raw data: mitbih_train.csv (not in GitHub)
├── results/              # All output .csv files
└── figures/              # All output .png figures
```

### Choosing k

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Silhouette | **0.301** | 0.291 | 0.190 | 0.195 | 0.204 | 0.165 | 0.174 | 0.179 | 0.187 |

The inertia curve has no clear elbow, and the best silhouette is at k = 2. We still use k = 5 to compare with the five true classes.

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/2_elbow.png" alt="Elbow method and silhouette score"></td>
  </tr>
</table>

### Clustering Performance

| Model | Compared with | Silhouette | Davies-Bouldin | ARI | NMI | Purity |
|---|---|---:|---:|---:|---:|---:|
| K-Means, k = 5 | Class N, S, V, F, Q | 0.195 | 1.668 | **0.126** | **0.184** | 0.441 |
| K-Means, k = 2 | Normal vs abnormal | **0.301** | **1.660** | −0.032 | 0.018 | 0.800 |

**Note on purity of k = 2:** 80% of the balanced data is abnormal (classes 1–4), so a purity of 0.800 is the same as putting every beat in one group. ARI close to 0 shows that k = 2 does not separate normal and abnormal beats.

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/4_cluster_pca_k5.png" alt="PCA plot of true labels and K-Means clusters"></td>
    <td align="center" width="50%"><img src="figures/6_crosstab_k5.png" alt="True label vs cluster k=5"></td>
  </tr>
  <tr>
    <td align="center"><b>PCA: true label vs K-Means (k = 5)</b><br/>The true classes overlap a lot in 2D.</td>
    <td align="center"><b>True label vs cluster (k = 5)</b><br/>Most F beats (566/600) fall in cluster 4, but that cluster also holds many N, S and V beats. Half of the Q beats (300/600) go to cluster 2. N, S and V spread over many clusters.</td>
  </tr>
</table>

### What K-Means Really Groups

<table>
  <tr>
    <td align="center"><img src="figures/3_mean_waveform.png" alt="Average heartbeat of each class and each cluster"></td>
  </tr>
  <tr>
    <td align="center"><b>Average heartbeat of each true class (left) and of each cluster (right)</b><br/>The average beats of the clusters drop to zero at different points (around 110, 130, 170 and later). K-Means mostly groups the beats by their length (where the zero padding starts), not by the shape of the beat.</td>
  </tr>
</table>

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

Run the following PowerShell commands from the project root. Tested with **Python 3.13**.

### 1. Set Up

```powershell
py -3.13 --version
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Dataset

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) and put the training file here:

```text
ECG_dataset/mitbih_train.csv
```

### 4. Run

```powershell
.\.venv\Scripts\python.exe run_all.py
```

If `ECG_dataset/mitbih_train.csv` is missing, `run_all.py` stops at the first step and shows where to put the file.

## Summary

K-Means on the raw 187-point heartbeats does not match the five heartbeat classes well (ARI 0.126, NMI 0.184 with k = 5), and k = 2 cannot separate normal from abnormal beats (ARI −0.032). The clearest result is that almost all fusion (F) beats fall in one cluster, although that cluster is mixed with other classes. The main limitation is the zero padding: beats of different length look far apart for K-Means even when their shapes are similar, so the clusters follow the beat length. Using only the non-padded part of each beat, aligning the beats, or extracting features (for example RR interval, QRS width, peak height) may give clusters that follow the heartbeat type better.

## References

[1] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. In *2018 IEEE International Conference on Healthcare Informatics (ICHI)*, pp. 443–444.

[2] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), pp. 45–50.
