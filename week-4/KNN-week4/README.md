# ECG-KNN

ECG KNN is a Python project that uses K-Nearest Neighbors (KNN) to classify single heartbeats from ECG signals into 5 classes. It tests how the number of neighbors (k), the vote weights and the scaling method change the result, and compares KNN with the Decision Tree from week 3 on the **same test set**. The results are saved as .csv files and shown as graphs.

### How KNN works

KNN does not build rules like a Decision Tree. It keeps all training heartbeats in memory. To classify a new heartbeat, it measures the distance to every training heartbeat, takes the **k closest ones** and lets them vote. Because everything depends on distance, the scale of the data and the value of k are the two most important settings.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), file `mitbih_train.csv` (MIT-BIH Arrhythmia) |
| Input | 87,554 heartbeats, 187 signal points each (values 0–1), no missing values |
| Classes | 0 N normal (82.8%) · 1 S supraventricular ectopic (2.5%) · 2 V ventricular ectopic (6.6%) · 3 F fusion (0.7%) · 4 Q unknown (7.3%) |
| Train / Test | 80 / 20, stratified, seed = 67 → 70,043 / 17,511 beats (the same split as week 3) |
| Validation | 20% of train (14,009 beats) is used to choose the settings. The test set is not used for tuning. |
| Algorithm | KNeighborsClassifier, Euclidean distance |
| Settings tested | scaler = none / MinMax / Standard · k = 1, 3, 5, 7, 9, 11, 15, 21 · weights = uniform / distance (48 settings) |
| Selection | Highest validation F1 macro (ties → smaller k) |
| Baselines | Dummy model that always says "N", and the tuned Decision Tree from week 3 |
| Metrics | Accuracy, Precision, Recall, F1-score (macro), confusion matrix |

## Workflow

```mermaid
flowchart TD
    A[mitbih_train.csv] --> B[load_data.py<br/>X = 187 points, y = class]
    B --> C[preprocess.py<br/>train/test 80/20<br/>train -> train + validation]
    C --> D[knn_tune.py<br/>3 scalers x 8 k x 2 weights<br/>score = validation F1 macro]
    D --> E[best settings<br/>no scaling, distance, k = 3]
    E --> F[knn_test.py<br/>fit on all train data<br/>predict test set]
    C --> G[Dummy model<br/>always N]
    H[week 3 Decision Tree<br/>results] --> I
    F --> I[compare models<br/>accuracy, precision, recall, F1]
    G --> I
    I --> J[plot_result.py<br/>figures/*.png]
```

## Project Structure

```text
KNN-week4/
├── run_all.py            # Runs the whole project.
├── load_data.py          # Step 1: read csv -> X, y + figures/1-2
├── preprocess.py         # Step 2: train/test/validation split + scaling functions
├── knn_tune.py           # Step 3: try 48 settings on validation -> results/tuning_result.csv
├── knn_test.py           # Step 4: test the best KNN + compare -> results/compare_models.csv
├── plot_result.py        # Step 5: read csv -> figures/3-7
├── requirements.txt      # Python packages
├── ECG_dataset/          # Raw data: mitbih_train.csv (not in GitHub)
├── results/              # All output .csv files
└── figures/              # All output .png figures
```

All comments in the code are written in Thai.

## Results

### 1. Choosing k, weights and scaling

| Scaler | Best weights | Best k | Validation F1 (macro) |
|---|---|---:|---:|
| None | distance | 3 | **0.879** |
| MinMax | distance | 3 | **0.879** (same as none) |
| Standard | distance | 3 | 0.873 |

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/3_k_curve.png" alt="k vs validation F1"></td>
    <td align="center" width="50%"><img src="figures/4_scaler_effect.png" alt="Effect of StandardScaler"></td>
  </tr>
  <tr>
    <td align="center"><b>k vs validation F1</b><br/>F1 goes down as k gets bigger. The "none" lines are hidden under "minmax" because the scores are the same.</td>
    <td align="center"><b>Why StandardScaler is a little worse</b><br/>The end of the beat is mostly zero padding, so its std is very small (about 0.03–0.05). StandardScaler divides by std, so those points are made 20–30 times bigger.</td>
  </tr>
</table>

What we found:

- **Small k is better.** With a big k, the neighbors of a rare beat (S or F) are mostly normal beats, because 82.8% of the data is N. The rare beat is outvoted and predicted as N. With k = 3 only the very closest beats vote.
- **`distance` weights are better than `uniform`** for every k > 1, because the closest neighbor gets a bigger vote.
- **MinMax changes nothing.** In this dataset every point already has min = 0 and max = 1, so MinMax scaling gives the same data.
- **StandardScaler is a little worse.** It makes the zero-padding part at the end of the beat too important in the distance. (We saw the same zero-padding problem in week 2 with K-Means.)

### 2. Test set: Dummy vs Decision Tree vs KNN

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Normal vs abnormal accuracy |
|---|---:|---:|---:|---:|---:|
| Dummy (always N) | 0.828 | 0.166 | 0.200 | 0.181 | 0.828 |
| Decision Tree (week 3) | 0.955 | 0.823 | 0.806 | 0.814 | 0.960 |
| **KNN (k = 3, distance)** | **0.977** | **0.930** | **0.856** | **0.889** | **0.979** |

The dummy model already gets 0.828 accuracy without learning anything, so accuracy alone is not a good score here. KNN is better than the Decision Tree in every metric. F1 macro goes up from 0.814 to 0.889.

<table>
  <tr>
    <td align="center"><img src="figures/6_compare_models.png" alt="Compare models"></td>
  </tr>
</table>

### 3. Score per class

| Class | Decision Tree F1 | KNN Precision | KNN Recall | KNN F1 | Test beats |
|---|---:|---:|---:|---:|---:|
| N normal | 0.976 | 0.981 | 0.993 | **0.987** | 14,494 |
| S supraventricular | 0.665 | 0.907 | 0.701 | **0.791** | 445 |
| V ventricular | 0.850 | 0.938 | 0.912 | **0.925** | 1,158 |
| F fusion | 0.640 | 0.833 | 0.703 | **0.763** | 128 |
| Q unknown | 0.938 | 0.988 | 0.971 | **0.980** | 1,286 |

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/5_confusion_knn.png" alt="Confusion matrix KNN"></td>
    <td align="center" width="50%"><img src="figures/7_f1_per_class.png" alt="F1 per class"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix (KNN)</b><br/>Most mistakes are still "predicted as N": 126 of 445 S beats (28.3%) and 31 of 128 F beats (24.2%).</td>
    <td align="center"><b>F1 per class</b><br/>KNN is better than the Decision Tree in every class. The biggest gain is in the rare classes S (+0.13) and F (+0.12).</td>
  </tr>
</table>

## Discussion

- **Why KNN wins here:** heartbeats of the same type have a similar shape, so they are close to each other point by point. KNN uses all 187 points at once to compare shapes. A Decision Tree looks at one point at a time, and it overfits (week 3).
- **Precision vs recall of the rare classes:** when KNN says "S" it is right 90.7% of the time (precision), but it finds only 70.1% of all S beats (recall). The missed beats are predicted as normal. For medical screening, missing an abnormal beat is the worse mistake, so recall of S and F is the main thing to improve.
- **Limits:**
  - KNN is slow at prediction time. It must measure the distance to all 70,043 training beats for every new beat (about 7 s for the 17,511 test beats here), and it must keep the whole training set in memory. A Decision Tree predicts almost instantly.
  - Only `mitbih_train.csv` was used, split into train and test.
  - Euclidean distance compares point by point, so a beat that is a little shifted in time looks far away even if the shape is the same.
- **Ideas to improve:** cut the zero padding or compare only the real part of each beat, add more examples of S and F (oversampling), try other distances, or use features like RR interval.
- **Use:** screening long ECG recordings and flagging beats that are not normal, as a helper for a doctor (not to replace one).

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

A full run takes about 5 minutes (most of the time is `knn_tune.py`, 48 settings). If `ECG_dataset/mitbih_train.csv` is missing, `run_all.py` stops at the first step and shows where to put the file. The comparison with the Decision Tree reads `../../week-3/Classification-week3/results/`; if that folder is not there, the comparison is skipped.

## Summary

KNN with k = 3, distance weights and no scaling classifies ECG heartbeats into 5 classes with 97.7% accuracy and F1 macro 0.889 on the test set. It beats both the dummy model (F1 0.181) and the week-3 Decision Tree (F1 0.814) on the same test set, with the biggest gains in the rare classes S and F. Small k works best because the data is imbalanced, and StandardScaler makes the result a little worse because it enlarges the zero padding at the end of each beat. The main weak point is still the rare classes: about a quarter of S and F beats are predicted as normal.

## References

[1] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. In *2018 IEEE International Conference on Healthcare Informatics (ICHI)*, pp. 443–444.

[2] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), pp. 45–50.
