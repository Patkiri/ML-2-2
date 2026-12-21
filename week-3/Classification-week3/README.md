# ECG-Classification

ECG Classification is a Python project that uses a Decision Tree to classify single heartbeats from ECG signals into 5 classes. It includes data loading, train/test split, a baseline model, parameter tuning, evaluation and plotting. The results are saved as .csv files and shown as graphs.

### Why classification?

In week 2 (clustering) the model did not see the labels, so it could only group beats that look alike. Here the data has labels, so the model can learn the rule "this shape = this class" from examples and then predict the class of a new heartbeat. This kind of model can be used to screen long ECG recordings and flag abnormal beats for a doctor to check.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [ECG Heartbeat Categorization Dataset (Kaggle)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), file `mitbih_train.csv` (MIT-BIH Arrhythmia) |
| Input | 87,554 heartbeats, 187 signal points each (values 0–1), no missing values |
| Classes | 0 N normal (82.8%) · 1 S supraventricular ectopic (2.5%) · 2 V ventricular ectopic (6.6%) · 3 F fusion (0.7%) · 4 Q unknown (7.3%) |
| Train / Test | 80 / 20, stratified, seed = 67 → 70,043 / 17,511 beats |
| Scaling | Not used (a Decision Tree splits by `value <= threshold`, so the scale does not matter) |
| Algorithm | DecisionTreeClassifier, random_state = 67 |
| Models | Baseline (default parameters) and Tuned (GridSearchCV) |
| Tuning | Depth curve (max_depth 2–30) + GridSearchCV on 20,000 train beats, 3-fold, 48 parameter sets, scoring = F1 macro |
| Metrics | Accuracy, Precision, Recall, F1-score (macro), confusion matrix |

## Workflow

```mermaid
flowchart TD
    A[mitbih_train.csv] --> B[load_data.py<br/>split X = 187 points, y = class]
    B --> C[preprocess.py<br/>train/test split 80/20<br/>stratified]
    C --> D[decision_tree.py<br/>baseline tree<br/>default parameters]
    C --> E[fine_tune.py<br/>depth curve<br/>GridSearchCV]
    E --> F[train best tree<br/>with all train data]
    D --> G[evaluation.py<br/>predict test set<br/>accuracy, precision, recall, F1]
    F --> G
    G --> H[plot_result.py<br/>figures/*.png]
```

## Project Structure

```text
Classification-week3/
├── run_all.py            # Runs the whole project.
├── load_data.py          # Step 1: read csv -> X, y + figures/1-2
├── preprocess.py         # Step 2: train/test split
├── decision_tree.py      # Step 3: baseline tree -> model/dt_baseline.pkl
├── fine_tune.py          # Step 4: depth curve + GridSearchCV -> model/dt_tuned.pkl
├── evaluation.py         # Step 5: test both models -> results/compare_models.csv
├── plot_result.py        # Step 6: read csv and models -> figures/3-9
├── requirements.txt      # Python packages
├── ECG_dataset/          # Raw data: mitbih_train.csv (not in GitHub)
├── results/              # All output .csv files
├── figures/              # All output .png figures
└── model/                # Saved models (.pkl), made when running (not in GitHub)
```

## Results

### 1. Baseline tree overfits

The baseline tree (no limits) gets **1.000** accuracy on the train set but 0.952 on the test set. It grows to depth 65 with 1,944 leaves, so it remembers the train data.

The depth curve shows the same thing: train accuracy keeps going up, but validation F1 stops at about 0.80 after max_depth ≈ 16.

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/3_depth_curve.png" alt="max_depth vs score"></td>
  </tr>
  <tr>
    <td align="center"><b>max_depth vs score</b><br/>Validation F1 is flat after depth 16, deeper trees only fit the train set more.</td>
  </tr>
</table>

### 2. Baseline vs Tuned (test set)

Best parameters from GridSearchCV: `criterion = gini`, `max_depth = None`, `min_samples_leaf = 1`, `class_weight = balanced`.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Normal vs abnormal accuracy | Depth | Leaves |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.952 | 0.783 | 0.800 | 0.791 | 0.957 | 65 | 1,944 |
| Tuned | **0.955** | **0.823** | **0.806** | **0.814** | **0.960** | 84 | 2,386 |

The tuned model is only a little better. The main change is `class_weight = balanced`, which gives the small classes (S, F) more weight.

### 3. Score per class (tuned model)

| Class | Precision | Recall | F1 | Test beats |
|---|---:|---:|---:|---:|
| N normal | 0.974 | 0.977 | **0.976** | 14,494 |
| S supraventricular | 0.700 | 0.634 | 0.665 | 445 |
| V ventricular | 0.861 | 0.839 | 0.850 | 1,158 |
| F fusion | 0.648 | 0.633 | 0.640 | 128 |
| Q unknown | 0.930 | 0.946 | 0.938 | 1,286 |

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/5_confusion_tuned.png" alt="Confusion matrix tuned"></td>
    <td align="center" width="50%"><img src="figures/7_f1_per_class.png" alt="F1 per class"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix (tuned)</b><br/>Most mistakes go to class N: 31.7% of S beats and 28.9% of F beats are predicted as normal.</td>
    <td align="center"><b>F1-score per class</b><br/>N and Q are easy. S and F are the hardest because they have very few beats.</td>
  </tr>
</table>

### 4. Which signal points the tree uses

<table>
  <tr>
    <td align="center"><img src="figures/8_feature_importance.png" alt="Feature importance"></td>
  </tr>
  <tr>
    <td align="center"><b>Feature importance vs average normal beat</b><br/>The tree uses the points at the start of the beat (point 0–3, the R peak) and point 87 the most.</td>
  </tr>
</table>

## Discussion

- **Accuracy looks high but is not the full story.** 82.8% of the beats are normal, so a model that always says "N" already gets about 0.83 accuracy. That is why F1 macro (mean of the 5 classes) is used to compare the models.
- **Small classes are weak.** S and F have only 2.5% and 0.7% of the data, and about 30% of them are predicted as normal. For a medical use, missing an abnormal beat is worse than a false alarm, so recall of S and F should be higher.
- **Limits:** one Decision Tree is simple and easy to read (figure 9 shows the first levels), but it overfits and is not stable. Only `mitbih_train.csv` was used, split into train and test.
- **Ideas to improve:** use more data for the small classes (oversampling), use features such as RR interval or QRS width instead of the raw 187 points, or try Random Forest, which uses many trees.
- **Use:** screening long ECG recordings to flag abnormal beats, as a helper for a doctor (not to replace one).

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

A full run takes about 5–10 minutes (most of the time is `fine_tune.py`). If `ECG_dataset/mitbih_train.csv` is missing, `run_all.py` stops at the first step and shows where to put the file.

## Summary

A Decision Tree can classify ECG heartbeats into 5 classes with 95.5% accuracy and F1 macro 0.814 on the test set. Normal (N) and unknown (Q) beats are classified well, but the rare classes S and F are often predicted as normal because the data is very imbalanced. Tuning with `class_weight = balanced` helps the small classes a little. Better features or a stronger model such as Random Forest may improve the results.

## References

[1] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. In *2018 IEEE International Conference on Healthcare Informatics (ICHI)*, pp. 443–444.

[2] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), pp. 45–50.
