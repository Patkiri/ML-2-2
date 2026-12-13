import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from load_data import load_data, CLASS_NAMES

N_PER_CLASS = 600
RANDOM_SEED = 67
USE_SCALER = True

def balance_classes(x, y, n_per_class=N_PER_CLASS, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    picked = []
    for label in CLASS_NAMES:
        idx = np.where(y == label)[0]
        chosen = rng.choice(idx, size=n_per_class, replace=False)
        picked.append(chosen)
    picked = np.concatenate(picked)
    rng.shuffle(picked)
    return x[picked], y[picked]

def scale_data(x):
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    return x_scaled

def preprocess(use_scaler=USE_SCALER):
    x, y = load_data()
    x_bal, y_bal = balance_classes(x, y)
    if use_scaler:
        x_bal = scale_data(x_bal)
    return x_bal, y_bal

def show_summary(x, y):
    print("After preprocess:", x.shape)
    counts = pd.Series(y).value_counts().sort_index()
    for label in counts.index:
        print(" ", label, CLASS_NAMES[label], ":", counts[label])
    print("Signal min: %.3f  max: %.3f" % (x.min(), x.max()))

if __name__ == "__main__":
    x, y = preprocess()
    show_summary(x, y)