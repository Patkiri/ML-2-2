import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from load_data import load_data, CLASS_NAMES

TEST_SIZE = 0.2
RANDOM_SEED = 67

# Decision Tree splits by threshold (value <= t), so scaling is not needed.
# The signal is already in 0-1 too.

def remove_missing(x, y):
    keep = ~np.isnan(x).any(axis=1)
    return x[keep], y[keep]

def split_train_test(x, y, test_size=TEST_SIZE, seed=RANDOM_SEED):
    # stratify = keep the same class % in train and test
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=seed)
    return x_train, x_test, y_train, y_test

def preprocess():
    x, y = load_data()
    x, y = remove_missing(x, y)
    return split_train_test(x, y)

def show_summary(x_train, x_test, y_train, y_test):
    print("Train:", x_train.shape, " Test:", x_test.shape)
    train_count = pd.Series(y_train).value_counts().sort_index()
    test_count = pd.Series(y_test).value_counts().sort_index()
    for label in CLASS_NAMES:
        print("  %d %-30s train: %6d  test: %5d" % (label, CLASS_NAMES[label],
                                                   train_count[label], test_count[label]))

if __name__ == "__main__":
    x_train, x_test, y_train, y_test = preprocess()
    show_summary(x_train, x_test, y_train, y_test)
