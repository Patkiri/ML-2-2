# Step 4: fine tune the Decision Tree
#  4.1 depth curve  : try max_depth 2..30, see where it starts to overfit
#  4.2 grid search  : GridSearchCV (3-fold) on a part of train data (faster)
#  4.3 train the best parameters again with all train data
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

from load_data import RESULT_DIR
from preprocess import preprocess, RANDOM_SEED
from decision_tree import train_tree, MODEL_DIR

DEPTH_LIST = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30]
N_SEARCH = 20000          # rows used for grid search (full data is slow)

PARAM_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [10, 15, 20, None],
    "min_samples_leaf": [1, 5, 10],
    "class_weight": [None, "balanced"],
}


def depth_curve(x_train, y_train):
    # split some train data out as validation, do not touch the test set
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_SEED)

    rows = []
    for depth in DEPTH_LIST:
        model = train_tree(x_tr, y_tr, {"max_depth": depth})
        train_acc = accuracy_score(y_tr, model.predict(x_tr))
        val_pred = model.predict(x_val)
        val_acc = accuracy_score(y_val, val_pred)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        print("  max_depth=%2d  train acc=%.4f  val acc=%.4f  val f1=%.4f"
              % (depth, train_acc, val_acc, val_f1))
        rows.append({"max_depth": depth, "train_accuracy": train_acc,
                     "val_accuracy": val_acc, "val_f1_macro": val_f1})
    return pd.DataFrame(rows).round(4)


def grid_search(x_train, y_train):
    # take a smaller part of train data (keep class %)
    x_small, _, y_small, _ = train_test_split(
        x_train, y_train, train_size=N_SEARCH, stratify=y_train, random_state=RANDOM_SEED)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    tree = DecisionTreeClassifier(random_state=RANDOM_SEED)
    search = GridSearchCV(tree,
                          PARAM_GRID, cv=cv, scoring="f1_macro", n_jobs=-1)
    search.fit(x_small, y_small)
    return search


if __name__ == "__main__":
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    x_train, x_test, y_train, y_test = preprocess()

    print("4.1 Depth curve")
    curve = depth_curve(x_train, y_train)
    curve.to_csv(os.path.join(RESULT_DIR, "depth_curve.csv"), index=False)

    print("\n4.2 Grid search (%d combinations x 3 folds) ..." %
          (len(PARAM_GRID["criterion"]) * len(PARAM_GRID["max_depth"]) *
           len(PARAM_GRID["min_samples_leaf"]) * len(PARAM_GRID["class_weight"])))
    start = time.time()
    search = grid_search(x_train, y_train)
    print("Search time: %.1f sec" % (time.time() - start))

    table = pd.DataFrame(search.cv_results_)
    table = table[["param_criterion", "param_max_depth", "param_min_samples_leaf",
                   "param_class_weight", "mean_test_score", "std_test_score", "rank_test_score"]]
    table = table.sort_values("rank_test_score")
    table.to_csv(os.path.join(RESULT_DIR, "grid_search_result.csv"), index=False)
    print("\nTop 5:")
    print(table.head(5).to_string(index=False))

    best = search.best_params_
    print("\nBest params:", best)
    pd.DataFrame([best]).to_csv(os.path.join(RESULT_DIR, "best_params.csv"), index=False)

    print("\n4.3 Train the best tree with all train data ...")
    model = train_tree(x_train, y_train, best)
    print("Tree depth: %d  leaves: %d" % (model.get_depth(), model.get_n_leaves()))
    joblib.dump(model, os.path.join(MODEL_DIR, "dt_tuned.pkl"))
    print("Saved -> model/dt_tuned.pkl")
