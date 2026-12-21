# Step 3: train a basic Decision Tree (default parameters) = baseline model
import os
import time
import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

from load_data import BASE_DIR, RESULT_DIR
from preprocess import preprocess, RANDOM_SEED

MODEL_DIR = os.path.join(BASE_DIR, "model")


def train_tree(x_train, y_train, params=None):
    if params is None:
        params = {}
    model = DecisionTreeClassifier(random_state=RANDOM_SEED, **params)
    model.fit(x_train, y_train)
    return model


if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    x_train, x_test, y_train, y_test = preprocess()

    print("Training Decision Tree (default) ...")
    start = time.time()
    model = train_tree(x_train, y_train)
    train_time = time.time() - start
    print("Train time: %.1f sec" % train_time)

    train_acc = accuracy_score(y_train, model.predict(x_train))
    test_pred = model.predict(x_test)
    test_acc = accuracy_score(y_test, test_pred)
    test_f1 = f1_score(y_test, test_pred, average="macro")

    print("Train accuracy: %.4f" % train_acc)
    print("Test accuracy : %.4f" % test_acc)
    print("Test F1 macro : %.4f" % test_f1)
    print("Tree depth: %d  leaves: %d" % (model.get_depth(), model.get_n_leaves()))

    result = pd.DataFrame([{
        "model": "baseline",
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "test_f1_macro": test_f1,
        "depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
        "train_time_sec": train_time,
    }]).round(4)
    result.to_csv(os.path.join(RESULT_DIR, "baseline_result.csv"), index=False)

    joblib.dump(model, os.path.join(MODEL_DIR, "dt_baseline.pkl"))
    print("Saved -> model/dt_baseline.pkl")
