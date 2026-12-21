# Step 5: test both models with the test set (data the model never saw)
import os
import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

from load_data import RESULT_DIR, SHORT_NAMES
from preprocess import preprocess
from decision_tree import MODEL_DIR


def evaluate(model, x_test, y_test, name):
    y_pred = model.predict(x_test)

    # 2 classes: normal (0) vs abnormal (1-4)
    abnormal_true = (y_test != 0)
    abnormal_pred = (y_pred != 0)

    score = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro"),
        "recall_macro": recall_score(y_test, y_pred, average="macro"),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "accuracy_normal_vs_abnormal": accuracy_score(abnormal_true, abnormal_pred),
        "depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
    }

    report = classification_report(y_test, y_pred, target_names=SHORT_NAMES, output_dict=True)
    report = pd.DataFrame(report).T.round(4)
    report.to_csv(os.path.join(RESULT_DIR, "report_" + name + ".csv"))

    cm = confusion_matrix(y_test, y_pred)
    cm = pd.DataFrame(cm, index=SHORT_NAMES, columns=SHORT_NAMES)
    cm.to_csv(os.path.join(RESULT_DIR, "confusion_" + name + ".csv"))

    print("\n=====", name, "=====")
    print(classification_report(y_test, y_pred, target_names=SHORT_NAMES, digits=4))
    print("Confusion matrix (row = true, column = predict)")
    print(cm)
    return score


if __name__ == "__main__":
    x_train, x_test, y_train, y_test = preprocess()

    scores = []
    for name in ["baseline", "tuned"]:
        path = os.path.join(MODEL_DIR, "dt_" + name + ".pkl")
        if not os.path.exists(path):
            print("Model not found:", path, "-> run decision_tree.py / fine_tune.py first")
            continue
        model = joblib.load(path)
        scores.append(evaluate(model, x_test, y_test, name))

    scores = pd.DataFrame(scores).round(4)
    scores.to_csv(os.path.join(RESULT_DIR, "compare_models.csv"), index=False)
    print("\n", scores.to_string(index=False))
    print("Saved -> results/compare_models.csv")
