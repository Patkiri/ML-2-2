# knn_test.py
# ขั้นที่ 4: ทดสอบกับ test set (ข้อมูลที่โมเดลไม่เคยเห็น)
#   4.1 Dummy (ทายคลาสที่เจอบ่อยสุดตลอด = N) -> เป็นเส้นขั้นต่ำ ถ้าโมเดลแพ้อันนี้คือใช้ไม่ได้
#   4.2 KNN ใช้ค่าที่ดีที่สุดจาก knn_tune.py แล้ว fit ด้วย train ทั้งหมด
#   4.3 เอาผล Decision Tree ของ week 3 (test ชุดเดียวกัน) มาเทียบ ถ้าหาไฟล์เจอ
#   ผลลัพธ์: results/compare_models.csv, report_*.csv, confusion_knn.csv

import os
import time
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

from load_data import BASE_DIR, RESULT_DIR, SHORT_NAMES
from preprocess import preprocess, scale_data

# ผล Decision Tree ของ week 3 (อยู่ใน repo เดียวกัน)
WEEK3_DIR = os.path.join(BASE_DIR, "..", "..", "week-3", "Classification-week3", "results")


def get_scores(name, y_test, y_pred, predict_time):
    # รวมตัวชี้วัดหลักไว้ใน dict เดียว
    abnormal_true = (y_test != 0)   # ปกติ (N) vs ผิดปกติ (S, V, F, Q)
    abnormal_pred = (y_pred != 0)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro"),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "accuracy_normal_vs_abnormal": accuracy_score(abnormal_true, abnormal_pred),
        "predict_time_sec": predict_time,
    }


def save_report(name, y_test, y_pred):
    # precision / recall / f1 รายคลาส
    report = classification_report(y_test, y_pred, target_names=SHORT_NAMES,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.round(4).to_csv(os.path.join(RESULT_DIR, "report_" + name + ".csv"))


if __name__ == "__main__":
    os.makedirs(RESULT_DIR, exist_ok=True)
    x_train, x_test, y_train, y_test = preprocess()
    scores = []

    # 4.1 Dummy baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(x_train, y_train)
    y_dummy = dummy.predict(x_test)
    scores.append(get_scores("dummy (always N)", y_test, y_dummy, 0.0))
    save_report("dummy", y_test, y_dummy)

    # 4.2 KNN ที่จูนแล้ว
    best = pd.read_csv(os.path.join(RESULT_DIR, "best_params.csv")).iloc[0]
    k = int(best["k"])
    print("Best params from validation: scaler=%s weights=%s k=%d"
          % (best["scaler"], best["weights"], k))

    x_train_s, x_test_s = scale_data(x_train, x_test, best["scaler"])
    model = KNeighborsClassifier(n_neighbors=k, weights=best["weights"], n_jobs=-1)
    model.fit(x_train_s, y_train)
    start = time.time()
    y_pred = model.predict(x_test_s)
    predict_time = time.time() - start

    scores.append(get_scores("KNN (k=%d)" % k, y_test, y_pred, predict_time))
    save_report("knn", y_test, y_pred)

    cm = pd.DataFrame(confusion_matrix(y_test, y_pred), index=SHORT_NAMES, columns=SHORT_NAMES)
    cm.to_csv(os.path.join(RESULT_DIR, "confusion_knn.csv"))

    print("\n===== KNN on test set =====")
    print(classification_report(y_test, y_pred, target_names=SHORT_NAMES, digits=4))
    print("Confusion matrix (แถว = คลาสจริง, คอลัมน์ = ที่ทาย)")
    print(cm)

    # 4.3 Decision Tree จาก week 3
    dt_file = os.path.join(WEEK3_DIR, "compare_models.csv")
    if os.path.exists(dt_file):
        dt = pd.read_csv(dt_file)
        dt = dt[dt["model"] == "tuned"].iloc[0]
        scores.append({"model": "Decision Tree (week 3)", "accuracy": dt["accuracy"],
                       "precision_macro": dt["precision_macro"], "recall_macro": dt["recall_macro"],
                       "f1_macro": dt["f1_macro"],
                       "accuracy_normal_vs_abnormal": dt["accuracy_normal_vs_abnormal"],
                       "predict_time_sec": None})
    else:
        print("ไม่เจอผล week 3 -> ข้ามการเทียบกับ Decision Tree")

    scores = pd.DataFrame(scores).round(4)
    scores.to_csv(os.path.join(RESULT_DIR, "compare_models.csv"), index=False)
    print("\n", scores.to_string(index=False))
    print("Saved -> results/compare_models.csv")
