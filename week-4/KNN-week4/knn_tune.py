# knn_tune.py
# ขั้นที่ 3: หาค่าที่ดีที่สุดของ KNN ด้วยข้อมูล validation
#   ลอง 3 อย่างพร้อมกัน:
#     - วิธี scale : none / minmax / standard
#     - k (จำนวนเพื่อนบ้าน) : 1, 3, 5, 7, 9, 11, 15, 21
#     - weights : uniform (ทุกเพื่อนบ้านโหวตเท่ากัน) / distance (ยิ่งใกล้ยิ่งโหวตหนัก)
#   วัดผลด้วย F1 macro (เฉลี่ยทุกคลาสเท่ากัน) เพราะข้อมูลไม่สมดุล
#   ถ้าดูแค่ accuracy โมเดลที่ทาย N ตลอดก็ได้ ~0.83 แล้ว
#   ผลลัพธ์: results/tuning_result.csv, results/best_params.csv

import os
import time
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score

from load_data import RESULT_DIR
from preprocess import preprocess, split_train_val, scale_data, SCALERS

K_LIST = [1, 3, 5, 7, 9, 11, 15, 21]
WEIGHTS = ["uniform", "distance"]


def tune_one_scaler(x_tr, y_tr, x_val, y_val, method):
    # scale ครั้งเดียว แล้วลองทุก k และทุก weights
    x_tr_s, x_val_s = scale_data(x_tr, x_val, method)
    rows = []
    for weights in WEIGHTS:
        for k in K_LIST:
            start = time.time()
            model = KNeighborsClassifier(n_neighbors=k, weights=weights, n_jobs=-1)
            model.fit(x_tr_s, y_tr)          # KNN แค่ "จำ" ข้อมูล train ไว้ ไม่ได้เรียนอะไร
            y_pred = model.predict(x_val_s)  # งานหนักอยู่ตรงนี้: วัดระยะไปหาทุกแถวใน train
            used = time.time() - start

            acc = accuracy_score(y_val, y_pred)
            f1 = f1_score(y_val, y_pred, average="macro")
            print("  scaler=%-8s weights=%-8s k=%2d  acc=%.4f  f1=%.4f  (%.1f s)"
                  % (method, weights, k, acc, f1, used))
            rows.append({"scaler": method, "weights": weights, "k": k,
                         "val_accuracy": acc, "val_f1_macro": f1, "time_sec": used})
    return rows


def pick_best(table):
    # เลือก F1 สูงสุด ถ้าเท่ากันเลือก k ที่น้อยกว่า (โมเดลง่ายกว่า)
    table = table.sort_values(["val_f1_macro", "k"], ascending=[False, True])
    return table.iloc[0]


if __name__ == "__main__":
    os.makedirs(RESULT_DIR, exist_ok=True)

    x_train, x_test, y_train, y_test = preprocess()
    x_tr, x_val, y_tr, y_val = split_train_val(x_train, y_train)
    print("train:", x_tr.shape, " validation:", x_val.shape)

    rows = []
    for method in SCALERS:
        print("\n--- scaler:", method, "---")
        rows += tune_one_scaler(x_tr, y_tr, x_val, y_val, method)

    table = pd.DataFrame(rows).round(4)
    table.to_csv(os.path.join(RESULT_DIR, "tuning_result.csv"), index=False)

    best = pick_best(table)
    print("\nBest:", dict(best))
    best[["scaler", "weights", "k", "val_f1_macro"]].to_frame().T.to_csv(
        os.path.join(RESULT_DIR, "best_params.csv"), index=False)
    print("Saved -> results/tuning_result.csv, results/best_params.csv")
