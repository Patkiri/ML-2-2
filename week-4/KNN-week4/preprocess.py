# preprocess.py
# ขั้นที่ 2: เตรียมข้อมูลก่อนเข้า KNN
#   2.1 แบ่ง train / test = 80 / 20 ใช้ seed 67 เหมือน week 3
#       -> ได้ test ชุดเดียวกับ Decision Tree ของ week 3 เลยเอาผลมาเทียบกันได้ตรง ๆ
#   2.2 แบ่ง train ออกอีกเป็น train / validation ไว้ใช้หาค่า k
#       (ห้ามใช้ test ตอนจูน ไม่งั้นเหมือนแอบดูข้อสอบ)
#   2.3 scale ข้อมูล: KNN ตัดสินจาก "ระยะห่าง" ระหว่างจุด การ scale จึงเปลี่ยนผลได้
#       (ต่างจาก Decision Tree ที่ไม่สนใจ scale)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from load_data import load_data, CLASS_NAMES

TEST_SIZE = 0.2
VAL_SIZE = 0.2
RANDOM_SEED = 67
SCALERS = ["none", "minmax", "standard"]   # วิธี scale ที่จะลองเทียบกัน


def split_train_test(x, y):
    # stratify=y คือให้สัดส่วนแต่ละคลาสใน train กับ test เท่ากัน
    return train_test_split(x, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED)


def split_train_val(x_train, y_train):
    # แบ่งจาก train เท่านั้น (test ยังเก็บไว้ไม่แตะ)
    return train_test_split(x_train, y_train, test_size=VAL_SIZE,
                            stratify=y_train, random_state=RANDOM_SEED)


def scale_data(x_fit, x_other, method):
    # fit (หา mean/std หรือ min/max) จากข้อมูล train อย่างเดียว
    # แล้วเอาค่าเดียวกันไปแปลงข้อมูลอีกชุด -> ไม่ให้ข้อมูล test รั่วเข้าไปตอน fit
    if method == "none":
        return x_fit, x_other
    if method == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()
    x_fit_scaled = scaler.fit_transform(x_fit)
    x_other_scaled = scaler.transform(x_other)
    return x_fit_scaled, x_other_scaled


def preprocess():
    # คืนค่า train/test (ยังไม่ scale เพราะจะเลือกวิธี scale ทีหลัง)
    x, y = load_data()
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

    x_tr, x_val, y_tr, y_val = split_train_val(x_train, y_train)
    print("\nใช้หาค่า k -> train:", x_tr.shape, " validation:", x_val.shape)
