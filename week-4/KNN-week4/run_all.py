# run_all.py
# รันทุกขั้นตามลำดับ:
# load_data -> preprocess -> knn_tune -> knn_test -> plot_result

import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

steps = ["load_data.py", "preprocess.py", "knn_tune.py", "knn_test.py", "plot_result.py"]

for step in steps:
    print("\n==========", step, "==========", flush=True)
    result = subprocess.run([sys.executable, os.path.join(BASE_DIR, step)])
    if result.returncode != 0:
        # ถ้าขั้นไหนพัง ให้หยุดเลย ไม่ต้องรันขั้นต่อไป
        print("\nStopped at", step, "-> fix the error above and run again.")
        sys.exit(1)

print("\nDone! See results/ (csv) and figures/ (png)")
