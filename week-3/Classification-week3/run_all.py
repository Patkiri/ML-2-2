# run_all.py
# Run the whole project (all steps) in order:
# load_data -> preprocess -> decision_tree -> fine_tune -> evaluation -> plot_result

import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

steps = ["load_data.py", "preprocess.py", "decision_tree.py",
         "fine_tune.py", "evaluation.py", "plot_result.py"]

for step in steps:
    print("\n==========", step, "==========", flush=True)
    result = subprocess.run([sys.executable, os.path.join(BASE_DIR, step)])
    if result.returncode != 0:
        print("\nStopped at", step, "-> fix the error above and run again.")
        sys.exit(1)

print("\nDone! See results/ (csv), figures/ (png) and model/ (pkl)")
