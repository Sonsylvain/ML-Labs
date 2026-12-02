"""Run every Lab 7 task in order: python lab07/src/run_all.py"""

import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
TASKS = ["task1_baseline.py", "task2_pruning.py", "task3_latency_size.py", "task4_distillation.py",
         "task5_summary.py"]

if __name__ == "__main__":
    for task in TASKS:
        print(f"\n########## {task} ##########", flush=True)
        runpy.run_path(str(SRC / task), run_name="__main__")
