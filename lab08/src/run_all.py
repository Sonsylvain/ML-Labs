"""Run Lab 8 Tasks 1-5 in order (Lab 7 must have finished: its checkpoints are the models quantized here).

The project milestone (Task 6) lives in project/ and is run separately: python project/src/run_all.py
"""

import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

for task in ["task1_manual_quant", "task2_dynamic", "task3_static", "task4_onnx", "task5_variants"]:
    print(f"\n########## {task}.py ##########", flush=True)
    runpy.run_path(str(SRC / f"{task}.py"), run_name="__main__")
