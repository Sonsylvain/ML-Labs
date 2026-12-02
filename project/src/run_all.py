"""Project milestone: download + validate + featurize Speech Commands (data.py), then train the baseline (train.py).

    python project/src/run_all.py
data.py downloads ~2.3 GB once into data/ (git-ignored) and is skipped when the split files already exist.
"""

import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from common import load_config, path  # noqa: E402

out = path(load_config()["dataset"]["out_dir"])
steps = ["train.py"] if all((out / f"{s}.npz").exists() for s in ("train", "val", "test")) else ["data.py", "train.py"]
for step in steps:
    print(f"\n########## {step} ##########", flush=True)
    runpy.run_path(str(SRC / step), run_name="__main__")
