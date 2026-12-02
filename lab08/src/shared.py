"""Shared setup for Lab 8: quantization and export of the Lab 7 models.

Lab 8 trains nothing for Tasks 1-5. It reuses Lab 7's data loading, model classes and measurement code
(lab07/src/common.py) and Lab 7's trained checkpoints (lab07/checkpoints/): the BigCNN baseline, the pruned models
and the distilled student. Run Lab 7 first.

LAB07_SMOKE=<dir> (the same variable Lab 7 uses) points everything at a Lab 7 smoke run: its checkpoints, the small
data subset, and results written to <dir>/lab08_results instead of lab08/results.
"""

import copy
import platform
import sys
import zlib
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = LAB_DIR.parent
sys.path.insert(0, str(REPO_DIR / "lab07" / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

import common as l7  # noqa: E402  (Lab 7's shared module; also sets matplotlib to Agg and 4 threads)
from common import BigCNN, SmallCNN, evaluate, latency_ms, load_data, n_params, state_bytes  # noqa: E402,F401

SMOKE = l7.SMOKE
L7_CKPT, L7_RESULTS = l7.CKPT_DIR, l7.RESULTS_DIR
RESULTS_DIR = Path(SMOKE) / "lab08_results" if SMOKE else LAB_DIR / "results"
ART_DIR = Path(SMOKE) / "lab08_artifacts" if SMOKE else LAB_DIR / "checkpoints"  # .onnx files, git-ignored
for d in (RESULTS_DIR, ART_DIR):
    d.mkdir(parents=True, exist_ok=True)

THREADS = l7.THREADS
SEED = l7.SEED
RUNS = {1: 200, 256: 30}  # latency protocol from Labs 3 and 7: runs per batch size, p50/p95


def pick_engine() -> str:
    """fbgemm on x86 (Intel/AMD), qnnpack on ARM (Apple Silicon), as the manual asks."""
    arm = platform.machine().lower() in ("arm64", "aarch64")
    engine = "qnnpack" if arm else "fbgemm"
    if engine not in torch.backends.quantized.supported_engines:
        raise RuntimeError(f"{engine} not in {torch.backends.quantized.supported_engines}")
    torch.backends.quantized.engine = engine
    return engine


ENGINE = pick_engine()


def platform_info() -> dict:
    return {"engine": ENGINE, "machine": platform.machine(), "cpu": platform.processor(),
            "torch": torch.__version__, "threads": THREADS}


# ---------------------------------------------------------------- Lab 7 models

def load_baseline() -> BigCNN:
    m = BigCNN()
    m.load_state_dict(torch.load(L7_CKPT / "baseline.pt"))
    return m.eval()


def load_student(arm: str = "distilled", seed: int = 42) -> SmallCNN:
    m = SmallCNN()
    m.load_state_dict(torch.load(L7_CKPT / f"student_{arm}_{seed}.pt"))
    return m.eval()


def load_pruned() -> dict:
    """The two pruned models Lab 7's Task 5 selected: the sparsest global-unstructured model and the most aggressive
    structured model whose fine-tuned accuracy is within 0.5 point of the baseline."""
    from task3_latency_size import load_structured, load_unstructured
    from task5_summary import pick
    prn = pd.read_csv(L7_RESULTS / "pruning.csv")
    base_acc = pd.read_csv(L7_RESULTS / "baseline.csv").test_acc.iloc[0]
    g, s = pick(prn, "global", base_acc), pick(prn, "structured", base_acc)
    return {"global": (f"pruned, global unstructured {g.target:.0%}", load_unstructured("global", g.target)),
            "structured": (f"pruned, structured {s.target:.0%} filters ({s.channels})", load_structured(s.target))}


# ---------------------------------------------------------------- quantization

def calibration_images(data, n: int = 500, seed: int = SEED) -> torch.Tensor:
    """n random training images (seeded), the calibration set used by Tasks 3-5."""
    idx = torch.randperm(len(data.x_train), generator=torch.Generator().manual_seed(seed))[:n]
    return data.x_train[idx]


def dynamic_quantize(model: nn.Module) -> nn.Module:
    """Post-training dynamic quantization: int8 weights for nn.Linear, activations quantized on the fly per batch.
    PyTorch's eager dynamic quantization has no Conv2d kernel, so convolutions stay fp32."""
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


def static_quantize(model: nn.Module, calib: torch.Tensor, batch: int = 100) -> nn.Module:
    """Post-training static quantization with FX graph mode.

    FX traces the model, so the Lab 7 classes need no QuantStub/DeQuantStub edits: conv+relu and linear+relu are
    fused, observers are inserted, the calibration images are run through, then convert_fx builds int8 modules.
    The engine's default qconfig: per-channel symmetric int8 weights, per-tensor affine uint8 activations with a
    histogram observer.
    """
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    m = copy.deepcopy(model).eval()
    prepared = prepare_fx(m, get_default_qconfig_mapping(ENGINE), example_inputs=(calib[:1],))
    with torch.no_grad():
        for i in range(0, len(calib), batch):
            prepared(calib[i:i + batch])
    return convert_fx(prepared)


# ---------------------------------------------------------------- measurement

def file_kb(model: nn.Module) -> float:
    """Size of torch.save(state_dict) in KB: what would be shipped."""
    return len(state_bytes(model.state_dict())) / 1024


def zlib_kb(model: nn.Module) -> float:
    """The same file zlib-compressed (level 9). Matters for pruned models, whose zeros compress."""
    return len(zlib.compress(state_bytes(model.state_dict()), 9)) / 1024


@torch.inference_mode()
def predictions(model, x, batch: int = 1000) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


def measure(model, data, reference_logits=None) -> dict:
    """Accuracy, size, latency (b=1 and b=256) and, given fp32 logits, agreement with the fp32 model."""
    logits = predictions(model, data.x_test)
    row = {"test_acc": float((logits.argmax(1) == data.y_test).float().mean()),
           "size_kb": file_kb(model), "size_zlib_kb": zlib_kb(model)}
    if reference_logits is not None:
        row["agreement_with_fp32"] = float((logits.argmax(1) == reference_logits.argmax(1)).float().mean())
    for b, runs in RUNS.items():
        lat = latency_ms(model, b, runs)
        row[f"latency_b{b}_p50_ms"], row[f"latency_b{b}_p95_ms"] = lat["p50_ms"], lat["p95_ms"]
    row["throughput_b256"] = 256e3 / row["latency_b256_p50_ms"]
    return row


def write_csv(df: pd.DataFrame, name: str, digits: int = 6) -> None:
    df.to_csv(RESULTS_DIR / name, index=False, float_format=f"%.{digits}g")


def fmt(df: pd.DataFrame) -> str:
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        return df.to_string(index=False, float_format=lambda v: f"{v:.4g}")
