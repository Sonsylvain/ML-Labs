"""Shared setup for Lab 7: data, the teacher/student CNNs, training (with optional distillation), and measurements.

Fashion-MNIST is decoded once into tensors (no per-sample ToTensor): Lab 6 showed per-sample transforms are the
data-loading bottleneck on this CPU, and here every task trains many models. The 55k/5k train/val split uses the
same seeded permutation as Labs 3 and 6 (torch.utils.data.random_split with seed 42).
"""

import io
import json
import os
import random
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file-only backend: Tk fails when no desktop window has focus (locked screen)
import numpy as np  # noqa: E402
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

LAB_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
CKPT_DIR = LAB_DIR / "checkpoints"  # git-ignored
DATA_DIR = REPO_DIR / "data"
# LAB07_SMOKE=<dir>: exercise every code path on a tiny subset, 1 epoch, writing to <dir> instead of the lab folders
SMOKE = os.environ.get("LAB07_SMOKE")
if SMOKE:
    RESULTS_DIR, CKPT_DIR = Path(SMOKE) / "results", Path(SMOKE) / "checkpoints"
for d in (RESULTS_DIR, CKPT_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
THREADS = 4            # same as Lab 6, so timings are comparable
BATCH = 128
LR = 1e-3              # Adam, the Lab 3/6 recipe
EPOCHS = 1 if SMOKE else 10  # teacher and students
MEAN, STD = 0.2860, 0.3530

torch.set_num_threads(THREADS)


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- data

@dataclass
class Data:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor


def load_data() -> Data:
    def to_tensors(ds):
        x = (ds.data.float().div(255).unsqueeze(1) - MEAN) / STD
        return x, ds.targets.clone()

    x, y = to_tensors(datasets.FashionMNIST(DATA_DIR, train=True, download=True))
    xt, yt = to_tensors(datasets.FashionMNIST(DATA_DIR, train=False, download=True))
    perm = torch.randperm(60000, generator=torch.Generator().manual_seed(SEED))  # == random_split(55000, 5000)
    tr, va = perm[:55000], perm[55000:]
    if SMOKE:
        tr, va, xt, yt = tr[:1024], va[:512], xt[:512], yt[:512]
    return Data(x[tr], y[tr], x[va], y[va], xt, yt)


def batches(x, y, batch_size: int, generator: torch.Generator):
    idx = torch.randperm(len(x), generator=generator)
    for i in range(0, len(x), batch_size):
        j = idx[i:i + batch_size]
        yield x[j], y[j]


# ---------------------------------------------------------------- models

class BigCNN(nn.Module):
    """Oversized teacher, ~1.0M parameters.

    Conv(1,c1,3)-ReLU-Pool -> Conv(c1,c2,3)-ReLU-Pool -> Conv(c2,c3,3)-ReLU -> Flatten(c3*7*7) -> FC(hidden)-ReLU -> FC(10)
    With the default (32, 64, 128) channels the three convs do ~88% of the multiply-adds but hold ~9% of the
    parameters; the first FC layer holds ~90% of the parameters. Channels are arguments so structured pruning can
    build the physically smaller network.
    """

    def __init__(self, channels=(32, 64, 128), hidden: int = 144):
        super().__init__()
        c1, c2, c3 = channels
        self.channels, self.hidden = tuple(channels), hidden
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # 14 -> 7
        x = F.relu(self.conv3(x))                    # 7 x 7
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)


class SmallCNN(nn.Module):
    """Student, ~106k parameters: Conv(1,16)-Pool-Conv(16,32)-Pool-FC(1568,64)-FC(64,10)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)


def prunable(model) -> list[tuple[nn.Module, str]]:
    """(module, 'weight') for every conv and linear layer. Biases are left dense (they are <0.1% of parameters)."""
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


# ---------------------------------------------------------------- training

def kd_loss(student_logits, teacher_logits, labels, T: float, alpha: float):
    """alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(teacher_T || student_T)  (Hinton et al., 2015).

    F.kl_div(log q, p) computes KL(p || q) with p = softmax(teacher/T), q = softmax(student/T). The manual writes the
    divergence between the two softened distributions; this is the standard direction, whose gradient w.r.t. the
    student logits is (q - p) / T. The T^2 factor keeps that gradient on the same scale as the CE term.
    """
    ce = F.cross_entropy(student_logits, labels)
    kl = F.kl_div(F.log_softmax(student_logits / T, dim=1), F.softmax(teacher_logits / T, dim=1),
                  reduction="batchmean")
    return alpha * ce + (1 - alpha) * T * T * kl


@torch.inference_mode()
def evaluate(model, x, y, batch_size: int = 1000) -> tuple[float, float]:
    model.eval()
    loss, correct = 0.0, 0
    for i in range(0, len(x), batch_size):
        logits = model(x[i:i + batch_size])
        loss += F.cross_entropy(logits, y[i:i + batch_size], reduction="sum").item()
        correct += (logits.argmax(1) == y[i:i + batch_size]).sum().item()
    return loss / len(x), correct / len(x)


def train(model, data: Data, epochs: int, lr: float = LR, seed: int = SEED, teacher=None,
          T: float = 4.0, alpha: float = 0.5, name: str = "") -> list[dict]:
    """Adam, batch 128, seeded data order. With a teacher, the loss is kd_loss; otherwise cross-entropy."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    if teacher is not None:
        teacher.eval()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total, n = time.perf_counter(), 0.0, 0
        for xb, yb in batches(data.x_train, data.y_train, BATCH, gen):
            logits = model(xb)
            if teacher is None:
                loss = F.cross_entropy(logits, yb)
            else:
                with torch.no_grad():
                    t_logits = teacher(xb)
                loss = kd_loss(logits, t_logits, yb, T, alpha)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        secs = time.perf_counter() - t0
        val_loss, val_acc = evaluate(model, data.x_val, data.y_val)
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, "val_acc": val_acc,
                        "epoch_seconds": secs})
        print(f"[{name}] epoch {epoch}/{epochs}  train_loss {total / n:.4f}  val_loss {val_loss:.4f}  "
              f"val_acc {val_acc:.4f}  {secs:.1f}s", flush=True)
    return history


# ---------------------------------------------------------------- counting

def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def n_nonzero(model) -> int:
    return sum(int((p != 0).sum()) for p in model.parameters())


def weight_sparsity(model) -> float:
    """Fraction of zero entries among conv/linear weights (what the pruning targets refer to)."""
    ws = [m.weight for m, _ in prunable(model)]
    total = sum(w.numel() for w in ws)
    return sum(int((w == 0).sum()) for w in ws) / total


def macs(model, sparse: bool = False) -> int:
    """Multiply-accumulates for one 1x28x28 image, counted with forward hooks.

    sparse=False: what a dense kernel executes. sparse=True: only MACs with a non-zero weight, the ideal a perfect
    sparse kernel could reach.
    """
    total = 0

    def hook(m, inp, out):
        nonlocal total
        w = m.weight
        per_weight = out.shape[2] * out.shape[3] if isinstance(m, nn.Conv2d) else 1
        total += (int((w != 0).sum()) if sparse else w.numel()) * per_weight

    hs = [m.register_forward_hook(hook) for m, _ in prunable(model)]
    with torch.inference_mode():
        model.eval()(torch.zeros(1, 1, 28, 28))
    for h in hs:
        h.remove()
    return total


# ---------------------------------------------------------------- size on disk

def state_bytes(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def dense_size(model) -> int:
    """torch.save of the state_dict, fp32, every zero stored."""
    return len(state_bytes(model.state_dict()))


def csr_torch_size(model) -> int:
    """Weights as torch sparse CSR tensors (int64 indices, PyTorch's format), biases dense."""
    sd = {}
    for name, t in model.state_dict().items():
        sd[name] = t.reshape(t.shape[0], -1).to_sparse_csr() if name.endswith("weight") else t
    return len(state_bytes(sd))


def csr_compact_size(model) -> int:
    """Hand-packed CSR: fp32 values, int16 column indices (max row length here is 6272 < 32768), int32 row pointers.

    Stored with np.savez into a buffer: the smallest honest sparse format without compression.
    """
    arrays = {}
    for name, t in model.state_dict().items():
        if name.endswith("weight"):
            m = t.reshape(t.shape[0], -1).numpy()
            rows, cols = np.nonzero(m)
            arrays[name + ".values"] = m[rows, cols].astype(np.float32)
            arrays[name + ".cols"] = cols.astype(np.int16)
            arrays[name + ".rowptr"] = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=m.shape[0]))]).astype(np.int32)
            arrays[name + ".shape"] = np.array(t.shape, dtype=np.int32)
        else:
            arrays[name] = t.numpy()
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return len(buf.getvalue())


def dense_zlib_size(model) -> int:
    """The dense file, zlib-compressed (level 9): what zipping the checkpoint gives for free."""
    return len(zlib.compress(state_bytes(model.state_dict()), 9))


def save_model(model, path: Path) -> int:
    torch.save(model.state_dict(), path)
    return os.path.getsize(path)


# ---------------------------------------------------------------- latency and energy

@torch.inference_mode()
def latency_ms(model, batch: int, runs: int, warmup: int = 10) -> dict:
    """Lab 3 protocol: warm up, then time `runs` forward passes on a fixed random batch. Returns p50/p95 in ms."""
    model.eval()
    x = torch.randn(batch, 1, 28, 28, generator=torch.Generator().manual_seed(0))
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        times.append(time.perf_counter() - t0)
    t = np.array(times) * 1e3
    return {"p50_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95))}


class EnergyMeter:
    """codecarbon's OfflineEmissionsTracker around a block; reports energy in joules (no network calls).

    On this Windows machine codecarbon has no RAPL / Power Gadget counters, so it estimates CPU power from the
    CPU's TDP (a constant while the process runs) plus 3 W per 8 GB of RAM. Energy is therefore an estimate that is
    essentially proportional to run time; the report says so. Only energy is reported, not CO2.
    """

    def __enter__(self):
        self.joules = float("nan")
        try:
            import logging
            from codecarbon import OfflineEmissionsTracker
            logging.getLogger("codecarbon").setLevel(logging.ERROR)
            self.tracker = OfflineEmissionsTracker(country_iso_code="USA", save_to_file=False, log_level="error",
                                                   measure_power_secs=1, tracking_mode="process")
            self.tracker.start()
        except Exception as e:  # codecarbon missing or failing must not stop the experiment
            print(f"[energy] codecarbon unavailable ({e}); energy not measured", flush=True)
            self.tracker = None
        self.t0 = time.perf_counter()  # after the tracker's own start-up, so `seconds` is the measured block only
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0  # before the tracker's shutdown
        if self.tracker is not None:
            try:
                self.tracker.stop()
                self.joules = self.tracker.final_emissions_data.energy_consumed * 3.6e6  # kWh -> J
            except Exception as e:
                print(f"[energy] codecarbon stop failed ({e})", flush=True)


@torch.inference_mode()
def inference_energy(model, n_images: int = 50_000, batch: int = 256, min_seconds: float = 15.0) -> dict:
    if SMOKE:
        n_images, min_seconds = 512, 2.0
    """Energy and time per 1000 images for batched inference; repeats the pass until at least min_seconds."""
    model.eval()
    x = torch.randn(batch, 1, 28, 28, generator=torch.Generator().manual_seed(0))
    for _ in range(5):
        model(x)
    done = 0
    with EnergyMeter() as e:
        while done < n_images or time.perf_counter() - e.t0 < min_seconds:
            model(x)
            done += batch
    return {"images": done, "seconds": e.seconds, "joules": e.joules,
            "ms_per_1000": e.seconds / done * 1e6, "joules_per_1000": e.joules / done * 1000}


def write_csv(df: pd.DataFrame, name: str, digits: int = 5) -> None:
    df.to_csv(RESULTS_DIR / name, index=False, float_format=f"%.{digits}f")


# ---------------------------------------------------------------- resumable runs

def cached(name: str, *artifacts: str):
    """Return the saved result row of a finished run, or None.

    A run counts as finished when its JSON row and every listed checkpoint file exist, so a run_all.py that is stopped
    part-way (e.g. killed for memory) resumes at the first unfinished run. Delete lab07/checkpoints/ to start over.
    """
    path = CKPT_DIR / f"{name}.json"
    if path.exists() and all((CKPT_DIR / a).exists() for a in artifacts):
        print(f"[{name}] already done, reusing {path.name}", flush=True)
        return json.loads(path.read_text())
    return None


def save_cached(name: str, row) -> None:
    (CKPT_DIR / f"{name}.json").write_text(json.dumps(row))
