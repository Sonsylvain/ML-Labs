"""Shared helpers for the keyword-spotting project: config, paths, seeding, the log-mel front end and the model.

PROJECT_SMOKE=<dir>: read <dir>/speech_commands_v0.02.tar.gz (a small synthetic archive with the real layout, made by
make_smoke_archive.py) and write every output under <dir>, for a quick end-to-end check without the 2.3 GB download.
"""

import json
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from torch import nn  # noqa: E402

REPO_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = REPO_DIR / "project"
SMOKE = os.environ.get("PROJECT_SMOKE")


def load_config() -> dict:
    cfg = yaml.safe_load((PROJECT_DIR / "config.yaml").read_text(encoding="utf-8"))
    if SMOKE:
        s = Path(SMOKE)
        cfg["dataset"].update(archive=str(s / "speech_commands_v0.02.tar.gz"), out_dir=str(s / "features"),
                              expected_wav_files=None)
        cfg["output"] = {"model": str(s / "baseline_fp32.pt"), "metrics": str(s / "metrics.json"),
                         "results": str(s / "results")}
        cfg["mlflow"]["tracking_uri"] = str(s / "mlruns")
        cfg["training"]["epochs"] = 2
    return cfg


def path(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_DIR / p


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(obj, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- features

def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, f_min: float, f_max: float) -> torch.Tensor:
    """HTK-style triangular filters, (n_mels, n_fft // 2 + 1). Built once, then a plain matmul: ONNX-exportable."""
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2))
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    fb = np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return torch.tensor(fb, dtype=torch.float32)


class LogMel(nn.Module):
    """1 s of 16 kHz audio (N, 16000) -> log-mel (N, 1, n_mels, frames), no padding: 1 + (16000 - 480) / 160 = 98."""

    def __init__(self, sr: int, n_fft: int, win_length: int, hop_length: int, n_mels: int, f_min: float,
                 f_max: float, log_offset: float, **_):
        super().__init__()
        self.n_fft, self.hop, self.win, self.offset = n_fft, hop_length, win_length, log_offset
        self.register_buffer("window", torch.hann_window(win_length))
        self.register_buffer("fb", mel_filterbank(sr, n_fft, n_mels, f_min, f_max))

    def forward(self, audio):
        spec = torch.stft(audio, self.n_fft, self.hop, self.win, self.window, center=False, return_complex=True)
        power = spec.real.pow(2) + spec.imag.pow(2)            # (N, n_fft/2+1, frames)
        return torch.log(self.fb @ power + self.offset).unsqueeze(1)


# ---------------------------------------------------------------- model

class DSBlock(nn.Module):
    """Depthwise 3x3 conv - BN - ReLU - pointwise 1x1 conv - BN - ReLU."""

    def __init__(self, c: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, stride, 1, groups=c, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.pw = nn.Conv2d(c, c, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x):
        x = F.relu(self.bn1(self.dw(x)))
        return F.relu(self.bn2(self.pw(x)))


class DSCNN(nn.Module):
    """DS-CNN-S style keyword spotter on a (1, 40, 98) log-mel input.

    3x3 conv stride 2 (-> 20 x 49), then `blocks` depthwise-separable blocks with `channels` channels, the first with
    stride 2 (-> 10 x 25), global average pooling, linear to the classes. Input normalization (per-band mean/std from
    the training set) is a buffer inside the model, so the exported model takes raw log-mel features.
    """

    def __init__(self, n_classes: int = 12, channels: int = 64, blocks: int = 4, n_mels: int = 40):
        super().__init__()
        self.register_buffer("mean", torch.zeros(1, 1, n_mels, 1))
        self.register_buffer("std", torch.ones(1, 1, n_mels, 1))
        self.conv = nn.Conv2d(1, channels, 3, 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.blocks = nn.Sequential(*[DSBlock(channels, 2 if i == 0 else 1) for i in range(blocks)])
        self.fc = nn.Linear(channels, n_classes)

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = F.relu(self.bn(self.conv(x)))
        x = self.blocks(x)
        return self.fc(x.mean((2, 3)))


def count_macs(model: nn.Module, input_shape=(1, 1, 40, 98)) -> int:
    total = 0

    def hook(m, inp, out):
        nonlocal total
        if isinstance(m, nn.Conv2d):
            total += out.numel() // out.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.Linear):
            total += m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.inference_mode():
        model.eval()(torch.zeros(input_shape))
    for h in hs:
        h.remove()
    return total
