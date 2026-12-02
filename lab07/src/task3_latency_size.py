"""Task 3: latency and on-disk size of the pruned models, dense vs sparse.

Latency (4 threads, Lab 3 protocol, batch 1: 200 runs, batch 256: 30 runs, p50):
  * dense kernels  - the pruned model run as is: PyTorch's dense conv (oneDNN) and GEMM, zeros multiplied like any value
  * CSR kernels    - the same weights in torch sparse CSR format, executed with torch.sparse.mm
                     (conv = im2col via F.unfold, then sparse x dense matmul). Output checked against the dense model.
  * structured     - the physically smaller dense network from Task 2
Size: dense torch.save, torch CSR (int64 indices), compact CSR (fp32 values, int16 cols, int32 row ptrs),
dense file zlib-compressed.
"""

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from common import (CKPT_DIR, RESULTS_DIR, BigCNN, csr_compact_size, csr_torch_size, dense_size, dense_zlib_size,
                    latency_ms, macs, n_nonzero, weight_sparsity, write_csv)
from task2_pruning import FILTER_FRACTIONS, SPARSITIES

RUNS = {1: 200, 256: 30}


class SparseConv2d(nn.Module):
    """3x3, stride 1, padding 1 conv as CSR(weight) @ im2col(x)."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.w = conv.weight.detach().flatten(1).to_sparse_csr()
        self.b = conv.bias.detach()
        self.cout = conv.out_channels

    def forward(self, x):
        n, _, h, w = x.shape
        cols = F.unfold(x, 3, padding=1)                       # (N, Cin*9, H*W)
        cols = cols.permute(1, 0, 2).reshape(cols.shape[1], -1)  # (Cin*9, N*H*W)
        out = torch.sparse.mm(self.w, cols)                     # (Cout, N*H*W)
        out = out.view(self.cout, n, h, w).permute(1, 0, 2, 3)
        return out + self.b.view(1, -1, 1, 1)


class SparseLinear(nn.Module):
    def __init__(self, fc: nn.Linear):
        super().__init__()
        self.w = fc.weight.detach().to_sparse_csr()
        self.b = fc.bias.detach()

    def forward(self, x):
        return torch.sparse.mm(self.w, x.t().contiguous()).t() + self.b


class SparseBigCNN(nn.Module):
    def __init__(self, dense: BigCNN):
        super().__init__()
        self.conv1, self.conv2, self.conv3 = (SparseConv2d(c) for c in (dense.conv1, dense.conv2, dense.conv3))
        self.fc1, self.fc2 = SparseLinear(dense.fc1), SparseLinear(dense.fc2)

    forward = BigCNN.forward


def load_unstructured(mode: str, s: float) -> BigCNN:
    if s == 0:
        mode = "global"  # Task 2 trains the sparsity-0 control once and saves it under "global"
    m = BigCNN()
    m.load_state_dict(torch.load(CKPT_DIR / f"unstructured_{mode}_{s}.pt"))
    return m.eval()


def load_structured(f: float) -> BigCNN:
    ck = torch.load(CKPT_DIR / f"structured_{f}.pt")
    m = BigCNN(channels=ck["channels"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def sizes(model) -> dict:
    return {"size_dense_kb": dense_size(model) / 1024, "size_csr_torch_kb": csr_torch_size(model) / 1024,
            "size_csr_compact_kb": csr_compact_size(model) / 1024, "size_dense_zlib_kb": dense_zlib_size(model) / 1024}


def latencies(model, prefix: str) -> dict:
    out = {}
    for b, runs in RUNS.items():
        lat = latency_ms(model, b, runs)
        out[f"{prefix}_b{b}_p50_ms"] = lat["p50_ms"]
        out[f"{prefix}_b{b}_p95_ms"] = lat["p95_ms"]
    return out


if __name__ == "__main__":
    rows = []
    x = torch.randn(8, 1, 28, 28, generator=torch.Generator().manual_seed(1))
    for mode in ["global", "layerwise"]:
        for s in SPARSITIES:
            model = load_unstructured(mode, s)
            sparse = SparseBigCNN(model)
            with torch.inference_mode():
                err = (model(x) - sparse(x)).abs().max().item()
            row = {"method": mode, "target": s, "weight_sparsity": weight_sparsity(model),
                   "nonzero_params": n_nonzero(model), "dense_macs": macs(model), "nonzero_macs": macs(model, True),
                   "csr_vs_dense_max_abs_diff": err, **sizes(model), **latencies(model, "dense"),
                   **latencies(sparse, "csr")}
            rows.append(row)
            print(f"{mode:<9} s={s:<4}  dense b1 {row['dense_b1_p50_ms']:.3f} ms  csr b1 {row['csr_b1_p50_ms']:.3f} ms  "
                  f"dense b256 {row['dense_b256_p50_ms']:.1f} ms  csr b256 {row['csr_b256_p50_ms']:.1f} ms  "
                  f"dense {row['size_dense_kb']:.0f} KB  csr {row['size_csr_compact_kb']:.0f} KB  (|diff| {err:.1e})",
                  flush=True)
    base_params = rows[0]["nonzero_params"]
    for f in [0.0] + FILTER_FRACTIONS:
        model = load_unstructured("global", 0.0) if f == 0 else load_structured(f)
        row = {"method": "structured", "target": f, "weight_sparsity": 1 - n_nonzero(model) / base_params,
               "nonzero_params": n_nonzero(model), "dense_macs": macs(model), "nonzero_macs": macs(model, True),
               **sizes(model), **latencies(model, "dense")}
        rows.append(row)
        print(f"structured f={f:<4}  dense b1 {row['dense_b1_p50_ms']:.3f} ms  b256 {row['dense_b256_p50_ms']:.1f} ms  "
              f"size {row['size_dense_kb']:.0f} KB", flush=True)

    df = pd.DataFrame(rows)
    write_csv(df, "latency_size.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    g, st = df[df.method == "global"], df[df.method == "structured"]
    for ax, b in zip(axes[:2], RUNS):
        ax.plot(g.weight_sparsity, g[f"dense_b{b}_p50_ms"], "o-", label="unstructured, dense kernels")
        ax.plot(g.weight_sparsity, g[f"csr_b{b}_p50_ms"], "x--", label="unstructured, CSR sparse kernels")
        ax.plot(st.weight_sparsity, st[f"dense_b{b}_p50_ms"], "s-", label="structured (smaller dense net)")
        ax.set_xlabel("fraction of weights removed")
        ax.set_ylabel("p50 latency (ms)")
        ax.set_yscale("log")
        ax.set_title(f"Latency, batch {b} (global pruning)")
        ax.legend(fontsize=7)
    ax = axes[2]
    for col, label in [("size_dense_kb", "dense fp32 (torch.save)"), ("size_csr_torch_kb", "torch CSR (int64 idx)"),
                       ("size_csr_compact_kb", "compact CSR (int16 idx)"), ("size_dense_zlib_kb", "dense + zlib")]:
        ax.plot(g.weight_sparsity, g[col], "o-", ms=4, label=label)
    ax.plot(st.weight_sparsity, st.size_dense_kb, "s-", label="structured, dense fp32")
    ax.set_xlabel("fraction of weights removed")
    ax.set_ylabel("file size (KB)")
    ax.set_title("On-disk size (global pruning)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "latency_size.png", dpi=130)
