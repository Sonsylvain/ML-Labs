"""Task 1: quantize weight tensors by hand at 8, 4 and 2 bits, per-tensor vs per-channel.

Symmetric quantization with zero-point 0, b bits: qmax = 2^(b-1) - 1 (127, 7, 1),
    scale = max|W| / qmax,   q = clamp(round(W / scale), -qmax, qmax),   W_hat = q * scale.
Per-tensor uses one max|W| for the whole tensor; per-channel uses one per output channel (row of a Linear weight,
filter of a Conv weight). The symmetric range drops the most negative code (-128 at 8 bits), and at 2 bits it leaves
only three levels {-scale, 0, +scale}.

Measured for every weight tensor of the Lab 7 baseline: MSE, SQNR (signal-to-quantization-noise ratio, dB), max
absolute error, share of weights rounded to 0, and the storage the codes plus fp32 scales would take. To see what the
error means for the model, every weight is then replaced by its dequantized value (activations stay fp32) and the
test accuracy is measured.
"""

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

from shared import RESULTS_DIR, evaluate, fmt, load_baseline, load_data, write_csv

BITS = [8, 4, 2]
GRANULARITY = ["per-tensor", "per-channel"]
FOCUS = "fc1.weight"  # 90% of the parameters, the tensor shown in the plots


def quantize(w: torch.Tensor, bits: int, per_channel: bool) -> tuple[torch.Tensor, torch.Tensor]:
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        amax = w.abs().flatten(1).amax(1).view(-1, *[1] * (w.dim() - 1))
    else:
        amax = w.abs().max()
    scale = amax / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int8)
    return q, scale


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale


def error_row(name: str, w: torch.Tensor, bits: int, gran: str) -> dict:
    q, scale = quantize(w, bits, gran == "per-channel")
    err = dequantize(q, scale) - w
    mse = float(err.pow(2).mean())
    return {"tensor": name, "shape": "x".join(map(str, w.shape)), "numel": w.numel(), "bits": bits,
            "granularity": gran, "n_scales": scale.numel(), "mse": mse,
            "sqnr_db": float(10 * torch.log10(w.pow(2).mean() / mse)),
            "max_abs_err": float(err.abs().max()), "max_abs_w": float(w.abs().max()),
            "share_zero": float((q == 0).float().mean()), "levels_used": int(q.unique().numel()),
            "storage_bytes": w.numel() * bits / 8 + scale.numel() * 4, "fp32_bytes": w.numel() * 4}


@torch.no_grad()
def fake_quant_model(model: nn.Module, bits: int, per_channel: bool) -> nn.Module:
    m = type(model)()
    m.load_state_dict(model.state_dict())
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            mod.weight.copy_(dequantize(*quantize(mod.weight, bits, per_channel)))
    return m.eval()


if __name__ == "__main__":
    model = load_baseline()
    weights = {n: p.detach() for n, p in model.named_parameters() if n.endswith("weight")}
    df = pd.DataFrame([error_row(n, w, b, g) for n, w in weights.items() for b in BITS for g in GRANULARITY])
    write_csv(df, "manual_quant.csv")
    print(fmt(df[["tensor", "bits", "granularity", "mse", "sqnr_db", "max_abs_err", "share_zero", "levels_used"]]))

    # the int8 round trip the manual describes, shown on a few values of the focus tensor
    w = weights[FOCUS]
    q, scale = quantize(w, 8, per_channel=False)
    print(f"\n{FOCUS}: scale = max|W|/127 = {float(w.abs().max()):.5f}/127 = {float(scale):.3e}")
    print(pd.DataFrame({"w": w.flatten()[:6], "q = round(w/scale)": q.flatten()[:6],
                        "w_hat = q*scale": dequantize(q, scale).flatten()[:6]}).to_string(index=False))

    data = load_data()
    _, fp32_acc = evaluate(model, data.x_test, data.y_test)
    acc = [{"bits": 32, "granularity": "fp32", "test_acc": fp32_acc}]
    for b in BITS:
        for g in GRANULARITY:
            _, a = evaluate(fake_quant_model(model, b, g == "per-channel"), data.x_test, data.y_test)
            acc.append({"bits": b, "granularity": g, "test_acc": a})
    acc = pd.DataFrame(acc)
    acc["drop_pp"] = (fp32_acc - acc.test_acc) * 100
    write_csv(acc, "manual_quant_accuracy.csv")
    print("\nall conv/linear weights quantized, activations fp32:\n" + fmt(acc))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    ax = axes[0, 0]
    for i, name in enumerate(weights):
        for g, ls in [("per-tensor", "-"), ("per-channel", "--")]:
            d = df[(df.tensor == name) & (df.granularity == g)]
            ax.plot(d.bits, d.sqnr_db, ls, marker="o", color=f"C{i}", label=f"{name}, {g}")
    ax.set_xticks(BITS)
    ax.set_xlabel("bits")
    ax.set_ylabel("SQNR (dB, higher = less error)")
    ax.set_title("Quantization error per weight tensor (solid per-tensor, dashed per-channel)")
    ax.legend(fontsize=6, ncol=2)

    ax = axes[0, 1]
    flat = w.flatten()
    ax.hist(flat, bins=200, color="grey", alpha=0.7, log=True)
    for b, color in [(4, "C1"), (2, "C3")]:
        q, s = quantize(w, b, per_channel=False)
        for lvl in torch.arange(-(2 ** (b - 1) - 1), 2 ** (b - 1)):
            ax.axvline(float(lvl * s), color=color, lw=0.8, ls="-" if b == 4 else "--")
    ax.plot([], [], color="C1", label="4-bit levels (per-tensor)")
    ax.plot([], [], color="C3", ls="--", label="2-bit levels (per-tensor)")
    ax.set_xlabel(f"{FOCUS} value")
    ax.set_ylabel("count (log)")
    ax.set_title(f"{FOCUS}: weights vs quantization grid")
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    for name, color in [("conv1.weight", "C0"), ("conv2.weight", "C1"), (FOCUS, "C3")]:
        ch = weights[name].abs().flatten(1).amax(1).sort(descending=True).values
        ax.plot(torch.linspace(0, 1, len(ch)), ch / ch.max(), color=color, label=f"{name} ({len(ch)} channels)")
    ax.set_xlabel("output channels, sorted (fraction)")
    ax.set_ylabel("channel max|w| / tensor max|w|")
    ax.set_title("Why per-channel helps: most channels use a fraction of the tensor's range")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    x = range(len(BITS))
    for k, (g, color) in enumerate([("per-tensor", "C0"), ("per-channel", "C1")]):
        d = acc[acc.granularity == g]
        bars = ax.bar([i + (k - 0.5) * 0.38 for i in x], d.test_acc, 0.38, color=color, label=g)
        ax.bar_label(bars, [f"{v:.1%}" for v in d.test_acc], fontsize=7)
    ax.axhline(fp32_acc, color="grey", ls="--", label=f"fp32 {fp32_acc:.2%}")
    ax.set_xticks(list(x), [f"{b}-bit" for b in BITS])
    ax.set_ylabel("test accuracy")
    ax.set_title("Whole model, all weights quantized (activations fp32)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "manual_quant.png", dpi=130)
