"""Task 2: magnitude pruning of the Task 1 baseline.

Unstructured (torch.nn.utils.prune, L1 = |w| ranking), sparsity targets 0, .25, .5, .75, .9, .95:
  * global    - one |w| threshold across all conv + linear weights (prune.global_unstructured)
  * layer-wise - every layer pruned to the same sparsity (prune.l1_unstructured per layer)
Each pruned model is evaluated straight after pruning (one-shot) and after 3 epochs of fine-tuning with the mask
fixed: prune keeps weight = weight_orig * mask in a forward pre-hook, so masked weights stay exactly zero while the
surviving ones train. prune.remove then makes the zeros permanent.

Structured: in each conv layer remove the 10 / 25 / 50 % of filters with the smallest L2 norm, and the matching input
channels of the next layer (for conv3, the matching 7x7 blocks of fc1's inputs). This builds a genuinely smaller
dense BigCNN, fine-tuned for 3 epochs the same way.

Every run starts from the same baseline weights, and fine-tuning uses the same seed and data order.
"""

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.nn.utils import prune

from common import (CKPT_DIR, RESULTS_DIR, BigCNN, EnergyMeter, cached, evaluate, load_data, macs, n_nonzero,
                    n_params, prunable, save_cached, train, weight_sparsity, write_csv)

SPARSITIES = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
FILTER_FRACTIONS = [0.10, 0.25, 0.50]
FT_EPOCHS = 3
FT_LR = 5e-4  # half the training LR: fine-tuning starts from a trained model


def load_baseline() -> BigCNN:
    model = BigCNN()
    model.load_state_dict(torch.load(CKPT_DIR / "baseline.pt"))
    return model


def layer_sparsity(model) -> dict:
    return {f"sparsity_{n}": float((m.weight == 0).float().mean()) for n, m in model.named_children()}


def unstructured(data, mode: str, s: float) -> dict:
    if (row := cached(f"unstructured_{mode}_{s}", f"unstructured_{mode}_{s}.pt")) is not None:
        return row
    model = load_baseline()
    if s > 0:
        if mode == "global":
            prune.global_unstructured(prunable(model), pruning_method=prune.L1Unstructured, amount=s)
        else:
            for module, name in prunable(model):
                prune.l1_unstructured(module, name, amount=s)
    _, oneshot_acc = evaluate(model, data.x_test, data.y_test)
    with EnergyMeter() as e:
        hist = train(model, data, FT_EPOCHS, lr=FT_LR, name=f"{mode} s={s}")
    if s > 0:
        for module, name in prunable(model):
            prune.remove(module, name)
    torch.save(model.state_dict(), CKPT_DIR / f"unstructured_{mode}_{s}.pt")
    _, test_acc = evaluate(model, data.x_test, data.y_test)
    row = {"method": mode, "target": s, "weight_sparsity": weight_sparsity(model),
            "params": n_params(model), "nonzero_params": n_nonzero(model),
            "dense_macs": macs(model), "nonzero_macs": macs(model, sparse=True),
            "oneshot_test_acc": oneshot_acc, "finetuned_val_acc": hist[-1]["val_acc"], "finetuned_test_acc": test_acc,
            "ft_seconds": e.seconds, "ft_energy_j": e.joules, **layer_sparsity(model)}
    save_cached(f"unstructured_{mode}_{s}", row)
    return row


def filter_prune(model: BigCNN, fraction: float) -> tuple[BigCNN, list[int]]:
    """Keep the (1 - fraction) filters with the largest L2 norm in each conv; slice the next layer to match."""
    convs = [model.conv1, model.conv2, model.conv3]
    keep = []
    for conv in convs:
        c = conv.out_channels
        n_keep = c - int(round(c * fraction))
        norms = conv.weight.detach().flatten(1).norm(dim=1)
        keep.append(norms.topk(n_keep).indices.sort().values)
    small = BigCNN(channels=[len(k) for k in keep], hidden=model.hidden)
    with torch.no_grad():
        prev = torch.arange(1)  # conv1 has one input channel
        for src, dst, k in zip(convs, [small.conv1, small.conv2, small.conv3], keep):
            dst.weight.copy_(src.weight[k][:, prev])
            dst.bias.copy_(src.bias[k])
            prev = k
        w = model.fc1.weight.view(model.hidden, model.channels[2], 7 * 7)[:, keep[2], :]
        small.fc1.weight.copy_(w.reshape(model.hidden, -1))
        small.fc1.bias.copy_(model.fc1.bias)
        small.fc2.load_state_dict(model.fc2.state_dict())
    return small, [len(k) for k in keep]


def structured(data, fraction: float, base_params: int) -> dict:
    if (row := cached(f"structured_{fraction}", f"structured_{fraction}.pt")) is not None:
        return row
    model, channels = filter_prune(load_baseline(), fraction)
    _, oneshot_acc = evaluate(model, data.x_test, data.y_test)
    with EnergyMeter() as e:
        hist = train(model, data, FT_EPOCHS, lr=FT_LR, name=f"structured f={fraction}")
    torch.save({"channels": channels, "state_dict": model.state_dict()}, CKPT_DIR / f"structured_{fraction}.pt")
    _, test_acc = evaluate(model, data.x_test, data.y_test)
    row = {"method": "structured", "target": fraction, "channels": "-".join(map(str, channels)),
            "weight_sparsity": 1 - n_params(model) / base_params,  # fraction of the baseline's weights removed
            "params": n_params(model), "nonzero_params": n_nonzero(model),
            "dense_macs": macs(model), "nonzero_macs": macs(model, sparse=True),
            "oneshot_test_acc": oneshot_acc, "finetuned_val_acc": hist[-1]["val_acc"], "finetuned_test_acc": test_acc,
            "ft_seconds": e.seconds, "ft_energy_j": e.joules}
    save_cached(f"structured_{fraction}", row)
    return row


if __name__ == "__main__":
    data = load_data()
    base = load_baseline()
    _, base_acc = evaluate(base, data.x_test, data.y_test)
    print(f"baseline test_acc {base_acc:.4f}")

    rows = []
    control = unstructured(data, "global", 0.0)  # sparsity 0: 3 more epochs on the dense model, the fair control
    for mode in ["global", "layerwise"]:
        rows.append({**control, "method": mode})
        for s in SPARSITIES[1:]:
            rows.append(unstructured(data, mode, s))
    rows.append({**control, "method": "structured", "channels": "32-64-128"})
    for f in FILTER_FRACTIONS:
        rows.append(structured(data, f, n_params(base)))

    df = pd.DataFrame(rows)
    df.insert(2, "baseline_test_acc", base_acc)
    write_csv(df, "pruning.csv")
    cols = ["method", "target", "weight_sparsity", "nonzero_params", "nonzero_macs", "oneshot_test_acc",
            "finetuned_test_acc"]
    print(df[cols].to_string(index=False, float_format="%.4f"))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axes[0]
    for mode, color in [("global", "C0"), ("layerwise", "C1")]:
        g = df[df.method == mode]
        ax.plot(g.target, g.finetuned_test_acc, "o-", color=color, label=f"{mode}, fine-tuned 3 ep")
        ax.plot(g.target, g.oneshot_test_acc, "x:", color=color, label=f"{mode}, one-shot (no fine-tune)")
    g = df[df.method == "structured"]
    ax.plot(g.weight_sparsity, g.finetuned_test_acc, "s-", color="C2", label="structured filters, fine-tuned")
    ax.axhline(base_acc, color="grey", ls="--", lw=1, label="baseline")
    ax.set_xlabel("fraction of weights removed (zeroed or deleted)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Accuracy vs sparsity")
    ax.set_ylim(max(0.5, df.oneshot_test_acc.min() - 0.02), base_acc + 0.01)
    ax.legend(fontsize=7)

    ax = axes[1]
    ax.plot(g.target, g.finetuned_test_acc, "s-", color="C2", label="fine-tuned 3 ep")
    ax.plot(g.target, g.oneshot_test_acc, "x:", color="C2", label="one-shot")
    ax.axhline(base_acc, color="grey", ls="--", lw=1, label="baseline")
    for _, r in g.iterrows():
        ax.annotate(r.channels, (r.target, r.finetuned_test_acc), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=7)
    ax.set_xlabel("fraction of filters removed per conv layer (L2 norm)")
    ax.set_title("Structured pruning (labels = conv channels kept)")
    ax.legend(fontsize=7)

    ax = axes[2]
    g = df[(df.method == "global") & (df.target > 0)]
    layer_cols = [c for c in df.columns if c.startswith("sparsity_")]
    for c in layer_cols:
        ax.plot(g.target, g[c], "o-", ms=3, label=c.removeprefix("sparsity_"))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("global sparsity target")
    ax.set_ylabel("sparsity reached in the layer")
    ax.set_title("Where global pruning puts the zeros")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "pruning.png", dpi=130)
