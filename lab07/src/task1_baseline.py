"""Task 1: train the oversized baseline CNN (~1M parameters) and record accuracy, parameters, size, latency.

The trained model is the teacher for Task 4 and the starting point for every pruning run in Task 2.
"""

import pandas as pd
import torch

from common import (CKPT_DIR, EPOCHS, RESULTS_DIR, BigCNN, EnergyMeter, dense_size, evaluate, latency_ms, load_data, macs,
                    n_params, set_seeds, train, write_csv)

if __name__ == "__main__" and (RESULTS_DIR / "baseline.csv").exists() and (CKPT_DIR / "baseline.pt").exists():
    print("baseline already trained (results/baseline.csv, checkpoints/baseline.pt); delete them to retrain")
elif __name__ == "__main__":
    data = load_data()
    set_seeds()
    model = BigCNN()
    print(f"BigCNN: {n_params(model):,} parameters, {macs(model):,} MACs per image")
    with EnergyMeter() as e:
        history = train(model, data, EPOCHS, name="baseline")
    torch.save(model.state_dict(), CKPT_DIR / "baseline.pt")

    test_loss, test_acc = evaluate(model, data.x_test, data.y_test)
    lat1, lat256 = latency_ms(model, 1, 200), latency_ms(model, 256, 30)
    layers = pd.DataFrame([{"layer": n, "params": p.numel(), "share": p.numel() / n_params(model)}
                           for n, p in model.named_parameters()])
    row = {"model": "BigCNN baseline", "params": n_params(model), "macs": macs(model),
           "size_bytes": dense_size(model), "size_mb": dense_size(model) / 2**20,
           "test_loss": test_loss, "test_acc": test_acc,
           "latency_b1_p50_ms": lat1["p50_ms"], "latency_b1_p95_ms": lat1["p95_ms"],
           "latency_b256_p50_ms": lat256["p50_ms"], "throughput_b256": 256 / lat256["p50_ms"] * 1e3,
           "train_seconds": e.seconds, "train_energy_j": e.joules}
    write_csv(pd.DataFrame([row]), "baseline.csv")
    write_csv(pd.DataFrame(history), "baseline_history.csv")
    write_csv(layers, "baseline_layers.csv")
    print(pd.Series(row).to_string())
    print(layers.to_string(index=False))
