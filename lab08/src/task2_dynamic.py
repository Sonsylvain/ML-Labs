"""Task 2: post-training dynamic quantization of the Lab 7 baseline.

torch.ao.quantization.quantize_dynamic on the nn.Linear layers: weights are stored as int8 (per-tensor, symmetric),
activations are quantized on the fly from each batch's observed range and the results are dequantized to fp32. No
calibration data is needed. PyTorch has no dynamic Conv2d kernel, so the three convolutions stay fp32: for BigCNN
that means ~90% of the parameters (fc1) become int8 but only ~12% of the multiply-adds run in int8.

Backend: fbgemm (x86 Intel/AMD); qnnpack would be chosen on ARM. Both models are measured with the same 4-thread
latency protocol as Labs 3 and 7.
"""

import pandas as pd
import torch

from shared import (ENGINE, dynamic_quantize, fmt, load_baseline, load_data, measure, platform_info, predictions,
                    write_csv)

if __name__ == "__main__":
    print(platform_info())
    data = load_data()
    fp32 = load_baseline()
    qd = dynamic_quantize(fp32)
    print(qd)

    ref = predictions(fp32, data.x_test)
    rows = []
    for name, model in [("fp32 baseline", fp32), ("dynamic int8 (Linear layers)", qd)]:
        rows.append({"model": name, "backend": ENGINE if model is qd else "-", **measure(model, data, ref)})
        print(f"{name}: test_acc {rows[-1]['test_acc']:.4f}", flush=True)
    with torch.inference_mode():
        diff = (predictions(qd, data.x_test) - ref).abs()
    df = pd.DataFrame(rows)
    df["logit_max_abs_diff"] = [0.0, float(diff.max())]
    df["size_ratio"] = df.size_kb.iloc[0] / df.size_kb
    df["speedup_b1"] = df.latency_b1_p50_ms.iloc[0] / df.latency_b1_p50_ms
    df["speedup_b256"] = df.latency_b256_p50_ms.iloc[0] / df.latency_b256_p50_ms
    for k, v in platform_info().items():
        df[k] = v
    write_csv(df, "dynamic_quant.csv")
    print(fmt(df.drop(columns=list(platform_info()))))
