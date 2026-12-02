"""Task 5: combine pruning / distillation (Lab 7) with quantization, one table, accuracy vs latency and size.

PyTorch rows (4 threads, fbgemm), all measured here with the same protocol:
  baseline fp32 | pruned fp32 (Lab 7's global-unstructured and structured picks) | distilled student fp32 |
  dynamic int8 (baseline) | static int8 (baseline) | pruned + static int8 (both picks) |
  distilled + dynamic int8 | distilled + static int8
Static quantization uses the Task 3 calibration set (500 random training images) everywhere.
The ONNX Runtime rows from Task 4 (fp32 and int8 for the baseline and the distilled student) are appended, so the
deployment choice can consider the runtime as well as the model.

Size is torch.save(state_dict) (or the .onnx file); "zlib" is that file compressed, which is the only way the zeros
of an unstructured-pruned model shrink anything.
"""

import matplotlib.pyplot as plt
import pandas as pd

from shared import (RESULTS_DIR, THREADS, calibration_images, dynamic_quantize, fmt, load_baseline, load_data,
                    load_pruned, load_student, measure, predictions, static_quantize, write_csv)
from common import n_nonzero, n_params

if __name__ == "__main__":
    data = load_data()
    calib = calibration_images(data, 500)
    base = load_baseline()
    pruned = load_pruned()
    student = load_student("distilled")
    (g_name, g_model), (s_name, s_model) = pruned["global"], pruned["structured"]

    variants = [  # (name, family, technique, fp32 source, model)
        ("baseline", "fp32", "-", base, base),
        (g_name, "fp32", "pruning", g_model, g_model),
        (s_name, "fp32", "pruning", s_model, s_model),
        ("distilled student", "fp32", "distillation", student, student),
        ("baseline + dynamic int8", "int8", "quantization", base, dynamic_quantize(base)),
        ("baseline + static int8", "int8", "quantization", base, static_quantize(base, calib)),
        (f"{g_name} + static int8", "int8", "pruning + quantization", g_model, static_quantize(g_model, calib)),
        (f"{s_name} + static int8", "int8", "pruning + quantization", s_model, static_quantize(s_model, calib)),
        ("distilled + dynamic int8", "int8", "distillation + quantization", student, dynamic_quantize(student)),
        ("distilled + static int8", "int8", "distillation + quantization", student, static_quantize(student, calib)),
    ]
    ref_base = predictions(base, data.x_test)
    rows = []
    for name, family, technique, src, model in variants:
        r = measure(model, data, ref_base)
        rows.append({"model": name, "runtime": "PyTorch", "family": family, "technique": technique,
                     "params": n_params(src), "nonzero_params": n_nonzero(src), **r})
        print(f"{name:<60} acc {r['test_acc']:.4f}  {r['size_kb']:7.0f} KB  b1 {r['latency_b1_p50_ms']:.3f} ms  "
              f"b256 {r['latency_b256_p50_ms']:.1f} ms", flush=True)

    onnx_csv = RESULTS_DIR / "onnx.csv"
    if onnx_csv.exists():  # Task 4's ONNX Runtime measurements, same thread count and protocol
        for _, o in pd.read_csv(onnx_csv).iterrows():
            src = base if o.model == "baseline" else student
            int8 = "int8" in o.format
            rows.append({"model": f"{o.model}, {o.format}", "runtime": "ONNX Runtime",
                         "family": "int8" if int8 else "fp32",
                         "technique": ("distillation + " if o.model != "baseline" else "") + ("ORT quantization" if int8 else "export"),
                         "params": n_params(src), "nonzero_params": n_nonzero(src),
                         "test_acc": o.ort_test_acc, "size_kb": o.file_kb, "size_zlib_kb": float("nan"),
                         "agreement_with_fp32": float("nan"),
                         "latency_b1_p50_ms": o[f"ort_t{THREADS}_b1_p50_ms"],
                         "latency_b1_p95_ms": o[f"ort_t{THREADS}_b1_p95_ms"],
                         "latency_b256_p50_ms": o[f"ort_t{THREADS}_b256_p50_ms"],
                         "latency_b256_p95_ms": o[f"ort_t{THREADS}_b256_p95_ms"],
                         "throughput_b256": 256e3 / o[f"ort_t{THREADS}_b256_p50_ms"],
                         "latency_b1_p50_ms_1thread": o["ort_t1_b1_p50_ms"]})
    df = pd.DataFrame(rows)
    b = df.iloc[0]
    df["acc_drop_pp"] = (b.test_acc - df.test_acc) * 100
    df["size_ratio"] = b.size_kb / df.size_kb
    df["speedup_b1"] = b.latency_b1_p50_ms / df.latency_b1_p50_ms
    df["speedup_b256"] = b.latency_b256_p50_ms / df.latency_b256_p50_ms
    write_csv(df, "variants.csv")
    print(fmt(df[["model", "runtime", "test_acc", "acc_drop_pp", "size_kb", "size_zlib_kb", "latency_b1_p50_ms",
                  "latency_b256_p50_ms", "speedup_b1", "speedup_b256"]]))

    md = ["| Model | Runtime | Test acc | Δ acc (pp) | Non-zero params | File | File, zlib | Latency b=1 p50 | "
          "Latency b=1 p95 | Throughput b=256 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        z = "-" if pd.isna(r.size_zlib_kb) else f"{r.size_zlib_kb:,.0f} KB"
        md.append(f"| {r.model} | {r.runtime} | {r.test_acc:.2%} | {-r.acc_drop_pp:+.2f} | {r.nonzero_params:,} | "
                  f"{r.size_kb:,.0f} KB | {z} | {r.latency_b1_p50_ms:.3f} ms | {r.latency_b1_p95_ms:.3f} ms | "
                  f"{r.throughput_b256:,.0f} img/s |")
    (RESULTS_DIR / "variants_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    style = {("PyTorch", "fp32"): ("o", "C0"), ("PyTorch", "int8"): ("s", "C3"),
             ("ONNX Runtime", "fp32"): ("^", "C2"), ("ONNX Runtime", "int8"): ("D", "C1")}
    short = lambda n: (n.replace("pruned, ", "").replace("global unstructured", "global").replace("structured", "struct.")  # noqa: E731
                        .replace(" filters", "").replace("distilled student", "distilled").replace("baseline", "base")
                        .replace("ONNX int8 (ORT static, QDQ, reduce_range)", "ORT int8 rr").replace("ONNX int8 (ORT static, QDQ)", "ORT int8").replace("ONNX fp32", "ORT fp32"))
    for ax, col, xlabel, logx in [(axes[0], "latency_b1_p50_ms", "latency, batch 1, p50 (ms)", True),
                                  (axes[1], "size_kb", "file size (KB)", True),
                                  (axes[2], "throughput_b256", "throughput, batch 256 (images/s)", True)]:
        for (rt, fam), (marker, color) in style.items():
            d = df[(df.runtime == rt) & (df.family == fam)]
            ax.scatter(d[col], d.test_acc, marker=marker, color=color, s=45, label=f"{rt}, {fam}", zorder=3)
        for _, r in df.iterrows():
            ax.annotate(short(r.model), (r[col], r.test_acc), textcoords="offset points", xytext=(4, 3), fontsize=6)
        ax.axhline(b.test_acc - 0.01, color="grey", ls=":", lw=1, label="baseline - 1 pp")
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("test accuracy")
        ax.legend(fontsize=7)
    axes[0].set_title(f"Accuracy vs latency ({THREADS} threads)")
    axes[1].set_title("Accuracy vs size on disk")
    axes[2].set_title("Accuracy vs batched throughput")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "variants.png", dpi=130)
