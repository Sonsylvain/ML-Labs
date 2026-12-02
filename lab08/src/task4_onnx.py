"""Task 4: export to ONNX, check numerical agreement with PyTorch, measure ONNX Runtime latency.

The fp32 baseline and the fp32 distilled student are exported with torch.onnx.export (opset 17, dynamic batch axis)
and checked with onnx.checker. ONNX Runtime (CPUExecutionProvider) then runs the full test set; the logits must match
PyTorch's within 1e-4 (max absolute difference), and the predicted classes and accuracy are compared too.

Latency uses the same protocol as PyTorch (warm-up, then p50/p95 over 200 runs at batch 1 and 30 at batch 256), with
4 threads (as every other measurement here) and with 1 thread (a single-core edge CPU).

As one extra deployment variant, each exported model is also quantized inside ONNX Runtime
(onnxruntime.quantization.quantize_static, QDQ format, per-channel int8 weights) with the same 500 calibration images
as Task 3: the int8 path the individual project plans to use.
"""

import logging
import os
import time

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

from shared import ART_DIR, THREADS, calibration_images, fmt, latency_ms, load_baseline, load_data, load_student, \
    predictions, write_csv

TOL = 1e-4
RUNS = {1: 200, 256: 30}


def export(model, path) -> None:
    torch.onnx.export(model.eval(), torch.zeros(1, 1, 28, 28), str(path), opset_version=17,
                      input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    onnx.checker.check_model(onnx.load(str(path)))


def session(path, threads: int) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_logits(sess, x: torch.Tensor, batch: int = 1000) -> np.ndarray:
    xs = x.numpy()
    return np.concatenate([sess.run(None, {"image": xs[i:i + batch]})[0] for i in range(0, len(xs), batch)])


def ort_latency(sess, batch: int, runs: int, warmup: int = 10) -> dict:
    x = torch.randn(batch, 1, 28, 28, generator=torch.Generator().manual_seed(0)).numpy()
    for _ in range(warmup):
        sess.run(None, {"image": x})
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"image": x})
        t.append(time.perf_counter() - t0)
    t = np.array(t) * 1e3
    return {"p50_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95))}


class Calib(CalibrationDataReader):
    def __init__(self, x: torch.Tensor, batch: int = 50):
        self.batches = iter([{"image": x[i:i + batch].numpy()} for i in range(0, len(x), batch)])

    def get_next(self):
        return next(self.batches, None)


def latency_cols(prefix: str, fn) -> dict:
    out = {}
    for threads in (THREADS, 1):
        for b, runs in RUNS.items():
            lat = fn(threads, b, runs)
            out[f"{prefix}_t{threads}_b{b}_p50_ms"] = lat["p50_ms"]
            out[f"{prefix}_t{threads}_b{b}_p95_ms"] = lat["p95_ms"]
    return out


def torch_latency(model, threads, b, runs):
    torch.set_num_threads(threads)
    try:
        return latency_ms(model, b, runs)
    finally:
        torch.set_num_threads(THREADS)


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.ERROR)  # ORT quantizer's "consider pre-processing" notice
    print(f"onnx {onnx.__version__}, onnxruntime {ort.__version__}, providers {ort.get_available_providers()}")
    data = load_data()
    calib = calibration_images(data, 500)
    rows = []
    for name, model in [("baseline", load_baseline()), ("distilled student", load_student("distilled"))]:
        tag = name.split()[0]
        path, qpath = ART_DIR / f"{tag}.onnx", ART_DIR / f"{tag}_int8.onnx"
        export(model, path)
        ref = predictions(model, data.x_test).numpy()
        out = ort_logits(session(path, THREADS), data.x_test)
        diff = np.abs(out - ref)
        # dynamic batch axis: also check single images and a batch of 256 against PyTorch
        small = {b: float(np.abs(session(path, THREADS).run(None, {"image": data.x_test[:b].numpy()})[0]
                                  - ref[:b]).max()) for b in (1, 256)}
        y = data.y_test.numpy()
        row = {"model": name, "format": "ONNX fp32", "file_kb": os.path.getsize(path) / 1024,
               "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
               "max_abs_diff_b1": small[1], "max_abs_diff_b256": small[256], "within_1e-4": bool(diff.max() < TOL),
               "argmax_agreement": float((out.argmax(1) == ref.argmax(1)).mean()),
               "torch_test_acc": float((ref.argmax(1) == y).mean()), "ort_test_acc": float((out.argmax(1) == y).mean()),
               **latency_cols("torch", lambda t, b, r: torch_latency(model, t, b, r)),
               **latency_cols("ort", lambda t, b, r: ort_latency(session(path, t), b, r))}
        rows.append(row)
        print(f"[{name}] ONNX max|diff| {row['max_abs_diff']:.2e} (within 1e-4: {row['within_1e-4']}), "
              f"acc torch {row['torch_test_acc']:.4f} / ort {row['ort_test_acc']:.4f}, "
              f"b1 torch {row[f'torch_t{THREADS}_b1_p50_ms']:.3f} ms / ort {row[f'ort_t{THREADS}_b1_p50_ms']:.3f} ms",
              flush=True)

        # ORT int8, twice: default 8-bit weights, and reduce_range (7-bit weights). On x86 CPUs with AVX2 but no
        # AVX-512 VNNI (this one), ORT's u8 x s8 kernels add pairs of products in 16-bit registers, which can
        # saturate with full-range 8-bit operands; ORT's documentation recommends reduce_range there. PyTorch's
        # fbgemm qconfig avoids the same problem by using 7-bit activations.
        for reduce_range, qp, label in [(False, qpath, "ONNX int8 (ORT static, QDQ)"),
                                        (True, ART_DIR / f"{tag}_int8_rr.onnx", "ONNX int8 (ORT static, QDQ, reduce_range)")]:
            quantize_static(str(path), str(qp), Calib(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                            reduce_range=reduce_range, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
            qout = ort_logits(session(qp, THREADS), data.x_test)
            rows.append({"model": name, "format": label, "file_kb": os.path.getsize(qp) / 1024,
                         "max_abs_diff": float(np.abs(qout - ref).max()),
                         "mean_abs_diff": float(np.abs(qout - ref).mean()),
                         "argmax_agreement": float((qout.argmax(1) == ref.argmax(1)).mean()),
                         "torch_test_acc": row["torch_test_acc"], "ort_test_acc": float((qout.argmax(1) == y).mean()),
                         **latency_cols("ort", lambda t, b, r: ort_latency(session(qp, t), b, r))})
            print(f"[{name}] {label}: acc {rows[-1]['ort_test_acc']:.4f}, {rows[-1]['file_kb']:.0f} KB, "
                  f"b1 {rows[-1][f'ort_t{THREADS}_b1_p50_ms']:.3f} ms", flush=True)
    df = pd.DataFrame(rows)
    write_csv(df, "onnx.csv")
    print(fmt(df))
