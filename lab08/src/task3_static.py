"""Task 3: post-training static quantization of the Lab 7 baseline, calibrated on 500 random training images.

Static quantization fixes every activation's int8 scale and zero-point ahead of time, from the ranges observed while
calibration images flow through the model (FX graph mode, fbgemm default qconfig: histogram observers for
activations, per-channel int8 weights). Convolutions and linear layers then both run as int8 kernels.

Why the calibration set must look like real data is tested directly. The same model is calibrated four ways and
evaluated on the real test set:
  * real-500      500 random training images (the manual's setting, used in Tasks 4-5)
  * real-50       50 random training images: is 500 more than needed?
  * one-class-500 500 training images of a single class (trouser): real pixels, unrepresentative content
  * noise-500     500 images of N(0, 1) noise in normalized pixel space: wrong distribution entirely
For each variant the int8 range of the network input and of the conv3 output is recorded, so the accuracy loss can
be traced to badly chosen ranges.
"""

import pandas as pd
import torch

from shared import (ENGINE, SEED, calibration_images, fmt, load_baseline, load_data, measure, predictions,
                    static_quantize, write_csv)

TROUSER = 1


def activation_qrange() -> tuple[int, int]:
    """Integer range of the activation observer. fbgemm's default uses reduce_range: 7-bit codes 0..127 instead of
    0..255, so that u8 x s8 products summed in pairs cannot overflow the 16-bit intermediates of AVX2 int8 kernels."""
    from torch.ao.quantization import get_default_qconfig_mapping
    obs = get_default_qconfig_mapping(ENGINE).global_qconfig.activation()
    return obs.quant_min, obs.quant_max


def quant_ranges(qmodel) -> dict:
    """Representable float range [scale*(qmin-zp), scale*(qmax-zp)] of the input quantizer and of conv3's output."""
    qmin, qmax = activation_qrange()
    out = {}
    bufs = dict(qmodel.named_buffers())
    for name, buf in bufs.items():
        if name.endswith("_scale_0") and "input" in name:
            zp = int(bufs[name.replace("_scale_", "_zero_point_")])
            out["input_range"] = f"[{float(buf) * (qmin - zp):.2f}, {float(buf) * (qmax - zp):.2f}]"
            out["input_step"] = float(buf)
    for name, mod in qmodel.named_modules():
        if name == "conv3":
            out["conv3_out_range"] = f"[{float(mod.scale) * (qmin - int(mod.zero_point)):.2f}, "                                      f"{float(mod.scale) * (qmax - int(mod.zero_point)):.2f}]"
            out["conv3_out_step"] = float(mod.scale)
    return out


if __name__ == "__main__":
    data = load_data()
    fp32 = load_baseline()
    ref = predictions(fp32, data.x_test)
    x = data.x_train
    gen = torch.Generator().manual_seed(SEED)
    trouser = x[data.y_train == TROUSER]
    calib_sets = {
        "real-500": calibration_images(data, 500),
        "real-50": calibration_images(data, 50),
        "one-class-500 (trouser)": trouser[torch.randperm(len(trouser), generator=gen)[:500]],
        "noise-500": torch.randn(500, 1, 28, 28, generator=gen),
    }
    print(f"test-set pixel range (normalized): [{float(data.x_test.min()):.2f}, {float(data.x_test.max()):.2f}], "
          f"activation codes {activation_qrange()}")

    rows = [{"model": "fp32 baseline", "calibration": "-", **measure(fp32, data, ref)}]
    for name, calib in calib_sets.items():
        q = static_quantize(fp32, calib)
        rows.append({"model": "static int8", "calibration": name, "backend": ENGINE, **quant_ranges(q),
                     **measure(q, data, ref)})
        print(f"[{name}] test_acc {rows[-1]['test_acc']:.4f}  agreement {rows[-1]['agreement_with_fp32']:.4f}  "
              f"input {rows[-1].get('input_range')}  conv3 {rows[-1].get('conv3_out_range')}", flush=True)
    df = pd.DataFrame(rows)
    df["drop_pp"] = (df.test_acc.iloc[0] - df.test_acc) * 100
    df["speedup_b1"] = df.latency_b1_p50_ms.iloc[0] / df.latency_b1_p50_ms
    df["speedup_b256"] = df.latency_b256_p50_ms.iloc[0] / df.latency_b256_p50_ms
    write_csv(df, "static_quant.csv")
    print(fmt(df))
