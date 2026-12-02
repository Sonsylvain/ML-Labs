# Lab 8 — Quantization and export

The Lab 7 models are taken to deployment format: hand-written quantization at 8, 4 and 2 bits; PyTorch dynamic and
static int8; ONNX export checked against PyTorch and run in ONNX Runtime; then pruning and distillation combined
with quantization into one deployment table. Task 6 is the individual-project milestone: a keyword-spotting data
pipeline, a trained baseline and `project/metrics.json`.

Environment: Python 3.11, PyTorch 2.3.1 (CPU), onnx 1.16.1, onnxruntime 1.18.0, Windows 11. CPU: Intel x86-64
(family 6, model 142), 4 cores, AVX2 but **no AVX-512 / VNNI**, which matters for int8 (Tasks 3–4). Quantization
backend **fbgemm** (Intel/AMD); `src/shared.py` would pick qnnpack on ARM. 4 threads unless stated.

```bash
python lab08/src/run_all.py      # Tasks 1-5, ~15 min; needs Lab 7's checkpoints (lab07/checkpoints/)
python project/src/run_all.py    # Task 6: download (2.3 GB, once), validate, featurize, train (~55 min)
```

| File | Content |
|---|---|
| `src/shared.py` | loads the Lab 7 models and data, quantization helpers (dynamic, FX static), size/latency measurement |
| `src/task1_manual_quant.py` … `src/task5_variants.py` | one script per task |
| `results/` | CSV + PNG per task, `variants_table.md`, `run_output.txt` |
| `../project/` | Task 6: `config.yaml`, `data_card.md`, `src/`, `models/baseline_fp32.pt`, `metrics.json`, `results/` |

Latency protocol as in Labs 3 and 7: p50/p95 over 200 runs at batch 1 and 30 at batch 256 on a fixed batch.
Absolute times on this laptop drift between scripts (the fp32 baseline measured 1.1–1.5 ms at batch 1 in different
tasks today and 1.8 ms in Lab 7). Compare models within one table, not across tables.

## 1. Quantizing a weight tensor by hand

Symmetric quantization with zero-point 0 and b bits, as the manual specifies:

    qmax = 2^(b-1) − 1  (127, 7, 1)      scale = max|W| / qmax      q = clamp(round(W / scale), −qmax, qmax)      Ŵ = q · scale

*Per-tensor* uses one scale for the whole tensor. *Per-channel* uses one scale per output channel (filter or row).
Every weight tensor of the Lab 7 baseline was quantized this way. `fc1.weight` (903,168 values, 90 % of the model)
is the main example. Its round trip at 8 bits:

| w | q = round(w / 3.428e-3) | ŵ = q · scale |
|---|---|---|
| −0.017490 | −5 | −0.017142 |
| 0.036371 | 11 | 0.037712 |
| −0.077057 | −22 | −0.075424 |

![manual quantization](results/manual_quant.png)

**Error, as SQNR in dB** (signal-to-quantization-noise ratio, 10·log10(mean W² / MSE); higher is better). Full table,
with MSE and max error, in `results/manual_quant.csv`.

| Tensor (values) | 8-bit tensor / channel | 4-bit tensor / channel | 2-bit tensor / channel |
|---|---|---|---|
| conv1 (288) | 45.9 / 49.1 | 20.6 / 24.0 | 3.1 / 6.5 |
| conv2 (18,432) | 35.8 / 41.7 | 10.6 / 16.5 | 0.1 / 1.6 |
| conv3 (73,728) | 37.7 / 41.5 | 12.5 / 16.4 | 0.2 / 1.3 |
| fc1 (903,168) | 32.9 / 37.7 | 9.1 / 12.6 | 0.1 / 0.4 |
| fc2 (1,440) | 39.7 / 42.2 | 14.5 / 16.9 | 1.0 / 2.2 |

| fc1, per-tensor | MSE | Max abs error | Weights rounded to 0 | Storage (codes + scales) |
|---|---|---|---|---|
| fp32 | – | – | – | 3,613 KB |
| 8-bit | 9.8e-7 | 0.0017 | 6.9 % | 903 KB |
| 4-bit | 2.3e-4 | 0.031 | 68 % | 452 KB |
| 2-bit | 1.9e-3 | 0.218 | **99.9 %** | 226 KB |

**Whole model** (every conv and linear weight replaced by Ŵ; activations stay fp32):

| | fp32 | 8-bit | 4-bit | 2-bit |
|---|---|---|---|---|
| per-tensor | 92.46 % | 92.38 % | 91.52 % (−0.94) | **10.12 %** (chance) |
| per-channel | 92.46 % | 92.50 % | 91.88 % (−0.58) | 20.75 % |

- **Each bit removed costs about 6 dB.** Going from 8 to 4 bits, fc1's SQNR falls 23.8 dB, close to the 6.02 dB per
  bit expected for uniform quantization.
- **8 bits is free.** The quantization error (max 0.0017 on weights up to 0.44) is far below anything that changes a
  prediction.
- **4 bits costs under one point.** Per-channel scaling removes 40 % of that loss.
- **2 bits collapses.** With zero-point 0, a 2-bit symmetric code has only three levels {−s, 0, +s}, and s is set by
  the single largest weight. 99.9 % of `fc1` rounds to 0, so the layer is effectively deleted.
- **Why per-channel always helps** (bottom-left panel): most channels use only a fraction of the tensor's range.
  In `fc1`, about 35 % of the 144 rows have max|w| below 5 % of the tensor maximum, most likely hidden units that
  stopped activating (dead ReLUs) and whose weights then barely moved from their small initial values. Per-tensor scaling spends almost no code values on them (68 % of `fc1` becomes
  0 at 4 bits, against 30 % per-channel). Per-channel gives each row its own step size, for the price of 144 extra
  scales (576 bytes).
- **Small layers suffer most.** `conv2` gains 5.9 dB from per-channel at 8 bits: its 64 filters have very different
  magnitudes.

## 2. Post-training dynamic quantization

`torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`, backend **fbgemm** (recorded in
`results/dynamic_quant.csv` with the CPU name). Weights are stored as int8. Activations are quantized on the fly from
each batch's range and dequantized after every layer. No calibration data is needed.

| | Test acc | Agrees with fp32 | File | Latency b=1 p50 | Throughput b=256 |
|---|---|---|---|---|---|
| fp32 baseline | 92.46 % | – | 3,899 KB | 1.26 ms | 2,464 img/s |
| dynamic int8 | **92.50 %** | 99.83 % | **1,250 KB (3.1×)** | 1.53 ms | 2,399 img/s |

The numbers are from the Task 5 run. Task 2's own run gave the same picture with more noise (b=1 3.3 ms, p95
19.6 ms during a background spike).

- **Size is cut 3.1× with no accuracy cost.**
- **No speed gain.** PyTorch has no dynamic Conv2d kernel, so only `fc1` and `fc2` became int8: 90 % of the weights
  but only 11 % of the multiply-adds. The convolutions, which do 89 % of the work, still run in fp32.
- **The int8 layers add overhead.** For every batch they must find the activation range, quantize, and dequantize the
  output. At batch 1 this overhead exceeds the saving.
- **Where dynamic quantization pays off:** models whose cost is in Linear/LSTM layers with large weight matrices
  (transformers, RNNs), where loading weights from memory dominates. For a CNN it is a size optimization.

## 3. Post-training static quantization

FX graph mode is used (`prepare_fx` → calibration → `convert_fx`), so Lab 7's model classes need no
QuantStub/DeQuantStub edits:
- conv+ReLU and linear+ReLU are fused;
- calibration runs **500 random training images** (seeded) through observers;
- every activation then gets a fixed scale and zero-point, and convolutions *and* linear layers run as int8 kernels.

fbgemm's default qconfig:
- weights: int8, per-channel, symmetric;
- activations: uint8, per-tensor, histogram observer, with **`reduce_range`**: only 7-bit codes 0–127.
  `reduce_range` exists because the AVX2 int8 instruction (`vpmaddubsw`) adds pairs of u8×s8 products in 16-bit
  registers, which can saturate with full-range operands on CPUs without VNNI, such as this one.

| Calibration set | Test acc | Agrees with fp32 | Input range (step) | conv3 output range (step) |
|---|---|---|---|---|
| fp32 baseline | 92.46 % | – | – | – |
| **real-500** (500 random train images) | **92.61 %** | 99.23 % | [−0.80, 2.03] (0.022) | [0, 5.56] (0.044) |
| real-50 | 92.53 % | 99.31 % | [−0.80, 2.03] (0.022) | [0, 5.47] (0.043) |
| one-class-500 (trousers only) | 92.46 % | 99.34 % | [−0.80, 2.03] (0.022) | [0, 6.16] (0.048) |
| noise-500 (N(0,1) images) | 92.51 % | 99.47 % | **[−4.03, 4.10] (0.064)** | [0, 4.82] (0.038) |

| real-500 model | File | Latency b=1 p50 | Throughput b=256 |
|---|---|---|---|
| fp32 | 3,899 KB | 1.09 ms | 2,396 img/s |
| static int8 | **991 KB (3.9×)** | 1.83 ms (0.6×) | **5,688 img/s (2.4×)** |

- **Static int8 is the first variant that is faster.** It is 2.4× faster at batch 256, 3.9× smaller, and has no
  accuracy loss (+0.15 points, within noise).
- **Batch 1 is slower.** For one 28×28 image the fixed cost of quantizing the input, converting layouts between int8
  ops and dequantizing the logits outweighs the arithmetic saved.

**Why the calibration subset must represent real data.** Calibration is the only time the quantized model sees data
before deployment. The ranges observed there become fixed, and every real activation is then forced into them:
- **Ranges too narrow** (calibration data less extreme than real data): real activations outside the range are
  *clipped* to the largest code. The error is large and lands on exactly the strongest features.
- **Ranges too wide** (outliers, noise, wrong preprocessing): the step size grows, so real values are rounded more
  coarsely and the available codes are wasted on values that never occur.
- **Wrong normalization or preprocessing** shifts every range at once. Calibrating on raw 0–255 pixels instead of
  normalized ones is a classic example.

The table shows both mechanisms. Noise calibration set the input range to [−4.03, 4.10]. Real normalized images span
only [−0.81, 2.02], so the step is 2.9× coarser and real pixels use just 44 of the 128 codes. Trouser-only
calibration widened conv3's range by 11 %, while 50 images reproduced the 500-image ranges almost exactly.

**On this model none of this cost accuracy** (all four within 0.15 points). Fashion-MNIST classification does not
need fine gray levels: 44 levels per pixel are still plenty. The histogram observer also discards outliers instead of
taking the raw min/max. This is a property of an easy, robust task, not a licence to calibrate on anything. The
mismatch is real and visible in the ranges. For models with sharper activation distributions, or for audio, where
the input level depends on the microphone (the project), it turns into accuracy loss. A representative calibration
set is cheap insurance: here 50 images were enough.

## 4. ONNX export and ONNX Runtime

The baseline and the distilled student (fp32) are exported with `torch.onnx.export` (opset 17, dynamic batch axis)
and pass `onnx.checker`. They are then run in ONNX Runtime 1.18 (`CPUExecutionProvider`) on the full test set and
compared with PyTorch:

| Model | max abs diff of logits (10k images) | at batch 1 / 256 | Within 1e-4 | Same class | Acc, PyTorch → ORT |
|---|---|---|---|---|---|
| baseline | **1.1e-5** | 4.8e-6 / 1.1e-5 | ✅ | 100 % | 92.46 % → 92.46 % |
| distilled student | **1.1e-5** | 1.9e-6 / 5.7e-6 | ✅ | 100 % | 90.83 % → 90.83 % |

The residual difference is fp32 rounding from a different order of operations (ORT fuses conv+ReLU and uses its own
GEMM). It is 10× below the tolerance, and no prediction changes.

| Latency p50 | PyTorch b=1 | **ORT b=1** | PyTorch b=256 | **ORT b=256** |
|---|---|---|---|---|
| baseline, 4 threads | 1.46 ms | **0.25 ms (5.9×)** | 105 ms | **37.7 ms (2.8×)** |
| baseline, 1 thread | 2.05 ms | **0.56 ms** | 225 ms | 73.8 ms |
| student, 4 threads | 0.63 ms | **0.076 ms (8.3×)** | 38.3 ms | **7.3 ms (5.2×)** |
| student, 1 thread | 0.78 ms | **0.11 ms** | 83.3 ms | 12.5 ms |

**Exporting is the biggest speed-up in this lab.** The model is the same, but ONNX Runtime is 6–8× faster at batch 1
and 3–5× faster at batch 256:
- **Less overhead.** It runs a pre-optimized static graph (constant folding, operator fusion, memory planned once)
  without PyTorch's per-operator Python and dispatcher overhead, which is most of a 1 ms batch-1 call.
- **Faster kernels.** Its convolution kernels (MLAS) are tuned for small inputs.

**ONNX Runtime int8.** `onnxruntime.quantization.quantize_static` was run with QDQ format, per-channel weights and
the same 500 calibration images. Two settings were tried:

| Model | ORT int8 default | ORT int8 `reduce_range=True` | File |
|---|---|---|---|
| baseline | 91.32 % (−1.14), 96.7 % same class | **92.43 % (−0.03)**, 99.6 % same class | 988 KB |
| student | 89.74 % (−1.09) | **90.77 % (−0.06)** | 112 KB |

The default setting lost a full point while PyTorch's static int8 lost nothing. The cause is the overflow issue from
Task 3: without VNNI, ORT's u8×s8 kernels can saturate with full 8-bit weights. `reduce_range` (7-bit weights), which
ORT's documentation recommends for such CPUs, removes the loss.

**Lesson:** int8 accuracy depends on the CPU's instruction set, so quantized models must be validated *on the target
hardware*. Latency: ORT int8 helps the large baseline at batch 256 (31–25 ms vs 37.7 ms). For the tiny student it is
*slower* than ORT fp32 (0.14 vs 0.08 ms): the added quantize/dequantize nodes cost more than the int8 arithmetic
saves when there is so little arithmetic.

## 5. Pruning and distillation combined with quantization

Every row below was measured in the same run (`results/variants.csv`).
- *Pruned* means Lab 7's selections, the sparsest global model and the most aggressive structured model within 0.5
  points of the baseline.
- *Distilled* is the seed-42 student.
- *Quant* means PyTorch static int8 calibrated on 500 images; ONNX Runtime rows come from Task 4.
- "File, zlib" is the saved file compressed, which is how unstructured zeros shrink anything.

![variants](results/variants.png)

| Model | Runtime | Test acc | Δ acc (pp) | Non-zero params | File | File, zlib | Latency b=1 p50 | Latency b=1 p95 | Throughput b=256 |
|---|---|---|---|---|---|---|---|---|---|
| baseline | PyTorch | 92.46% | -0.00 | 997,434 | 3,899 KB | 3,624 KB | 1.263 ms | 3.106 ms | 2,464 img/s |
| pruned, global unstructured 95% | PyTorch | 92.31% | -0.15 | 50,231 | 3,899 KB | 455 KB | 1.306 ms | 2.050 ms | 2,531 img/s |
| pruned, structured 50% filters (16-32-64) | PyTorch | 92.43% | -0.03 | 476,474 | 1,864 KB | 1,736 KB | 0.665 ms | 0.846 ms | 5,663 img/s |
| distilled student | PyTorch | 90.83% | -1.63 | 105,866 | 416 KB | 386 KB | 0.498 ms | 0.623 ms | 6,733 img/s |
| baseline + dynamic int8 | PyTorch | 92.50% | +0.04 | 997,434 | 1,250 KB | 959 KB | 1.529 ms | 2.080 ms | 2,399 img/s |
| baseline + static int8 | PyTorch | 92.61% | +0.15 | 997,434 | 991 KB | 876 KB | 1.266 ms | 1.692 ms | 5,843 img/s |
| pruned, global unstructured 95% + static int8 | PyTorch | 92.26% | -0.20 | 50,231 | 991 KB | **107 KB** | 1.488 ms | 1.814 ms | 6,753 img/s |
| pruned, structured 50% filters (16-32-64) + static int8 | PyTorch | **92.48%** | +0.02 | 476,474 | 480 KB | 430 KB | 1.407 ms | 1.605 ms | 9,803 img/s |
| distilled + dynamic int8 | PyTorch | 90.74% | -1.72 | 105,866 | 122 KB | 92 KB | 0.945 ms | 1.965 ms | 6,459 img/s |
| distilled + static int8 | PyTorch | 90.88% | -1.58 | 105,866 | **114 KB** | 97 KB | 0.967 ms | 1.488 ms | **11,658 img/s** |
| baseline, ONNX fp32 | ONNX Runtime | 92.46% | -0.00 | 997,434 | 3,898 KB | - | 0.248 ms | 1.417 ms | 6,795 img/s |
| baseline, ONNX int8 (ORT static, QDQ) | ONNX Runtime | 91.32% | -1.14 | 997,434 | 988 KB | - | 0.196 ms | 0.345 ms | 10,124 img/s |
| baseline, ONNX int8 (ORT static, QDQ, reduce_range) | ONNX Runtime | 92.43% | -0.03 | 997,434 | 988 KB | - | 0.268 ms | 0.320 ms | 8,165 img/s |
| distilled student, ONNX fp32 | ONNX Runtime | 90.83% | -1.63 | 105,866 | 415 KB | - | **0.076 ms** | 0.110 ms | **34,965 img/s** |
| distilled student, ONNX int8 (ORT static, QDQ) | ONNX Runtime | 89.74% | -2.72 | 105,866 | 112 KB | - | 0.154 ms | 0.190 ms | 16,659 img/s |
| distilled student, ONNX int8 (ORT static, QDQ, reduce_range) | ONNX Runtime | 90.77% | -1.69 | 105,866 | 112 KB | - | 0.144 ms | 0.173 ms | 18,694 img/s |

**How the techniques combine:**
- **Gains multiply.** Structured pruning and static int8 together keep full accuracy (92.48 %) with an 8.1× smaller
  file and 4.0× the throughput. Neither technique alone gets more than 2.4×.
- **The student + int8 combination** is the smallest dense model (114 KB, 34× smaller than the baseline), with the
  highest PyTorch throughput.
- **Unstructured pruning + int8** gives the smallest *compressed* file: 107 KB, 36× smaller, since int8 zeros
  compress even better. But it runs as a dense 991 KB model.
- **The runtime matters as much as the model.** The unmodified baseline in ONNX Runtime fp32 beats every PyTorch
  variant at batch 1. The student in ORT fp32 is the fastest model measured (0.076 ms, 35k img/s), 17× faster than
  the PyTorch baseline at batch 1.
- **Batch-1 PyTorch latency hardly separates the models** (0.5–1.5 ms). It is dominated by framework overhead, not
  arithmetic.

**Which variant to deploy:**

| Target | Constraints | Choice | Why |
|---|---|---|---|
| **Cloud** | throughput and accuracy per server; memory and file size irrelevant; large batches | **Structured-pruned + static int8** (92.48 %, 9,803 img/s in PyTorch), exported to ONNX Runtime for serving | Full accuracy at 4× the baseline's throughput. If no retraining is possible, the plain baseline in ONNX Runtime fp32 (92.46 %, 6,795 img/s) is the zero-effort option |
| **Edge** (gateway, x86/ARM CPU, a few cores, batch 1, MBs of storage) | latency per request, no accuracy loss, moderate size | **Baseline in ONNX Runtime int8 with `reduce_range`** (92.43 %, 0.27 ms, 988 KB) | Sub-millisecond at full accuracy and 4× smaller than fp32. ORT runs on any edge OS. `reduce_range` (or VNNI hardware) is required, as Task 4 showed |
| **Mobile** (phone app; download size and battery count; ARM with int8 kernels such as qnnpack/XNNPACK) | file size of a few hundred KB, energy per inference, ~1 % accuracy tolerance | **Structured-pruned + static int8** (480 KB, 92.48 %); if every KB counts, **student + static int8** (114 KB, 90.88 %) | Half a megabyte keeps full accuracy. The student trades 1.6 points for another 4× in size and 1.2× in throughput. On ARM the engine would be qnnpack, so latency must be re-measured there |
| **TinyML** (microcontroller: ~256 KB–1 MB flash, ~100–500 KB SRAM, int8-only kernels, no OS) | must fit flash and RAM; integer-only arithmetic | **Student + static int8** (106k int8 weights ≈ 104 KB; 1.12 M MACs; largest activation 16×28×28 int8 ≈ 12.5 KB) | The only variant that fits. The 95 %-sparse model compresses to 107 KB but must be decompressed to 991 KB of dense weights to run, unless the MCU runtime has sparse kernels. The project's keyword model (21k params ≈ 21 KB int8) is the kind of network TinyML is meant for |

## 6. Individual project milestone (`project/`)

The project is on-device keyword spotting (`lab06/proposal.md`): 12 classes (10 keywords, *silence*, *unknown*)
on Google Speech Commands v0.02.

The manual asks for "the data pipeline from Lab 4", but the Lab 4 pipeline processed the UCI Adult table, which has
nothing to do with the project. So the project got its own pipeline, built the Lab 4 way:
- one `config.yaml`;
- ingestion with a content hash;
- validation checks with a report;
- a data card;
- recorded hashes of the processed splits.

**Data pipeline** (`project/src/data.py`; `project/data_card.md`; `project/results/data_validation.json`):
- **Download and ingestion.** It downloads the 2.26 GB archive once (resumable) and reads it as a stream, without
  extracting 105k files. Every clip is decoded and validated: 16 kHz, mono, 16-bit, ≤ 1 s.
- **Features.** Each clip becomes a 40×98 log-mel, stored in float16.
- **Splits and classes.** The official speaker-disjoint lists are used. *Unknown* is sampled to 10 % of the keyword
  count, and *silence* (10 %) is cut from background noise split by time.
- **Results.** 105,829 clips read (matches the published count). Splits: 36,923 / 4,443 / 4,888. 0 speakers shared
  between splits, and 0 of 1,540 duplicate-recording groups cross a split.
- **YAML gotcha caught by the smoke test.** YAML parses unquoted `yes`, `no`, `on` and `off` as booleans, which
  silently dropped 4 of the 10 keywords until the config quoted them.

**Baseline model** (`project/src/train.py`; `project/models/baseline_fp32.pt`; MLflow experiment
`project-kws-baseline`):
- **Architecture.** DS-CNN: a 3×3 conv with stride 2, then 4 depthwise-separable blocks with 64 channels, global
  average pooling and a linear layer. 21,196 parameters, 5.24 M MACs per clip.
- **Training.** Adam 1e-3 with cosine decay, 20 epochs, augmentation by ±100 ms random time shift. The best epoch
  by validation accuracy is kept (epoch 19).
- **Resumable.** Training saves its full state every epoch. It was stopped twice by the session's memory guard and
  resumed from the saved state. The original 30-epoch plan was cut to 20 after measuring ~2.5 min per epoch;
  validation accuracy had flattened at ~94–95 %.

![project baseline](../project/results/baseline.png)

**`project/metrics.json`**, against the proposal's targets:

| Metric | Result | Target | |
|---|---|---|---|
| Test accuracy (12 classes, unseen speakers) | **93.39 %** | ≥ 90 % | ✅ |
| Lowest keyword recall | 91.5 % (*go*) | ≥ 80 % every keyword | ✅ |
| Latency, features + model, 1 thread, batch 1 | p50 2.57 ms, p95 4.08 ms (features 0.36 ms, model 2.24 ms) | ≤ 50 ms | ✅ |
| Model file (fp32) | 105 KB | ≤ 5 MB (design target < 100 KB) | ✅ (int8 next) |

**Weakest classes.**
- *Silence* has 82 % recall, mostly confused with *down* (34 of 407 clips). The test-split noise segments are short
  stretches cut from only 6 recordings.
- *Unknown* has 86 % recall.
- Both are non-keyword classes and are flagged in the data card as the least realistic part of the data.

**Next milestone:** int8 quantization of this model, following this lab's findings: static calibration on real
clips, `reduce_range` / per-channel, and validation on the target CPU. Then the FP32 vs int8 table from the proposal.

## Conclusions

1. **8-bit is essentially free; fewer bits are not.**
   - 8-bit weights cost no accuracy and 4-bit cost under one point, with per-channel scaling consistently better
     than per-tensor.
   - Symmetric 2-bit, with its three levels, destroys the model.
   - Every removed bit costs ~6 dB of SQNR, as theory predicts.
2. **What gets quantized decides what gets faster.**
   - Dynamic quantization only covers Linear layers. Here that meant 3.1× smaller but not faster, because the
     convolutions do the work.
   - Static quantization makes convolutions int8: 3.9× smaller and 2.4× higher throughput, with no accuracy loss,
     but slower at batch 1.
3. **Calibration sets the ranges for good.** Unrepresentative calibration data visibly distorted those ranges (a
   2.9× coarser input step from noise). This model was robust to it, but that is a property of the task, not
   something to rely on.
4. **Export is a validation step as much as a speed step.**
   - ONNX matched PyTorch to 1.1e-5 and was 3–8× faster.
   - The int8 path, however, lost a point until `reduce_range` was enabled for this CPU's missing VNNI support.
     Int8 accuracy must be checked on the deployment hardware.
5. **Compression techniques multiply.**
   - Structured pruning + int8: 8× smaller and 4× faster at full accuracy.
   - Student + int8: 34× smaller.
   - The right choice depends on the platform: ORT int8 baseline for edge, pruned + int8 for cloud and mobile, the
     int8 student for TinyML.
