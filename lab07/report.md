# Lab 7 — Compression: pruning and distillation

An oversized CNN (~1M parameters) is trained on Fashion-MNIST and then compressed three ways: unstructured magnitude
pruning (global and layer-wise), structured filter pruning, and knowledge distillation into a ~106k-parameter student.
Every variant is measured for accuracy, size, latency, compute and energy. Python 3.11, PyTorch 2.3.1 (CPU),
codecarbon 2.4.2, Windows 11, 4 physical / 8 logical cores, 4 threads for every run, seed 42 unless stated.

```bash
python lab07/src/run_all.py     # Tasks 1-5 (about 2 h on this CPU), or the task*.py scripts one by one
```

| File | Content |
|---|---|
| `src/common.py` | data (Fashion-MNIST as tensors, Lab 3/6 split), `BigCNN`, `SmallCNN`, training with optional distillation, counting (params, MACs), size formats, latency, energy meter, resumable run cache |
| `src/task1_baseline.py` … `src/task5_summary.py` | one script per task |
| `results/` | CSV + PNG per task, `summary_table.md`, logs (see *Run notes*) |

Latency protocol (Labs 3 and 6): warm-up, then p50/p95 over 200 forward passes at batch 1 and 30 at batch 256, on a
fixed random batch. Energy comes from codecarbon's offline tracker. This machine has no RAPL or Power Gadget counters,
so codecarbon *estimates* power from the CPU's TDP plus RAM. Every energy figure is therefore proportional to run time
(about 7.6 W during inference), not an independent measurement.

## 1. Oversized baseline

`BigCNN`: Conv(1→32)-Pool → Conv(32→64)-Pool → Conv(64→128) → FC(6272→144) → FC(144→10), ReLU everywhere, 3×3 kernels.
Trained 10 epochs with Adam 1e-3 and batch 128, the Lab 3/6 recipe.

| Parameters | MACs / image | File (fp32 state_dict) | Test accuracy | Latency b=1 p50 / p95 | Batch 256 p50 | Training |
|---|---|---|---|---|---|---|
| **997,434** | 8.36 M | 3.81 MB (3,899 KB) | **92.46 %** | 1.36 / 1.70 ms | 143.8 ms (1,781 img/s) | 962 s, 7.5 kJ (estimate) |

Parameters and compute sit in different places. `fc1` holds **90.5 %** of the parameters but does only 0.9 M of the
8.36 M MACs. The three convolutions hold 9.3 % of the parameters but do **~89 %** of the MACs (`results/baseline_layers.csv`).
This decides what each compression method can achieve. Removing weights mostly shrinks `fc1`, while making the
network faster requires shrinking the convolutions.

Validation accuracy peaked at 92.86 % in epoch 10, with train loss 0.078 against validation loss 0.218: the
oversized model overfits. Its training time is inflated, because epochs 4–10 shared the CPU with the Lab 6 runs
(84–134 s per epoch instead of 70 s). Latency measured later on an idle machine was 1.72–1.81 ms at batch 1
(Task 3). Run-to-run spread on this laptop is about ±15 % at batch 1, so only differences larger than that are
interpreted below.

## 2. Magnitude pruning

- **Unstructured.** Weights are ranked by |w| with `torch.nn.utils.prune` (L1). *Global*: one threshold across all
  conv and linear weights. *Layer-wise*: every layer pruned to the same sparsity. Targets are 0, .25, .5, .75, .9 and .95.
  Biases stay dense (<0.1 % of parameters).
- **Fine-tuning.** 3 epochs with the mask fixed. `prune` recomputes `weight = weight_orig * mask` before each forward
  pass, so pruned weights stay exactly 0 while the rest train. Then `prune.remove` makes the zeros permanent.
  Adam 5e-4, same seed and data order for every run.
- **Fair control.** Sparsity 0 is the baseline fine-tuned for the same 3 epochs (92.47 %), so the extra training is
  not credited to pruning.
- **Structured.** Each conv layer loses 10 / 25 / 50 % of its filters, ranked by L2 norm. The matching input channels
  of the next layer are removed too (for `conv3`, the matching 7×7 blocks of `fc1`'s input). This builds a physically
  smaller dense `BigCNN`, fine-tuned the same way.

![pruning](results/pruning.png)

| Target | Global, one-shot | **Global, fine-tuned** | Layer-wise, one-shot | **Layer-wise, fine-tuned** | Non-zero MACs, global / layer-wise |
|---|---|---|---|---|---|
| 0 (control) | 92.46 % | 92.47 % | 92.46 % | 92.47 % | 8.36 M / 8.36 M |
| 0.25 | 92.49 % | 92.64 % | 91.90 % | 92.88 % | 7.57 M / 6.27 M |
| 0.50 | 92.37 % | 92.83 % | 86.14 % | 92.90 % | 6.52 M / 4.18 M |
| 0.75 | 91.82 % | **93.07 %** | 42.80 % | 92.19 % | 4.24 M / 2.09 M |
| 0.90 | 87.57 % | 92.72 % | 27.02 % | 89.22 % | 2.27 M / 0.84 M |
| 0.95 | 63.82 % | **92.31 %** | 11.84 % | 84.44 % | 1.42 M / 0.42 M |

| Filters removed | Channels kept | Weights removed | MACs / image | One-shot | **Fine-tuned** |
|---|---|---|---|---|---|
| 0 | 32-64-128 | 0 % | 8.36 M | 92.46 % | 92.47 % |
| 10 % | 29-58-115 | 10.9 % | 6.93 M | 92.20 % | 92.79 % |
| 25 % | 24-48-96 | 26.7 % | 4.91 M | 88.50 % | 92.40 % |
| 50 % | 16-32-64 | 52.2 % | **2.37 M** | 80.02 % | **92.43 %** |

- **Global pruning costs almost nothing up to 95 %.** Twenty times fewer non-zero weights (50,231) still reach
  92.31 %, only 0.16 points below the control. Up to 90 % the fine-tuned models even score slightly *above* the
  control (best: 93.07 % at 75 %). With one seed per point, read this as "no loss" rather than as a real gain. A
  pruning mask acting as a regularizer on an overfitting model is plausible but not shown here.
- **Fine-tuning is what makes it work.** Without it, global pruning drops to 87.6 % at 90 % and 63.8 % at 95 %.
- **Layer-wise pruning breaks down above 75 %** (89.2 % at 90 %, 84.4 % at 95 %, even after fine-tuning). It forces
  every layer to the same sparsity, including `conv1`, which has only 288 weights and no redundancy to give. Global
  pruning puts the zeros where the weights are redundant (right panel). At a 95 % global target, the layers end up
  at: `fc1` 96 %, `conv3` 86 %, `conv2` 80 %, `fc2` 80 %, `conv1` only 22 %.
  - The flip side: global pruning removes few conv weights, so it keeps 1.42 M of the 8.36 M MACs. Layer-wise keeps
    only 0.42 M but loses 8 points.
- **Structured pruning keeps accuracy to 50 % of the filters.** It reaches 92.43 % with 16-32-64 channels and 3.5×
  fewer MACs. It removes fewer weights than unstructured pruning, but it removes them from the convolutions, which
  is where the compute is. Unlike unstructured zeros, the result is a smaller dense network that every kernel runs
  faster (Task 3). One-shot accuracy falls faster here (80 % at 50 %): whole filters carry more information than
  individual small weights.

## 3. Latency and on-disk size: dense vs sparse

Each pruned model is run two ways:
- **Dense kernels:** as is, so PyTorch's oneDNN convolution and GEMM multiply the zeros like any other value.
- **CSR sparse kernels:** weights converted to `torch` sparse CSR. Convolutions become `F.unfold` (im2col) followed by
  `torch.sparse.mm`, and linear layers become `torch.sparse.mm`. The output matches the dense model to ≤ 1.8e-5.

Structured models are timed as the smaller dense networks they are. Sizes are measured in four ways:
- dense `torch.save`;
- `torch` CSR (fp32 values, int64 indices);
- a compact hand-packed CSR (fp32 values, int16 column indices, int32 row pointers);
- the dense file zlib-compressed.

The measurements below were re-taken on an idle machine (`results/run_output_remeasure.txt`).

![latency and size](results/latency_size.png)

| Global sparsity | Dense b=1 | CSR b=1 | Dense b=256 | CSR b=256 | Dense file | torch CSR | Compact CSR | Dense + zlib |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.76 ms | 5.80 ms | 152 ms | 726 ms | 3,899 KB | 11,694 KB | 5,852 KB | 3,624 KB |
| 0.25 | 1.80 ms | 5.33 ms | 151 ms | 715 ms | 3,899 KB | 8,773 KB | 4,391 KB | 2,954 KB |
| 0.50 | 1.90 ms | 4.59 ms | 149 ms | 676 ms | 3,899 KB | 5,852 KB | 2,931 KB | 2,110 KB |
| 0.75 | 1.85 ms | 3.75 ms | 146 ms | 612 ms | 3,899 KB | 2,931 KB | 1,470 KB | 1,246 KB |
| 0.90 | 1.72 ms | 3.38 ms | 148 ms | 480 ms | 3,899 KB | 1,178 KB | 594 KB | 671 KB |
| 0.95 | 1.78 ms | 2.89 ms | 148 ms | 411 ms | 3,899 KB | 594 KB | **302 KB** | 455 KB |

| Structured | Dense b=1 | Dense b=256 | File | Speed-up b=1 / b=256 | MAC reduction |
|---|---|---|---|---|---|
| 0 % (32-64-128) | 1.72 ms | 148 ms | 3,899 KB | 1.00× / 1.00× | 1.0× |
| 10 % (29-58-115) | 1.73 ms | 141 ms | 3,475 KB | 1.00× / 1.05× | 1.2× |
| 25 % (24-48-96) | 1.48 ms | 104 ms | 2,859 KB | 1.17× / 1.42× | 1.7× |
| 50 % (16-32-64) | 1.22 ms | **65.6 ms** | 1,864 KB | **1.41× / 2.26×** | 3.5× |

**Storage shrinks with unstructured sparsity, but speed does not:**
- **File size.** A dense file stores every zero, so it is 3,899 KB at every sparsity. A sparse format pays for an
  index on every non-zero value:
  - `torch` CSR costs 12 bytes per non-zero against 4 bytes per dense weight, so it only gets smaller than the dense
    file above ~67 % sparsity.
  - The compact int16 format costs 6 bytes per non-zero and breaks even at ~33 % sparsity. At 95 % it reaches 302 KB,
    **13× smaller**.
  - Simply zlib-compressing the dense file gets most of this (455 KB at 95 %) with no special format: long runs of
    zeros compress well.
- **Dense latency.** It is flat from 0 to 95 % sparsity (1.7–1.9 ms at batch 1, 146–152 ms at batch 256): every
  difference is inside the ±15 % noise.
- **CSR latency.** CSR is slower than dense at every sparsity, 3.3× slower at 0 % and still 1.6× (batch 1) to 2.8×
  (batch 256) slower at 95 %.
- **Structured latency.** Structured pruning is the only method that reduces latency, 2.26× at batch 256 with 50 %
  of the filters removed.

**Why unstructured sparsity rarely speeds up dense CPU kernels:**
1. **Dense kernels never look at the values.** oneDNN and MKL tile the matrices to fit caches and use SIMD fused
   multiply-adds (8 fp32 lanes with AVX2) over contiguous memory. A zero costs exactly as much as any other weight,
   so the arithmetic is unchanged and the model is just as slow at 95 % sparsity.
2. **A sparse kernel does more work per useful multiply.** For every non-zero it loads a value, loads a column index,
   then gathers the matching input element from a scattered address. These indirect, irregular accesses defeat SIMD
   and the hardware prefetcher, so one sparse multiply-add costs several dense ones. Measured here: at 95 % sparsity
   the CSR model does 17 % of the dense multiply-adds (1.42 M of 8.36 M) yet still runs 1.6–2.8× slower.
3. **The sparsity is in the wrong layers.** Global pruning empties `fc1`, where 90 % of the weights but under 11 % of
   the multiply-adds are, and leaves the convolutions only 80–86 % sparse. The compute-heavy layers keep most of
   their work.
4. **Format and memory overhead.** Running a convolution as a sparse matmul needs im2col (`F.unfold`), which writes a
   9×-larger copy of the activations to memory, a cost the dense oneDNN convolution avoids. CSR also stores an index
   per value, so memory traffic per useful weight goes up, not down.
5. **At batch 1 the work is mostly fixed overhead.** Per-operator dispatch and Python overhead are about 1 ms. The
   106k-parameter student (1.12 M multiply-adds) takes 1.19 ms against 1.76 ms for the 8.36 M baseline. Even a
   perfect sparse kernel could not go much below that floor.

Sparsity pays off in speed only with:
- very high sparsity (well above 95 %) on large matrices;
- **structure** that the hardware can exploit: whole filters or channels as in this lab, blocks, or the 2:4 pattern
  supported by sparse tensor cores on recent GPUs;
- dedicated sparse inference engines.

On a CPU running dense kernels, unstructured pruning is a **storage and transmission** optimization, not a latency one.

## 4. Knowledge distillation

| Component | Setting |
|---|---|
| Teacher | the Task 1 baseline, frozen, 92.46 % |
| Student | `SmallCNN`: Conv(1→16)-Pool → Conv(16→32)-Pool → FC(1568→64) → FC(64→10), **105,866 parameters**, 1.12 M MACs |
| Loss | α·CE(student, labels) + (1−α)·T²·KL(p_teacher,T ‖ p_student,T), with T = 4 and α = 0.5 |
| Plain arm | the same student with cross-entropy only |

The loss is implemented as `F.kl_div(log_softmax(s/T), softmax(t/T))`. The manual writes the divergence between the
two softened distributions. This form is the standard direction (Hinton et al., 2015), and the T² factor keeps its
gradients on the same scale as the CE term.

Both arms use identical initial weights, identical data order and 10 epochs with Adam 1e-3. Each arm is run with
**three seeds** (42, 43, 44), because the expected effect is about the size of seed-to-seed noise.

![distillation](results/distillation.png)

| Model | Params | File | MACs | Test acc (mean ± sd, 3 seeds) | Range | Agrees with teacher | Latency b=1 / b=256 | Training time (energy) |
|---|---|---|---|---|---|---|---|---|
| Teacher (BigCNN) | 997,434 | 3,899 KB | 8.36 M | 92.46 % | – | 100 % | 2.06 / 156.5 ms | 962 s (7.5 kJ) |
| Student, plain CE | 105,866 | 416 KB | 1.12 M | **91.02 ± 0.31 %** | 90.75–91.35 | 93.2 % | 1.19 / 57.1 ms | 288 s (2.3 kJ) |
| Student, distilled | 105,866 | 416 KB | 1.12 M | 90.81 ± 0.24 % | 90.56–91.03 | 93.9 % | 1.19 / 57.1 ms | 613 s (4.8 kJ) + teacher |

| Seed | Plain | Distilled | Gain |
|---|---|---|---|
| 42 | 91.35 % | 90.83 % | −0.52 pp |
| 43 | 90.95 % | 91.03 % | +0.08 pp |
| 44 | 90.75 % | 90.56 % | −0.19 pp |
| **mean** | 91.02 % | 90.81 % | **−0.21 pp** |

**Distillation did not help here.**
- **Accuracy.** The distilled student is 0.21 points *below* the plain one on average, and worse in 2 of 3 paired
  seeds. The gap is inside the seed spread (sd ≈ 0.3), so the honest conclusion is *no measurable effect*, not "KD
  hurts".
- **What did change.** The distilled students agree with the teacher more often (93.9 % vs 93.2 %, higher in every
  seed): they did learn to imitate it. They also have a higher test cross-entropy (0.29–0.30 vs 0.24–0.26), meaning
  they make less confident predictions.
- **Cost.** Every training step also runs the 8.36 M-MAC teacher forward pass, so a distilled run took 2.1× as long
  as a plain one. And the teacher must have been trained first.

Likely reasons, all specific to this setup:
1. **There is little to transfer.** The teacher is only 1.4 points better than the plain student on a 10-class task
   the student already handles at 91 %.
2. **The teacher is overconfident on exactly the images it teaches on.** It overfits (train loss 0.078 vs validation
   0.218), so on training images its softmax is close to one-hot even at T = 4. The class-similarity information
   ("this shirt looks a bit like a T-shirt") that distillation relies on is weak where the student sees it.
3. **The training budget is short.** α = 0.5 halves the weight on the true labels, and after 10 epochs both students
   are still improving. The distilled curve lags around epoch 5 and catches up by epochs 9–10. Distillation gains in
   the literature usually come from longer schedules, stronger teachers and tuned T/α. Only the manual's single
   setting was run.

Compression-wise, the student itself is the big win: 9.4× fewer parameters, 7.5× fewer MACs, 2.7× the batch-256
throughput, for −1.4 points. The teacher contributed nothing beyond what plain training already gave.

## 5. Summary by the Ch. 9 efficiency pillars

The rows are the baseline, the sparsest global model and the most aggressive structured model whose fine-tuned
accuracy stays within 0.5 points of the baseline, and the two students.
- Student accuracy is the 3-seed mean. Latency is measured on the seed-42 model.
- Training cost is cumulative: a pruned model needs the baseline first, and a distilled student needs the trained
  teacher.
- Inference energy is measured in this task on 50k+ images with dense kernels.
- "Best file" is the smallest of dense, compact CSR and dense + zlib.

| Model | Test acc | **Data**: samples seen | **Data**: also needs | **Model**: non-zero params | **Model**: dense file | **Model**: best file | **Compute**: MACs/img (dense) | **Compute**: MACs/img (non-zero) | **Compute**: latency b=1 p50 | **Compute**: throughput b=256 | **Energy**: training (cumulative) | **Energy**: inference / 1000 img |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline BigCNN (teacher) | 92.46% | 550k | - | 997,434 | 3,899 KB | 3,624 KB | 8.36 M | 8.36 M | 1.759 ms | 1,680 img/s | 7.5 kJ (16.0 min) | 4.58 J |
| Global unstructured 95% sparse | 92.31% | 715k | trained baseline | 50,231 | 3,899 KB | 302 KB | 8.36 M | 1.42 M | 1.781 ms | 1,726 img/s | 9.2 kJ (19.7 min) | 4.65 J |
| Structured, 50% filters removed (16-32-64) | 92.43% | 715k | trained baseline | 476,474 | 1,864 KB | 1,736 KB | 2.37 M | 2.37 M | 1.224 ms | 3,902 img/s | 8.5 kJ (18.3 min) | 2.03 J |
| Student, plain CE | 91.02% | 550k | - | 105,866 | 416 KB | 416 KB | 1.12 M | 1.12 M | 1.189 ms | 4,484 img/s | 2.3 kJ (4.8 min) | 1.78 J |
| Student, distilled (T=4, a=0.5) | 90.81% | 550k | trained teacher + 550,000 teacher passes | 105,866 | 416 KB | 416 KB | 1.12 M | 1.12 M | 1.189 ms | 4,484 img/s | 12.3 kJ (26.3 min) | 1.78 J |

**Data.**
- The pruned models see 30 % more training samples (10 + 3 epochs) and depend on the trained baseline.
- The distilled student needs the trained teacher plus one teacher forward pass per training sample.
- Only the plain student is trained from the data alone.

**Model.**
- Unstructured pruning gives the smallest *stored* model (302 KB, 13×), but only in a sparse or compressed format.
  Loaded for dense execution it is again 3.9 MB.
- Structured pruning halves the file (1.9 MB).
- The student is 9.4× smaller as a plain dense file (416 KB), which any runtime can use.

**Compute.**
- The MACs a dense kernel executes are what count. Unstructured pruning leaves them at 8.36 M: its 1.42 M "non-zero"
  MACs are only reachable by a sparse kernel, and on this CPU those are slower.
- Structured pruning (2.37 M) and the student (1.12 M) cut real work, giving 2.3× and 2.7× batch-256 throughput.
- At batch 1, fixed overhead hides most of the difference (1.19–1.76 ms).

**Energy.**
- Inference energy follows compute time. Per 1,000 images: the 95 %-sparse model uses as much as the baseline
  (4.65 J vs 4.58 J), structured pruning 2.03 J, the students 1.78 J.
- Training energy is cumulative. Distillation is the most expensive way to get a small model (12.3 kJ including the
  teacher), 5× the plain student's 2.3 kJ, for no accuracy benefit here.
- All energy numbers are TDP-based estimates, proportional to time.

## Run notes

Claude Code's low-memory guard stopped the full run several times on this 16 GB laptop. The scripts were made
resumable: every finished training run saves its result row next to its checkpoint, and a restart skips it.
Two of the stops happened in the same place. The end-of-run teacher/student agreement check pushed all 10,000 test
images through the teacher in one batch (~2 GB of activations); it now runs in batches of 1,000.

| Log | Content |
|---|---|
| `results/run_output_partial.txt` | the interrupted attempts: baseline training, then pruning and distillation runs |
| `results/run_output.txt` | the final resumed run: finished runs are reused, plus the rest of Task 4 and Tasks 3 and 5 |
| `results/run_output_remeasure.txt` | Tasks 3 and 5 re-measured on an idle machine. The first measurement of the dense baseline overlapped with a download and read 2.67 ms instead of ~1.76 ms, which would have shown a false 1.5× speed-up for unstructured pruning. All latency and energy numbers in this report come from the re-measurement. |

Because of this, the training times (and the energy estimates derived from them) contain some CPU contention and
are comparable only roughly. Accuracies are unaffected.

## Conclusions

1. **Removing weights and removing work are different things.**
   - Unstructured pruning removed 95 % of the weights for 0.16 points of accuracy and made the stored model 13×
     smaller.
   - It did not change latency, throughput or inference energy on a CPU with dense kernels, and real sparse kernels
     were slower still.
   - Structured pruning removed only half the weights, but it removed them from the convolutions where the compute
     is, giving the only real speed-up from pruning: 2.3× throughput and less than half the inference energy, for
     −0.03 points.
2. **Global beats layer-wise** because it lets small, information-dense layers such as `conv1` keep their weights.
   Fine-tuning with the mask fixed is essential at high sparsity: at 95 %, accuracy is 64 % one-shot and 92 % after
   3 epochs.
3. **Distillation (T = 4, α = 0.5) gave no measurable accuracy gain** over training the same student on the labels
   (−0.21 ± 0.3 points over 3 paired seeds) and more than doubled training cost. The small student itself, however,
   is the most efficient model in the table: 1.4 points below the teacher for 1/9 of the parameters and 1/7 of the
   compute.
4. **For deployment on this CPU:**
   - Highest accuracy at lower cost: the structured-pruned network.
   - Smallest and fastest: the plain student.
   - Unstructured sparsity only when storage or download size is the constraint.

   Lab 8 adds int8 quantization on top of these models.
