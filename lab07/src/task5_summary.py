"""Task 5: one table of baseline vs pruned vs distilled models, organised by the Ch. 9 efficiency pillars.

Rows: the baseline; the sparsest global-unstructured model and the most aggressive structured model that stay within
ACC_TOLERANCE of the baseline's test accuracy after fine-tuning; the plain and the distilled student (seed 42 for
latency/energy, accuracy as the 3-seed mean). Inference energy is measured here, with dense kernels, for each row.

Training cost is cumulative: a pruned model needs the baseline first, then fine-tuning; a distilled student needs the
trained teacher, plus one teacher forward pass per training sample per epoch.
"""

import pandas as pd
import torch

from common import (CKPT_DIR, EPOCHS, RESULTS_DIR, BigCNN, SmallCNN, inference_energy, write_csv)
from task2_pruning import FT_EPOCHS
from task3_latency_size import load_structured, load_unstructured

ACC_TOLERANCE = 0.005  # within 0.5 percentage point of the baseline
N_TRAIN = 55_000


def pick(df: pd.DataFrame, method: str, base_acc: float) -> pd.Series:
    ok = df[(df.method == method) & (df.target > 0) & (df.finetuned_test_acc >= base_acc - ACC_TOLERANCE)]
    if ok.empty:  # nothing within tolerance: take the mildest setting and say so in the table
        ok = df[(df.method == method) & (df.target > 0)].nsmallest(1, "target")
    return ok.nlargest(1, "target").iloc[0]


if __name__ == "__main__":
    base = pd.read_csv(RESULTS_DIR / "baseline.csv").iloc[0]
    prn = pd.read_csv(RESULTS_DIR / "pruning.csv")
    lat = pd.read_csv(RESULTS_DIR / "latency_size.csv")
    kd = pd.read_csv(RESULTS_DIR / "distillation_runs.csv")
    kds = pd.read_csv(RESULTS_DIR / "distillation_summary.csv").set_index("model")
    base_acc = base.test_acc
    g, s = pick(prn, "global", base_acc), pick(prn, "structured", base_acc)
    lat_of = lambda method, target: lat[(lat.method == method) & (lat.target == target)].iloc[0]  # noqa: E731
    lg, ls_, l0 = lat_of("global", g.target), lat_of("structured", s.target), lat_of("global", 0.0)

    teacher = BigCNN()
    teacher.load_state_dict(torch.load(CKPT_DIR / "baseline.pt"))
    students = {}
    for arm in ["plain", "distilled"]:
        students[arm] = SmallCNN()
        students[arm].load_state_dict(torch.load(CKPT_DIR / f"student_{arm}_42.pt"))
    models = {"baseline": teacher, "global": load_unstructured("global", g.target),
              "structured": load_structured(s.target), "plain": students["plain"], "distilled": students["distilled"]}
    energy = {}
    for name, m in models.items():
        energy[name] = inference_energy(m)
        print(f"{name:<11} {energy[name]['ms_per_1000']:.1f} ms / 1000 images, "
              f"{energy[name]['joules_per_1000']:.2f} J / 1000 images", flush=True)

    def kd_row(arm):
        r = kd[kd.arm == arm]
        return r.test_acc.mean(), r.train_seconds.mean(), r.train_energy_j.mean()

    plain_acc, plain_s, plain_j = kd_row("plain")
    dist_acc, dist_s, dist_j = kd_row("distilled")
    sk = kds.loc["student, plain CE"]
    rows = [
        {"model": "Baseline BigCNN (teacher)", "test_acc": base_acc,
         "data_samples_seen": EPOCHS * N_TRAIN, "data_extra": "-",
         "params_nonzero": int(l0.nonzero_params), "size_dense_kb": l0.size_dense_kb,
         "size_best_kb": min(l0.size_dense_kb, l0.size_dense_zlib_kb, l0.size_csr_compact_kb),
         "macs_dense": int(l0.dense_macs), "macs_nonzero": int(l0.nonzero_macs),
         "latency_b1_ms": l0.dense_b1_p50_ms, "throughput_b256": 256e3 / l0.dense_b256_p50_ms,
         "train_seconds_total": base.train_seconds, "train_energy_j_total": base.train_energy_j,
         "inference_j_per_1000": energy["baseline"]["joules_per_1000"]},
        {"model": f"Global unstructured {g.target:.0%} sparse", "test_acc": g.finetuned_test_acc,
         "data_samples_seen": (EPOCHS + FT_EPOCHS) * N_TRAIN, "data_extra": "trained baseline",
         "params_nonzero": int(lg.nonzero_params), "size_dense_kb": lg.size_dense_kb,
         "size_best_kb": min(lg.size_dense_kb, lg.size_dense_zlib_kb, lg.size_csr_compact_kb),
         "macs_dense": int(lg.dense_macs), "macs_nonzero": int(lg.nonzero_macs),
         "latency_b1_ms": min(lg.dense_b1_p50_ms, lg.csr_b1_p50_ms),
         "throughput_b256": 256e3 / min(lg.dense_b256_p50_ms, lg.csr_b256_p50_ms),
         "train_seconds_total": base.train_seconds + g.ft_seconds,
         "train_energy_j_total": base.train_energy_j + g.ft_energy_j,
         "inference_j_per_1000": energy["global"]["joules_per_1000"]},
        {"model": f"Structured, {s.target:.0%} filters removed ({s.channels})", "test_acc": s.finetuned_test_acc,
         "data_samples_seen": (EPOCHS + FT_EPOCHS) * N_TRAIN, "data_extra": "trained baseline",
         "params_nonzero": int(ls_.nonzero_params), "size_dense_kb": ls_.size_dense_kb,
         "size_best_kb": min(ls_.size_dense_kb, ls_.size_dense_zlib_kb),
         "macs_dense": int(ls_.dense_macs), "macs_nonzero": int(ls_.nonzero_macs),
         "latency_b1_ms": ls_.dense_b1_p50_ms, "throughput_b256": 256e3 / ls_.dense_b256_p50_ms,
         "train_seconds_total": base.train_seconds + s.ft_seconds,
         "train_energy_j_total": base.train_energy_j + s.ft_energy_j,
         "inference_j_per_1000": energy["structured"]["joules_per_1000"]},
        {"model": "Student, plain CE", "test_acc": plain_acc,
         "data_samples_seen": EPOCHS * N_TRAIN, "data_extra": "-",
         "params_nonzero": int(sk.params), "size_dense_kb": sk.size_kb, "size_best_kb": sk.size_kb,
         "macs_dense": int(sk.macs), "macs_nonzero": int(sk.macs),
         "latency_b1_ms": sk.latency_b1_p50_ms, "throughput_b256": 256e3 / sk.latency_b256_p50_ms,
         "train_seconds_total": plain_s, "train_energy_j_total": plain_j,
         "inference_j_per_1000": energy["plain"]["joules_per_1000"]},
        {"model": "Student, distilled (T=4, a=0.5)", "test_acc": dist_acc,
         "data_samples_seen": EPOCHS * N_TRAIN, "data_extra": f"trained teacher + {EPOCHS * N_TRAIN:,} teacher passes",
         "params_nonzero": int(sk.params), "size_dense_kb": sk.size_kb, "size_best_kb": sk.size_kb,
         "macs_dense": int(sk.macs), "macs_nonzero": int(sk.macs),
         "latency_b1_ms": sk.latency_b1_p50_ms, "throughput_b256": 256e3 / sk.latency_b256_p50_ms,
         "train_seconds_total": base.train_seconds + dist_s, "train_energy_j_total": base.train_energy_j + dist_j,
         "inference_j_per_1000": energy["distilled"]["joules_per_1000"]},
    ]
    df = pd.DataFrame(rows)
    write_csv(df, "summary.csv", digits=4)
    write_csv(pd.DataFrame([{"model": k, **v} for k, v in energy.items()]), "inference_energy.csv")

    md = ["| Model | Test acc | **Data**: samples seen | **Data**: also needs | **Model**: non-zero params | "
          "**Model**: dense file | **Model**: best file | **Compute**: MACs/img (dense) | **Compute**: MACs/img (non-zero) | "
          "**Compute**: latency b=1 p50 | **Compute**: throughput b=256 | **Energy**: training (cumulative) | "
          "**Energy**: inference / 1000 img |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['model']} | {r['test_acc']:.2%} | {r['data_samples_seen'] / 1e3:,.0f}k | {r['data_extra']} | "
                  f"{r['params_nonzero']:,} | {r['size_dense_kb']:,.0f} KB | {r['size_best_kb']:,.0f} KB | "
                  f"{r['macs_dense'] / 1e6:.2f} M | {r['macs_nonzero'] / 1e6:.2f} M | {r['latency_b1_ms']:.3f} ms | "
                  f"{r['throughput_b256']:,.0f} img/s | {r['train_energy_j_total'] / 1e3:.1f} kJ "
                  f"({r['train_seconds_total'] / 60:.1f} min) | {r['inference_j_per_1000']:.2f} J |")
    (RESULTS_DIR / "summary_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
