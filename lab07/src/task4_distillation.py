"""Task 4: knowledge distillation from the Task 1 baseline (teacher) into a ~106k-parameter student.

Loss = alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(softmax(teacher/T) || softmax(student/T)), T=4, alpha=0.5.
The same student is also trained without the teacher (plain cross-entropy). Both arms use identical initial weights
and data order for a given seed, the same 10 epochs and Adam 1e-3. Three seeds per arm, because the expected
difference (a few tenths of a point) is the size of seed-to-seed noise.
"""

import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import (CKPT_DIR, EPOCHS, RESULTS_DIR, BigCNN, EnergyMeter, SmallCNN, cached, dense_size, evaluate,
                    latency_ms, load_data, macs, n_params, save_cached, set_seeds, train, write_csv)

SEEDS = [42, 43, 44]
T, ALPHA = 4.0, 0.5


@torch.inference_mode()
def agreement(a, b, x, batch: int = 1000) -> float:
    """Share of images where both models predict the same class. Batched: the teacher on all 10k test images at once
    needs ~2 GB of activations (conv1 output alone is 10000 x 32 x 28 x 28 floats)."""
    a.eval(), b.eval()
    same = sum(int((a(x[i:i + batch]).argmax(1) == b(x[i:i + batch]).argmax(1)).sum()) for i in range(0, len(x), batch))
    return same / len(x)


if __name__ == "__main__":
    data = load_data()
    teacher = BigCNN()
    teacher.load_state_dict(torch.load(CKPT_DIR / "baseline.pt"))
    teacher.eval()
    _, teacher_acc = evaluate(teacher, data.x_test, data.y_test)
    print(f"teacher test_acc {teacher_acc:.4f}, {n_params(teacher):,} params; student {n_params(SmallCNN()):,} params")

    rows, curves = [], []
    for seed in SEEDS:
        for arm in ["plain", "distilled"]:
            name = f"student_{arm}_{seed}"
            if (done := cached(name, f"{name}.pt")) is not None:
                rows.append(done["row"])
                curves.append(pd.DataFrame(done["history"]).assign(arm=arm, seed=seed))
                continue
            set_seeds(seed)
            student = SmallCNN()
            with EnergyMeter() as e:
                hist = train(student, data, EPOCHS, seed=seed, teacher=teacher if arm == "distilled" else None,
                             T=T, alpha=ALPHA, name=f"{arm} seed {seed}")
            torch.save(student.state_dict(), CKPT_DIR / f"student_{arm}_{seed}.pt")
            test_loss, test_acc = evaluate(student, data.x_test, data.y_test)
            curves.append(pd.DataFrame(hist).assign(arm=arm, seed=seed))
            rows.append({"arm": arm, "seed": seed, "test_loss": test_loss, "test_acc": test_acc,
                         "final_val_acc": hist[-1]["val_acc"], "best_val_acc": max(h["val_acc"] for h in hist),
                         "agreement_with_teacher": agreement(student, teacher, data.x_test),
                         "train_seconds": e.seconds, "train_energy_j": e.joules})
            save_cached(name, {"row": rows[-1], "history": hist})
            print(f"[{arm} seed {seed}] test_acc {test_acc:.4f}", flush=True)

    df = pd.DataFrame(rows)
    write_csv(df, "distillation_runs.csv")
    allc = pd.concat(curves)
    write_csv(allc, "distillation_curves.csv")

    student = SmallCNN()
    lat1, lat256 = latency_ms(student, 1, 200), latency_ms(student, 256, 30)
    t1, t256 = latency_ms(teacher, 1, 200), latency_ms(teacher, 256, 30)
    summary = []
    for name, model, lat_1, lat_256, g in [("teacher (BigCNN)", teacher, t1, t256, None),
                                           ("student, plain CE", student, lat1, lat256, df[df.arm == "plain"]),
                                           ("student, distilled", student, lat1, lat256, df[df.arm == "distilled"])]:
        summary.append({"model": name, "params": n_params(model), "macs": macs(model),
                        "size_kb": dense_size(model) / 1024,
                        "test_acc_mean": teacher_acc if g is None else g.test_acc.mean(),
                        "test_acc_std": 0.0 if g is None else g.test_acc.std(ddof=1),
                        "test_acc_min": teacher_acc if g is None else g.test_acc.min(),
                        "test_acc_max": teacher_acc if g is None else g.test_acc.max(),
                        "agreement_with_teacher": 1.0 if g is None else g.agreement_with_teacher.mean(),
                        "latency_b1_p50_ms": lat_1["p50_ms"], "latency_b1_p95_ms": lat_1["p95_ms"],
                        "latency_b256_p50_ms": lat_256["p50_ms"],
                        "train_seconds_mean": float("nan") if g is None else g.train_seconds.mean(),
                        "train_energy_j_mean": float("nan") if g is None else g.train_energy_j.mean()})
    sm = pd.DataFrame(summary)
    write_csv(sm, "distillation_summary.csv")
    paired = df.pivot(index="seed", columns="arm", values="test_acc")
    paired["gain"] = paired.distilled - paired.plain
    write_csv(paired.reset_index(), "distillation_paired.csv")
    print(df.to_string(index=False, float_format="%.4f"))
    print(sm.to_string(index=False, float_format="%.4f"))
    print(paired.to_string(float_format="%.4f"))

    fig, (l, r) = plt.subplots(1, 2, figsize=(11, 4))
    for arm, color in [("plain", "C0"), ("distilled", "C1")]:
        g = allc[allc.arm == arm].groupby("epoch").val_acc
        m, lo, hi = g.mean(), g.min(), g.max()
        l.plot(m.index, m, "o-", color=color, label=f"student, {arm} (mean of {len(SEEDS)} seeds)")
        l.fill_between(m.index, lo, hi, color=color, alpha=0.2)
    l.axhline(teacher_acc, color="grey", ls="--", label="teacher (test)")
    l.set_xlabel("epoch")
    l.set_ylabel("validation accuracy")
    l.set_title("Student training curves (band = min-max over seeds)")
    l.legend(fontsize=8)
    for i, arm in enumerate(["plain", "distilled"]):
        g = df[df.arm == arm]
        r.scatter([i] * len(g), g.test_acc, color=f"C{i}", zorder=3)
        r.bar(i, g.test_acc.mean(), color=f"C{i}", alpha=0.4)
    for seed in SEEDS:
        r.plot([0, 1], paired.loc[seed, ["plain", "distilled"]], "k-", lw=0.7, alpha=0.5)
    r.axhline(teacher_acc, color="grey", ls="--", label="teacher")
    r.set_xticks([0, 1], ["plain CE", f"distilled (T={T:g}, a={ALPHA})"])
    lo = min(df.test_acc.min(), teacher_acc)
    r.set_ylim(lo - 0.01, max(df.test_acc.max(), teacher_acc) + 0.005)
    r.set_ylabel("test accuracy")
    r.set_title("Test accuracy per seed (lines pair the same seed)")
    r.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "distillation.png", dpi=130)
