"""Train the fp32 DS-CNN keyword-spotting baseline and write metrics.json (project milestone, Lab 8 Task 6).

Adam with cosine decay, batch 128, seeded; augmentation = random time shift of +-100 ms (rolling the log-mel frames,
zero-filled). The checkpoint with the best validation accuracy is kept and evaluated once on the test split.
Logged to MLflow (params, per-epoch metrics, final metrics, model file). metrics.json records the proposal's success
metrics (top-1 accuracy, per-class recall) and deployment measurements (parameters, MACs, file size, and 1-thread
batch-1 latency of the feature extraction and of the model, p50/p95 over 1,000 test clips).
"""

import json
import time

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import torch.nn.functional as F

from common import DSCNN, LogMel, count_macs, load_config, path, set_seeds, write_json
from data import classes


def load_split(out_dir, split):
    """Features stay float16 in memory (half the RAM: ~300 MB for train); batches are converted to float32."""
    d = np.load(out_dir / f"{split}.npz")
    return torch.from_numpy(d["x"]).unsqueeze(1), torch.from_numpy(d["y"])


def time_shift(x: torch.Tensor, max_frames: int, gen: torch.Generator) -> torch.Tensor:
    """Roll each clip by a random number of frames in [-max, max]; frames rolled in from the edge are set to the
    clip's minimum (log-mel of silence) rather than wrapped around."""
    if max_frames == 0:
        return x
    shifts = torch.randint(-max_frames, max_frames + 1, (len(x),), generator=gen)
    out = torch.empty_like(x)
    floor = x.amin(dim=(1, 2, 3), keepdim=True)
    t = x.shape[-1]
    for s in shifts.unique().tolist():
        idx = (shifts == s).nonzero().squeeze(1)
        rolled = torch.roll(x[idx], s, dims=-1)
        if s > 0:
            rolled[..., :s] = floor[idx]
        elif s < 0:
            rolled[..., t + s:] = floor[idx]
        out[idx] = rolled
    return out


@torch.inference_mode()
def predict(model, x, batch=1000):
    model.eval()
    return torch.cat([model(x[i:i + batch].float()) for i in range(0, len(x), batch)])


def latency(fn, inputs, warmup=20) -> dict:
    for i in range(warmup):
        fn(inputs[i % len(inputs)])
    t = []
    for inp in inputs:
        t0 = time.perf_counter()
        fn(inp)
        t.append(time.perf_counter() - t0)
    t = np.array(t) * 1e3
    return {"p50_ms": round(float(np.median(t)), 4), "p95_ms": round(float(np.percentile(t, 95)), 4)}


def main():
    cfg = load_config()
    tr, ds = cfg["training"], cfg["dataset"]
    set_seeds(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    names = classes(cfg)
    out_dir, res_dir = path(ds["out_dir"]), path(cfg["output"]["results"])
    res_dir.mkdir(parents=True, exist_ok=True)
    x_tr, y_tr = load_split(out_dir, "train")
    x_va, y_va = load_split(out_dir, "val")
    x_te, y_te = load_split(out_dir, "test")
    stats = json.loads((out_dir / "train_stats.json").read_text())
    print(f"train {len(y_tr):,}  val {len(y_va):,}  test {len(y_te):,}", flush=True)

    model = DSCNN(len(names), cfg["model"]["channels"], cfg["model"]["blocks"], cfg["features"]["n_mels"])
    model.mean.copy_(torch.tensor(stats["mean"]).view(1, 1, -1, 1))
    model.std.copy_(torch.tensor(stats["std"]).view(1, 1, -1, 1))
    n_params = sum(p.numel() for p in model.parameters())
    macs = count_macs(model, (1, 1, cfg["features"]["n_mels"], x_tr.shape[-1]))
    print(f"DSCNN {n_params:,} parameters, {macs / 1e6:.2f} M MACs per clip", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    steps = tr["epochs"] * ((len(y_tr) + tr["batch_size"] - 1) // tr["batch_size"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator().manual_seed(cfg["seed"])
    ckpt = path(cfg["output"]["model"])
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    # Resumable: full training state after every epoch (git-ignored). A stopped run continues from the last epoch
    # with the same optimizer, scheduler, shuffle generator and MLflow run; delete the file to start over.
    state_file = path(cfg["output"]["results"]).parent / "checkpoints" / "last.pt"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    history, best, start, train_s_before, run_id = [], -1.0, 1, 0.0, None
    if state_file.exists():
        st = torch.load(state_file)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        gen.set_state(st["generator"])
        torch.set_rng_state(st["torch_rng"])
        history, best, train_s_before, run_id = st["history"], st["best"], st["train_seconds"], st["mlflow_run_id"]
        start = st["epoch"] + 1
        print(f"resuming after epoch {st['epoch']} (best val_acc {best:.4f})", flush=True)

    mlflow.set_tracking_uri(path(cfg["mlflow"]["tracking_uri"]).as_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else cfg["mlflow"]["run_name"]) as run:
        if run_id is None:
            mlflow.log_params({"seed": cfg["seed"], **{f"training.{k}": v for k, v in tr.items()},
                               **{f"model.{k}": v for k, v in cfg["model"].items()},
                               **{f"features.{k}": v for k, v in cfg["features"].items()},
                               "dataset.version": ds["version"], "params": n_params, "macs": macs})
        t_train = time.perf_counter()
        for epoch in range(start, tr["epochs"] + 1):
            model.train()
            t0, total, correct, n = time.perf_counter(), 0.0, 0, 0
            for idx in torch.randperm(len(y_tr), generator=gen).split(tr["batch_size"]):
                xb, yb = time_shift(x_tr[idx].float(), tr["time_shift_frames"], gen), y_tr[idx]
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                total += loss.item() * len(yb)
                correct += (logits.argmax(1) == yb).sum().item()
                n += len(yb)
            val_logits = predict(model, x_va)
            row = {"epoch": epoch, "train_loss": total / n, "train_acc": correct / n,
                   "val_loss": F.cross_entropy(val_logits, y_va).item(),
                   "val_acc": (val_logits.argmax(1) == y_va).float().mean().item(),
                   "lr": sched.get_last_lr()[0], "epoch_seconds": time.perf_counter() - t0}
            history.append(row)
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            if row["val_acc"] > best:
                best = row["val_acc"]
                torch.save(model.state_dict(), ckpt)
            tmp = state_file.with_suffix(".tmp")
            torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(), "generator": gen.get_state(),
                        "torch_rng": torch.get_rng_state(), "history": history, "best": best,
                        "train_seconds": train_s_before + time.perf_counter() - t_train,
                        "mlflow_run_id": run.info.run_id}, tmp)
            tmp.replace(state_file)  # never a half-written checkpoint
            print(f"epoch {epoch}/{tr['epochs']}  train_loss {row['train_loss']:.4f}  train_acc {row['train_acc']:.4f}  "
                  f"val_loss {row['val_loss']:.4f}  val_acc {row['val_acc']:.4f}  {row['epoch_seconds']:.1f}s",
                  flush=True)
        train_s = train_s_before + time.perf_counter() - t_train

        model.load_state_dict(torch.load(ckpt))
        best_epoch = max(history, key=lambda r: r["val_acc"])["epoch"]
        pred = predict(model, x_te).argmax(1)
        cm = np.zeros((len(names), len(names)), np.int64)
        np.add.at(cm, (y_te.numpy(), pred.numpy()), 1)
        recall = {names[i]: round(float(cm[i, i] / cm[i].sum()), 4) for i in range(len(names))}
        precision = {names[i]: round(float(cm[i, i] / max(cm[:, i].sum(), 1)), 4) for i in range(len(names))}
        test_acc = float((pred == y_te).float().mean())
        val_acc = float((predict(model, x_va).argmax(1) == y_va).float().mean())

        # deployment measurements, 1 thread, batch 1 (the proposal's edge setting)
        torch.set_num_threads(1)
        front = LogMel(ds["sample_rate"], **cfg["features"]).eval()
        rng = np.random.default_rng(cfg["seed"])
        audio = [torch.from_numpy(rng.standard_normal((1, ds["sample_rate"])).astype(np.float32) * 0.1)
                 for _ in range(50)]
        clips = [x_te[i:i + 1].float() for i in rng.permutation(len(x_te))[:1000]]
        with torch.inference_mode():
            lat_feat = latency(front, audio * 20)
            lat_model = latency(model.eval(), clips)
            lat_both = latency(lambda a: model(front(a)), audio * 20)
        torch.set_num_threads(cfg["threads"])

        keywords = ds["keywords"]
        metrics = {
            "model": "DS-CNN fp32 baseline", "dataset": f"Speech Commands {ds['version']}, 12 classes",
            "split_sizes": {"train": len(y_tr), "val": len(y_va), "test": len(y_te)},
            "test_accuracy": round(test_acc, 4), "val_accuracy_best": round(val_acc, 4), "best_epoch": best_epoch,
            "epochs": tr["epochs"],
            "per_class_recall": recall, "per_class_precision": precision,
            "min_keyword_recall": min(recall[k] for k in keywords),
            "params": n_params, "macs_per_clip": macs,
            "file_size_bytes": ckpt.stat().st_size,
            "latency_1thread_b1_ms": {"log_mel_features": lat_feat, "model": lat_model, "features_plus_model": lat_both},
            "train_seconds": round(train_s, 1),
            "targets": {"test_accuracy_ge_0.90": test_acc >= 0.90,
                        "every_keyword_recall_ge_0.80": min(recall[k] for k in keywords) >= 0.80,
                        "latency_le_50ms": lat_both["p95_ms"] <= 50, "size_le_5MB": ckpt.stat().st_size <= 5 * 2**20},
            "seed": cfg["seed"], "torch": torch.__version__,
        }
        write_json(metrics, path(cfg["output"]["metrics"]))
        np.savetxt(res_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",", header=",".join(names), comments="")
        import pandas as pd
        pd.DataFrame(history).to_csv(res_dir / "history.csv", index=False, float_format="%.5f")
        mlflow.log_metrics({"test_accuracy": test_acc, "min_keyword_recall": metrics["min_keyword_recall"],
                            "latency_features_plus_model_p50_ms": lat_both["p50_ms"],
                            "file_size_bytes": metrics["file_size_bytes"], "train_seconds": train_s})
        mlflow.log_artifact(str(path(cfg["output"]["metrics"])))
        mlflow.log_artifact(str(ckpt))

        fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5))
        h = pd.DataFrame(history)
        a.plot(h.epoch, h.train_acc, "o-", ms=3, label="train (augmented)")
        a.plot(h.epoch, h.val_acc, "o-", ms=3, label="validation")
        a.axvline(best_epoch, color="grey", ls=":", label=f"best epoch {best_epoch}")
        a.set_xlabel("epoch")
        a.set_ylabel("accuracy")
        a.set_title("DS-CNN baseline training")
        a.legend()
        norm = cm / cm.sum(1, keepdims=True)
        im = b.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        b.set_xticks(range(len(names)), names, rotation=45, ha="right")
        b.set_yticks(range(len(names)), names)
        for i in range(len(names)):
            for j in range(len(names)):
                if cm[i, j]:
                    b.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                           color="white" if norm[i, j] > 0.5 else "black")
        b.set_xlabel("predicted")
        b.set_ylabel("true")
        b.set_title(f"Test confusion matrix (accuracy {test_acc:.2%})")
        fig.colorbar(im, ax=b, fraction=0.046)
        fig.tight_layout()
        fig.savefig(res_dir / "baseline.png", dpi=130)
        mlflow.log_artifact(str(res_dir / "baseline.png"))
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("per_class_precision",)}, indent=1))


if __name__ == "__main__":
    main()
