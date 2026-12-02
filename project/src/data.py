"""Project data pipeline: Speech Commands v0.02 -> validated, split, log-mel features for 12-class keyword spotting.

Steps (Lab 4 practice: config-driven, validated, hashed, reproducible):
 1. Download the archive once (git-ignored) and record its SHA-256.
 2. Read the .tar.gz as a stream, one pass, never extracted to 105k small files. Every clip is decoded and validated
    (16 kHz, mono, 16-bit, <= 1 s), zero-padded to 1 s, hashed (MD5 of the samples, to find duplicate recordings),
    turned into a 40 x 98 log-mel and appended as float16 to a raw feature file on disk, so RAM stays small.
 3. Split with the official validation_list.txt / testing_list.txt (train = everything else). The lists are built
    from a hash of the speaker ID, so each speaker sits in one split; this is checked, not assumed.
 4. Per split: every keyword clip; "unknown" = a seeded random sample of the 25 other words, sized unknown_share of
    the split's keyword count; "silence" = 1 s crops from the background-noise recordings at a random gain in
    [0, 1], sized silence_share, cut only from the split's own time slice of each noise file.
 5. Save per split: float16 features, int64 labels and a manifest CSV; the per-band mean/std of the training
    features; a validation report; the class counts.
"""

import hashlib
import io
import tarfile
import time
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile

from common import LogMel, load_config, path, set_seeds, write_json

CHUNK = 1024


def classes(cfg) -> list[str]:
    return list(cfg["dataset"]["keywords"]) + ["silence", "unknown"]


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def download(cfg) -> None:
    dst = path(cfg["dataset"]["archive"])
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    have = tmp.stat().st_size if tmp.exists() else 0  # resume an interrupted download with an HTTP Range request
    req = urllib.request.Request(cfg["dataset"]["url"], headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as r:
        if have and r.status != 206:  # server ignored the range: start over
            have = 0
        total = have + int(r.headers.get("Content-Length", 0))
        print(f"download from {have / 2**30:.2f} of {total / 2**30:.2f} GB", flush=True)
        last = have
        with open(tmp, "ab" if have else "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                have += len(chunk)
                if have - last >= total / 20:
                    last = have
                    print(f"download {have / total:.0%}", flush=True)
    if total and have != total:
        raise IOError(f"download incomplete: {have} of {total} bytes; rerun to resume")
    tmp.rename(dst)


def scan(cfg, feat_file, extractor) -> tuple[pd.DataFrame, dict, dict, dict]:
    """One streaming pass over the archive. Returns the clip manifest, the split lists, the background-noise audio
    and the validation counters."""
    sr = cfg["dataset"]["sample_rate"]
    rows, lists, noise, issues = [], {}, {}, Counter()
    buf = []

    def flush(out):
        if buf:
            with torch.inference_mode():
                feats = extractor(torch.from_numpy(np.stack(buf)))
            out.write(feats.squeeze(1).numpy().astype(np.float16).tobytes())
            buf.clear()

    t0 = time.perf_counter()
    with tarfile.open(path(cfg["dataset"]["archive"]), "r|gz") as tar, open(feat_file, "wb") as out:
        for m in tar:
            if not m.isfile():
                continue
            name = m.name.removeprefix("./")
            if name in ("validation_list.txt", "testing_list.txt"):
                lists[name] = set(tar.extractfile(m).read().decode().split())
                continue
            if not name.endswith(".wav"):
                continue
            rate, audio = wavfile.read(io.BytesIO(tar.extractfile(m).read()))
            word, fname = name.split("/")
            if word == "_background_noise_":
                noise[fname] = audio.astype(np.float32) / 32768.0
                continue
            if rate != sr:
                issues["wrong_sample_rate"] += 1
                continue
            if audio.ndim != 1:
                issues["not_mono"] += 1
                continue
            if audio.dtype != np.int16:
                issues["not_int16"] += 1
                continue
            if len(audio) > sr:
                issues["longer_than_1s"] += 1
                continue
            if len(audio) < sr:
                issues["shorter_than_1s_padded"] += 1
            x = np.zeros(sr, np.float32)
            x[:len(audio)] = audio.astype(np.float32) / 32768.0
            if np.abs(x).max() == 0:
                issues["all_zero_audio"] += 1
            rows.append({"path": name, "word": word, "speaker": fname.split("_nohash_")[0], "n_samples": len(audio),
                         "md5": hashlib.md5(audio.tobytes()).hexdigest(), "row": len(rows)})
            buf.append(x)
            if len(buf) == CHUNK:
                flush(out)
            if len(rows) % 10000 == 0:
                print(f"scanned {len(rows):,} clips, {time.perf_counter() - t0:.0f}s", flush=True)
        flush(out)
    return pd.DataFrame(rows), lists, noise, issues


def silence_clips(noise: dict, split_idx: int, fractions, n: int, sr: int, rng) -> np.ndarray:
    """n random 1 s crops, random gain in [0, 1], from the split's time slice of the noise recordings."""
    bounds = np.cumsum([0] + list(fractions))
    pieces = []
    for audio in noise.values():
        a, b = int(bounds[split_idx] * len(audio)), int(bounds[split_idx + 1] * len(audio))
        if b - a > sr:
            pieces.append(audio[a:b])
    out = np.zeros((n, sr), np.float32)
    for i in range(n):
        p = pieces[rng.integers(len(pieces))]
        s = rng.integers(len(p) - sr)
        out[i] = p[s:s + sr] * rng.uniform(0, 1)
    return out


def main():
    cfg = load_config()
    ds, fcfg = cfg["dataset"], cfg["features"]
    set_seeds(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    rng = np.random.default_rng(cfg["seed"])
    out_dir, res_dir = path(ds["out_dir"]), path(cfg["output"]["results"])
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    names = classes(cfg)

    download(cfg)
    t0 = time.perf_counter()
    archive_hash = sha256(path(ds["archive"]))
    print(f"archive sha256 {archive_hash} ({time.perf_counter() - t0:.0f}s)", flush=True)

    extractor = LogMel(ds["sample_rate"], **fcfg).eval()
    feat_file = out_dir / "all_clips_logmel_f16.bin"
    t0 = time.perf_counter()
    df, lists, noise, issues = scan(cfg, feat_file, extractor)
    scan_s = time.perf_counter() - t0
    n_mels, frames = fcfg["n_mels"], 1 + (ds["sample_rate"] - fcfg["win_length"]) // fcfg["hop_length"]
    feats = np.memmap(feat_file, np.float16, "r", shape=(len(df), n_mels, frames))
    print(f"{len(df):,} clips, {len(noise)} noise files, scan {scan_s:.0f}s, issues {dict(issues)}", flush=True)

    # ---- split and checks
    val_list, test_list = lists["validation_list.txt"], lists["testing_list.txt"]
    df["split"] = np.where(df.path.isin(test_list), "test", np.where(df.path.isin(val_list), "val", "train"))
    speakers = {s: set(df[df.split == s].speaker) for s in ("train", "val", "test")}
    dup = df[df.duplicated("md5", keep=False)]
    dup_cross = dup.groupby("md5").split.nunique().gt(1).sum()
    checks = {
        "archive_sha256": archive_hash,
        "wav_files_read": int(len(df) + sum(issues[k] for k in issues if k not in
                                            ("shorter_than_1s_padded", "all_zero_audio"))),
        "expected_wav_files": ds["expected_wav_files"],
        "clips_kept": int(len(df)),
        "issues": dict(issues),
        "noise_files": {k: round(len(v) / ds["sample_rate"], 1) for k, v in noise.items()},
        "lists_disjoint": not (val_list & test_list),
        "list_entries_missing_from_archive": int(len((val_list | test_list) - set(df.path))),
        "speakers_per_split": {k: len(v) for k, v in speakers.items()},
        "speakers_shared_train_val": len(speakers["train"] & speakers["val"]),
        "speakers_shared_train_test": len(speakers["train"] & speakers["test"]),
        "speakers_shared_val_test": len(speakers["val"] & speakers["test"]),
        "duplicate_audio_groups": int(dup.md5.nunique()),
        "duplicate_audio_groups_across_splits": int(dup_cross),
        "words": int(df.word.nunique()),
        "keywords_missing": sorted(set(ds["keywords"]) - set(df.word)),
    }
    if ds["expected_wav_files"]:
        checks["wav_count_matches"] = checks["wav_files_read"] == ds["expected_wav_files"]  # utterances, noise excluded

    # ---- build the 12-class splits
    counts, label_of = [], {w: i for i, w in enumerate(ds["keywords"])}
    for k, split in enumerate(("train", "val", "test")):
        part = df[df.split == split]
        kw = part[part.word.isin(ds["keywords"])]
        others = part[~part.word.isin(ds["keywords"])]
        n_unk = int(round(ds["unknown_share"] * len(kw)))
        n_sil = int(round(ds["silence_share"] * len(kw)))
        unk = others.iloc[rng.permutation(len(others))[:n_unk]]
        sel = pd.concat([kw, unk])
        x_sel = np.asarray(feats[np.sort(sel.row.values)])
        sel = sel.sort_values("row")
        labels = np.array([label_of.get(w, names.index("unknown")) for w in sel.word], np.int64)
        sil_audio = silence_clips(noise, k, ds["noise_split"], n_sil, ds["sample_rate"], rng)
        with torch.inference_mode():
            x_sil = torch.cat([extractor(torch.from_numpy(sil_audio[i:i + CHUNK]))
                               for i in range(0, n_sil, CHUNK)]).squeeze(1).numpy().astype(np.float16)
        x = np.concatenate([x_sel, x_sil])
        y = np.concatenate([labels, np.full(n_sil, names.index("silence"), np.int64)])
        manifest = pd.concat([sel.assign(label=labels, source="clip")[["path", "word", "speaker", "label", "source"]],
                              pd.DataFrame({"path": "-", "word": "_silence_", "speaker": "-",
                                            "label": names.index("silence"), "source": "noise crop"}, index=range(n_sil))])
        np.savez(out_dir / f"{split}.npz", x=x, y=y)
        manifest.to_csv(out_dir / f"{split}_manifest.csv", index=False)
        if split == "train":
            s1, s2 = np.zeros(x.shape[1]), np.zeros(x.shape[1])  # per-band mean/std, chunked (no float32 copy)
            for i in range(0, len(x), 4096):
                c = x[i:i + 4096].astype(np.float64)
                s1 += c.sum((0, 2))
                s2 += (c ** 2).sum((0, 2))
            n = len(x) * x.shape[2]
            mean = s1 / n
            write_json({"mean": mean.tolist(), "std": np.sqrt(s2 / n - mean ** 2).tolist()}, out_dir / "train_stats.json")
        c = Counter(y.tolist())
        counts += [{"split": split, "class": names[i], "count": c.get(i, 0)} for i in range(len(names))]
        print(f"{split}: {len(y):,} samples ({len(kw):,} keyword, {n_unk:,} unknown of {len(others):,}, "
              f"{n_sil:,} silence)", flush=True)
        checks[f"{split}_features_sha256"] = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
        checks[f"{split}_has_nan_or_inf"] = bool(not np.isfinite(x.astype(np.float32)).all())

    del feats
    feat_file.unlink()  # the all-clip feature file is only an intermediate
    counts = pd.DataFrame(counts)
    counts.pivot(index="class", columns="split", values="count").loc[names, ["train", "val", "test"]] \
        .reset_index().to_csv(res_dir / "class_counts.csv", index=False)
    words = df.groupby(["word", "split"]).size().unstack(fill_value=0)[["train", "val", "test"]]
    words.reset_index().to_csv(res_dir / "word_counts_raw.csv", index=False)
    checks["scan_seconds"] = round(scan_s, 1)
    write_json(checks, res_dir / "data_validation.json")
    print(pd.Series({k: v for k, v in checks.items() if not isinstance(v, dict)}).to_string())


if __name__ == "__main__":
    main()
