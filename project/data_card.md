# Data card: Speech Commands v0.02 (12-class keyword spotting)

## Source
- **Origin:** Google Speech Commands, version 0.02 (Warden, P. 2018, *Speech Commands: A Dataset for
  Limited-Vocabulary Speech Recognition*, arXiv:1804.03209). One-second utterances of 35 words, recorded through a
  browser by volunteers on their own devices and microphones.
- **File:** `speech_commands_v0.02.tar.gz` from `http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz`.
  It is 2.26 GB, kept in `data/` (git-ignored), and never extracted: `src/data.py` reads it as a stream.
- **Archive SHA-256:** `af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58`. It is recorded on
  every run in `results/data_validation.json`, so a changed archive is detected.

## License
- **Creative Commons Attribution 4.0 (CC BY 4.0).** Use requires citing Warden (2018).

## Content

| | Count |
|---|---|
| Utterance clips (.wav, 16 kHz, mono, 16-bit) | **105,829** (matches the published count) |
| Words | 35. The 10 keywords have ~3,800–4,000 clips each; the other words have ~1,600–4,000 |
| Speakers | 2,618 (identified by the hash prefix of each file name) |
| Background-noise recordings | 6 (white, pink, running tap, exercise bike, dishes, "dude miaowing"; 60–95 s each) |
| Clips shorter than 1 s | 10,435 (9.9 %), zero-padded at the end to 16,000 samples |

## Task definition: 12 classes
The 10 keywords (`yes no up down left right on off stop go`), plus *silence* and *unknown*. This is the standard
recipe of the TensorFlow reference implementation, scaled per split:
- **unknown:** a seeded random sample of the 25 non-keyword words, 10 % of the split's keyword count. Using all of
  them would make *unknown* about 60 % of the data and inflate accuracy.
- **silence:** 1 s crops from the background-noise recordings at a random gain in [0, 1], 10 % of the keyword count.
  Each noise file is cut **by time** (the first 80 % for train, the next 10 % for validation, the last 10 % for
  test), so no stretch of noise appears in two splits.

| Split | Keyword clips | Unknown (sampled from) | Silence | **Total** | Speakers |
|---|---|---|---|---|---|
| train | 30,769 | 3,077 (54,074) | 3,077 | **36,923** | 2,112 |
| val | 3,703 | 370 (6,278) | 370 | **4,443** | 256 |
| test | 4,074 | 407 (6,931) | 407 | **4,888** | 250 |

The classes are close to balanced (2,948–3,228 training samples each, `results/class_counts.csv`). Raw counts per
word and split are in `results/word_counts_raw.csv`.

## Splits
The official `validation_list.txt` and `testing_list.txt` are used, and train is everything else. The dataset
authors assign a speaker to a split by hashing the speaker ID, so all clips of one person sit in one split. The
model is therefore tested on **unseen speakers**. The pipeline checks this rather than assuming it:

| Check | Result |
|---|---|
| Validation and testing lists disjoint | ✅ |
| List entries missing from the archive | 0 |
| Speakers shared train/val, train/test, val/test | 0 / 0 / 0 |
| Groups of byte-identical recordings | 1,540 (the same audio submitted more than once) |
| … of which span two splits (leakage) | **0** |
| Wrong sample rate, not mono, not 16-bit, longer than 1 s | 0 |
| NaN or Inf in features | none |

## Features
Each clip becomes a log-mel spectrogram, computed in `src/common.py: LogMel` with plain `torch.stft` plus a
filterbank matmul, so the front end can be exported to ONNX:
- 40 mel bands (20–7,600 Hz, HTK formula);
- 30 ms Hann window, 10 ms hop, no padding → **40 × 98** per clip;
- `log(mel + 1e-6)`.

Features are stored as float16 (`data/speech_commands_features/{train,val,test}.npz`, about 360 MB in total), and
each split's SHA-256 is recorded. Normalization (per-band mean and standard deviation from the **training split
only**) is stored inside the model as buffers, so the model takes raw log-mel input.

## Known limitations and risks
- **Recording conditions are not those of the target device.** Volunteers recorded through laptop and phone browsers
  in quiet rooms. A real always-on device sees far-field speech, reverberation and continuous noise.
- **Speakers.** There are no demographic labels, so accuracy per accent, age or gender cannot be checked. The
  speaker-disjoint split only shows generalization to new people *from the same population*.
- **Label noise.** Clips were not checked one by one: some are cut off, quiet, or contain a different word. The
  10 % of clips shorter than 1 s are padded with digital silence, which never occurs in live audio.
- **Silence is synthetic.** It is cut from only 6 noise recordings; real silence varies far more.
- **The unknown class is a sample.** It covers 25 words only and is subsampled, so the false-accept rate on
  arbitrary speech is not measured.
