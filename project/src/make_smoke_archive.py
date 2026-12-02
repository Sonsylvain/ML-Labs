"""Build a small synthetic archive with the Speech Commands v0.02 layout, for PROJECT_SMOKE checks only.

Each word is a tone at its own frequency plus noise, from 12 fake speakers; speakers are assigned to the
validation/testing lists by a hash, like the real dataset. Includes a clip shorter than 1 s, a stereo clip (must be
rejected), a duplicate recording and two background-noise files.
"""

import hashlib
import io
import sys
import tarfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

WORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go", "bed", "cat", "happy", "wow"]
SR = 16000


def wav_bytes(audio, sr=SR) -> bytes:
    b = io.BytesIO()
    wavfile.write(b, sr, audio)
    return b.getvalue()


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    t = np.arange(SR) / SR
    files, val, test = {}, [], []
    for w_i, word in enumerate(WORDS):
        for spk in range(12):
            speaker = f"{spk:08x}"
            for k in range(2):
                a = 0.3 * np.sin(2 * np.pi * (300 + 180 * w_i) * t) + 0.05 * rng.standard_normal(SR)
                name = f"{word}/{speaker}_nohash_{k}.wav"
                files[name] = wav_bytes((a * 32767).astype(np.int16))
                bucket = int(hashlib.sha1(speaker.encode()).hexdigest(), 16) % 4
                (val if bucket == 0 else test if bucket == 1 else []).append(name)
    files["yes/short000_nohash_0.wav"] = wav_bytes((0.2 * rng.standard_normal(SR // 2) * 32767).astype(np.int16))
    files["no/stereo00_nohash_0.wav"] = wav_bytes((0.1 * rng.standard_normal((SR, 2)) * 32767).astype(np.int16))
    files["up/dupe0000_nohash_0.wav"] = files["up/00000000_nohash_0.wav"]
    for n in ("white_noise.wav", "pink_noise.wav"):
        files[f"_background_noise_/{n}"] = wav_bytes((0.3 * rng.standard_normal(SR * 30) * 32767).astype(np.int16))
    files["validation_list.txt"] = "\n".join(val).encode()
    files["testing_list.txt"] = "\n".join(test).encode()
    files["README.md"] = b"synthetic smoke archive"
    with tarfile.open(out / "speech_commands_v0.02.tar.gz", "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo("./" + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    print(f"{len(files)} files, val {len(val)}, test {len(test)} -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
