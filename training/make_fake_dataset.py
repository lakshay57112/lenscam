"""Make a tiny fake dataset so CI can test training and export without downloading anything.
The model trained on it is meaningless.

    python make_fake_dataset.py /tmp/fake_fer             # FER-2013 image folders
    python make_fake_dataset.py /tmp/fake_ferplus --ferplus  # fer2013.csv + fer2013new.csv
"""

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
VOTES = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt", "unknown", "NF"]


def folders(out: Path, rng) -> None:
    for split, count in [("train", 30), ("test", 10)]:
        for i, emotion in enumerate(EMOTIONS):
            folder = out / split / emotion
            folder.mkdir(parents=True, exist_ok=True)
            for k in range(count):
                pixels = (rng.random((48, 48)) * 60 + i * 25).clip(0, 255).astype("uint8")
                Image.fromarray(pixels, "L").save(folder / f"{k}.png")


def ferplus_csvs(out: Path, rng) -> None:
    out.mkdir(parents=True, exist_ok=True)
    usage = ["Training"] * 400 + ["PublicTest"] * 150 + ["PrivateTest"] * 150
    with open(out / "fer2013.csv", "w", newline="") as fp, open(out / "fer2013new.csv", "w", newline="") as fv:
        pix, vote = csv.writer(fp), csv.writer(fv)
        pix.writerow(["emotion", "pixels", "Usage"])
        vote.writerow(["Usage", "Image name", *VOTES])
        for i, u in enumerate(usage):
            label = int(rng.integers(0, 8))
            face = (rng.random(48 * 48) * 60 + label * 25).clip(0, 255).astype(int)
            pix.writerow([label % 7, " ".join(map(str, face)), u])
            votes = [0] * 10
            votes[label] = int(rng.integers(5, 9))
            votes[int(rng.integers(0, 10))] += 10 - sum(votes)
            name = "" if i % 50 == 49 else f"fer{i:07d}.png"  # a few faces removed, like the real file
            vote.writerow([u, name, *votes])


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "fake_fer")
    rng = np.random.default_rng(0)
    ferplus_csvs(target, rng) if "--ferplus" in sys.argv else folders(target, rng)
