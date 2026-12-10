"""Make a tiny FER-2013-shaped folder of random faces, so CI can test training and export
without downloading the real dataset. The model trained on it is meaningless."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def main(out: str) -> None:
    rng = np.random.default_rng(0)
    for split, count in [("train", 30), ("test", 10)]:
        for i, emotion in enumerate(EMOTIONS):
            folder = Path(out) / split / emotion
            folder.mkdir(parents=True, exist_ok=True)
            for k in range(count):
                pixels = (rng.random((48, 48)) * 60 + i * 25).clip(0, 255).astype("uint8")
                Image.fromarray(pixels, "L").save(folder / f"{k}.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fake_fer")
