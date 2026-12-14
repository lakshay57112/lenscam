"""FER+ labels joined to the FER-2013 pixels.

FER+ (github.com/microsoft/FERPlus) had 10 people relabel every FER-2013 face, which fixes a lot
of FER-2013's wrong labels and adds an 8th emotion, contempt. Microsoft ships only the votes, so
the pixels still come from the original FER-2013 csv:

    fer2013.csv      emotion,pixels,Usage     35,887 rows (Kaggle "deadskull7/fer2013", or the
                                              challenge's icml_face_data.csv)
    fer2013new.csv   Usage,Image name,neutral,happiness,...,contempt,unknown,NF   (same 35,887 rows)

Row i of one file is row i of the other. Splits follow the original challenge:
Training -> train, PublicTest -> val, PrivateTest -> test.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

# Vote columns in fer2013new.csv, and the names LensCam shows for the first 8.
VOTE_COLUMNS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt",
                "unknown", "NF"]
LABELS = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear", "contempt"]
SPLITS = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}
N_EMOTIONS = len(LABELS)


def vote_distribution(votes: list[float], mode: str) -> np.ndarray | None:
    """Turn 10 vote counts into a distribution over the 8 emotions, or None to drop the face.

    A port of `_process_data` in FERPlus/src/ferplus.py (Barsoum et al., 2016):
      - votes of 1 are treated as noise and removed;
      - "majority": one-hot on the emotion with more than half the votes, else dropped;
      - "crossentropy": keep the top emotions (at most 3) until they hold 75% of the votes,
        as a soft target; dropped if they hold half the votes or less.
    Faces where "unknown" or "not a face" wins are dropped in both modes.
    """
    raw = [v if v >= 2 else 0.0 for v in votes]
    total = sum(raw)
    if total <= 0:
        return None
    emotion = [0.0] * len(raw)

    if mode == "majority":
        top = max(raw)
        if top <= 0.5 * total:
            return None
        emotion[int(np.argmax(raw))] = top
    elif mode == "crossentropy":
        kept, count, valid = 0.0, 0, True
        while kept < 0.75 * total and count < 3 and valid:
            top = max(raw)
            for i in range(len(raw)):
                if raw[i] == top:
                    emotion[i] = top
                    raw[i] = 0.0
                    kept += top
                    count += 1
                    if i >= N_EMOTIONS:  # unknown / not a face tied for the top votes
                        valid = False
                        if sum(emotion) > top:  # real emotions came first: keep them, drop this one
                            emotion[i] = 0.0
                            count -= 1
                        break
        if sum(emotion) <= 0.5 * total or count > 3:
            return None
    else:
        raise ValueError(f"unknown mode {mode!r}")

    if int(np.argmax(emotion)) >= N_EMOTIONS:
        return None
    dist = np.asarray(emotion[:N_EMOTIONS], dtype=np.float32)
    return dist / dist.sum()


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [n.strip() for n in reader.fieldnames]
        return list(reader)


def load_ferplus(fer_csv: Path, ferplus_csv: Path, train_mode: str = "crossentropy") -> dict:
    """{"train"|"val"|"test": (x uint8 [N,48,48,1], y float32 [N,8])}.

    Train targets use `train_mode` (soft labels by default); val and test always use majority
    labels, like the FER+ paper, so accuracy is measured against one clear answer per face.
    """
    pixels_rows, vote_rows = _rows(fer_csv), _rows(ferplus_csv)
    if len(pixels_rows) != len(vote_rows):
        raise ValueError(f"{fer_csv.name} has {len(pixels_rows)} rows but {ferplus_csv.name} has "
                         f"{len(vote_rows)}: they must be the same FER-2013 release")
    mismatched = sum(a["Usage"].strip() != b["Usage"].strip() for a, b in zip(pixels_rows, vote_rows))
    if mismatched:
        raise ValueError(f"{mismatched} rows have a different Usage in the two files: they are not "
                         "in the same order, so the labels would land on the wrong faces")

    out: dict[str, tuple[list, list]] = {s: ([], []) for s in SPLITS.values()}
    for pix, vote in zip(pixels_rows, vote_rows):
        if not vote["Image name"].strip():  # Microsoft removed this face
            continue
        split = SPLITS[vote["Usage"].strip()]
        mode = train_mode if split == "train" else "majority"
        dist = vote_distribution([float(vote[c]) for c in VOTE_COLUMNS], mode)
        if dist is None:
            continue
        face = np.asarray(pix["pixels"].split(), dtype=np.uint8)
        if face.size != 48 * 48:
            raise ValueError(f"expected 2304 pixels per face, got {face.size}")
        out[split][0].append(face.reshape(48, 48, 1))
        out[split][1].append(dist)
    return {s: (np.stack(x), np.stack(y)) for s, (x, y) in out.items()}
