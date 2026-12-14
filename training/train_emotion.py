"""Train LensCam's emotion CNN and export it for TensorFlow.js.

Two datasets, both 48x48 grayscale faces:

  FER+ (recommended): FER-2013's faces relabelled by 10 people each, 8 emotions.
      python train_emotion.py --fer-csv data/fer2013.csv --ferplus-csv data/fer2013new.csv

  FER-2013 image folders (Kaggle "msambare/fer2013"), 7 emotions, one noisy label per face:
      python train_emotion.py --data data/fer2013          # train/ and test/ inside

Writes the browser model to web/models/emotion/ and the evaluation to training/results/.
On a GPU it trains in mixed precision; the exported model is always float32.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
import tensorflow as tf  # noqa: E402
from keras import layers  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, f1_score  # noqa: E402

from export_tfjs import export_sequential  # noqa: E402
from ferplus import load_ferplus  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SIZE = 48
ARCHS = {
    # (filters per block, convs per block, dense units)
    "base": ([32, 64, 128, 256], 2, 128),   # the first LensCam model, 1.2M parameters
    "wide": ([64, 128, 256, 256], 2, 256),  # 2.4M parameters, still real-time in the browser
}


# ---------- data ----------

def load_folders(data_dir: Path, val_split: float, seed: int) -> tuple[dict, list[str]]:
    """FER-2013 image folders -> {"train"|"val"|"test": (x uint8, one-hot y)}."""
    labels = sorted(p.name for p in (data_dir / "train").iterdir() if p.is_dir())

    def read(split: str):
        xs, ys = [], []
        for i, label in enumerate(labels):
            for path in sorted((data_dir / split / label).iterdir()):
                img = Image.open(path).convert("L").resize((SIZE, SIZE))
                xs.append(np.asarray(img, dtype=np.uint8)[..., None])
                ys.append(i)
        return np.stack(xs), np.eye(len(labels), dtype=np.float32)[ys]

    x, y = read("train")
    order = np.random.default_rng(seed).permutation(len(x))
    n_val = int(len(x) * val_split)
    val, train = order[:n_val], order[n_val:]
    return {"train": (x[train], y[train]), "val": (x[val], y[val]), "test": read("test")}, labels


def sample_weights(y: np.ndarray, cap: float) -> tuple[np.ndarray, np.ndarray]:
    """Square-root inverse class frequency, capped, so rare emotions count more without
    swamping the loss. Returns per-sample weights and per-class weights."""
    counts = np.bincount(y.argmax(1), minlength=y.shape[1]).astype(float)
    per_class = np.minimum(np.sqrt(counts.sum() / (len(counts) * np.maximum(counts, 1))), cap)
    return per_class[y.argmax(1)].astype(np.float32), per_class


def augmenter() -> keras.Sequential:
    # Training batches only: mirror, tilt, shift, zoom and relight, roughly how webcam faces
    # differ from FER faces.
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.06),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomZoom((-0.1, 0.15)),
        layers.RandomContrast(0.3),
        layers.RandomBrightness(0.2, value_range=(0.0, 1.0)),
    ], name="augment")


def cutout(x: tf.Tensor, size: int = 14, p: float = 0.5) -> tf.Tensor:
    """Grey out a random square on half the faces, so the model can't lean on one region
    (a hand, glasses or a shadow over the mouth shouldn't flip the answer)."""
    b = tf.shape(x)[0]
    cy = tf.random.uniform([b, 1, 1, 1], 0, SIZE)
    cx = tf.random.uniform([b, 1, 1, 1], 0, SIZE)
    yy = tf.reshape(tf.range(SIZE, dtype=tf.float32), [1, SIZE, 1, 1])
    xx = tf.reshape(tf.range(SIZE, dtype=tf.float32), [1, 1, SIZE, 1])
    hit = (tf.abs(yy - cy) < size / 2) & (tf.abs(xx - cx) < size / 2) & (tf.random.uniform([b, 1, 1, 1]) < p)
    return tf.where(hit, tf.constant(0.5, x.dtype), x)


def make_dataset(x, y, w, batch: int, train: bool, seed: int):
    ds = tf.data.Dataset.from_tensor_slices((x, y, w) if w is not None else (x, y))
    if train:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch, drop_remainder=train)

    def scale(*t):
        return (tf.cast(t[0], tf.float32) / 255.0, *t[1:])

    ds = ds.map(scale, num_parallel_calls=tf.data.AUTOTUNE)
    if train:
        aug = augmenter()

        def augment(xb, *rest):
            return (cutout(tf.clip_by_value(aug(xb, training=True), 0.0, 1.0)), *rest)

        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


# ---------- model ----------

def build_model(n_classes: int, arch: str) -> keras.Sequential:
    widths, convs, dense = ARCHS[arch]
    stack: list = [keras.Input((SIZE, SIZE, 1), name="face")]
    for b, filters in enumerate(widths, start=1):
        for c in range(1, convs + 1):
            stack += [
                layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{b}_{c}"),
                layers.BatchNormalization(name=f"bn{b}_{c}"),
                layers.Activation("relu", name=f"relu{b}_{c}"),
            ]
        stack += [layers.MaxPooling2D(name=f"pool{b}"), layers.Dropout(0.25, name=f"drop{b}")]
    stack += [
        layers.GlobalAveragePooling2D(name="gap"),
        layers.Dense(dense, use_bias=False, name="fc"),
        layers.BatchNormalization(name="bn_fc"),
        layers.Activation("relu", name="relu_fc"),
        layers.Dropout(0.5, name="drop_fc"),
        # float32 output keeps the softmax stable under mixed precision
        layers.Dense(n_classes, activation="softmax", dtype="float32", name="emotion"),
    ]
    return keras.Sequential(stack, name="lenscam_emotion_cnn")


# ---------- evaluation ----------

def predict_with_flip(model, x: np.ndarray, batch: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Plain predictions, and the average of each face and its mirror image (what the app does)."""
    xf = x.astype(np.float32) / 255.0
    plain = model.predict(xf, batch_size=batch, verbose=0)
    mirrored = model.predict(xf[:, :, ::-1], batch_size=batch, verbose=0)
    return plain, (plain + mirrored) / 2


def plot_curves(history: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in [(axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")]:
        ax.plot(history[key], label="train")
        ax.plot(history[f"val_{key}"], label="validation")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, labels: list[str], dataset: str, path: Path) -> None:
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels, yticklabels=labels,
                cbar=False, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Emotion CNN on the {dataset} test set (row-normalised)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------- main ----------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("data (give --data, or both FER+ files)")
    src.add_argument("--data", type=Path, help="FER-2013 image folders: train/ and test/ inside")
    src.add_argument("--fer-csv", type=Path, help="the original fer2013.csv (pixels)")
    src.add_argument("--ferplus-csv", type=Path, help="fer2013new.csv from github.com/microsoft/FERPlus")
    p.add_argument("--arch", choices=sorted(ARCHS), default="wide")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3, help="peak learning rate (AdamW, cosine decay)")
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--class-weight-cap", type=float, default=3.0, help="1 turns class weighting off")
    p.add_argument("--patience", type=int, default=15, help="stop after this many epochs without a better val accuracy")
    p.add_argument("--val-split", type=float, default=0.1, help="FER-2013 folders only")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-mixed-precision", action="store_true")
    p.add_argument("--model-out", type=Path, default=ROOT / "web" / "models" / "emotion")
    p.add_argument("--results-out", type=Path, default=ROOT / "training" / "results")
    p.add_argument("--quick", action="store_true", help="a few batches only, to check the pipeline")
    args = p.parse_args()

    if args.fer_csv and args.ferplus_csv:
        from ferplus import LABELS
        splits, labels, dataset = load_ferplus(args.fer_csv, args.ferplus_csv), LABELS, "FER+"
    elif args.data:
        splits, labels = load_folders(args.data, args.val_split, args.seed)
        dataset = "FER-2013"
    else:
        p.error("give --data, or both --fer-csv and --ferplus-csv")

    keras.utils.set_random_seed(args.seed)
    gpu = bool(tf.config.list_physical_devices("GPU"))
    mixed = gpu and not args.no_mixed_precision
    if mixed:
        keras.mixed_precision.set_global_policy("mixed_float16")
    args.results_out.mkdir(parents=True, exist_ok=True)

    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = splits["train"], splits["val"], splits["test"]
    if args.quick:
        x_tr, y_tr, x_va, y_va, x_te, y_te = x_tr[:256], y_tr[:256], x_va[:128], y_va[:128], x_te[:128], y_te[:128]
    n = len(labels)
    w_tr, per_class = sample_weights(y_tr, args.class_weight_cap)
    train_counts = np.bincount(y_tr.argmax(1), minlength=n)
    print(f"{dataset}: {len(x_tr):,} train / {len(x_va):,} val / {len(x_te):,} test faces on "
          f"{'GPU' + (' (mixed precision)' if mixed else '') if gpu else 'CPU'}")
    print("training faces per emotion:", dict(zip(labels, train_counts.tolist())))
    print("class weights:", {labels[i]: round(float(w), 2) for i, w in enumerate(per_class)})

    batch = min(args.batch, len(x_tr))
    train = make_dataset(x_tr, y_tr, w_tr, batch, train=True, seed=args.seed)
    val = make_dataset(x_va, y_va, None, 512, train=False, seed=args.seed)
    epochs = 1 if args.quick else args.epochs
    steps = max(1, len(x_tr) // batch) * epochs
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=args.lr / 20, decay_steps=steps, alpha=0.01,
        warmup_target=args.lr, warmup_steps=min(steps // 10, 3 * max(1, len(x_tr) // batch)))

    model = build_model(n, args.arch)
    model.compile(optimizer=keras.optimizers.AdamW(schedule, weight_decay=args.weight_decay),
                  loss=keras.losses.CategoricalCrossentropy(), metrics=["accuracy"])
    print(f"architecture {args.arch}: {model.count_params():,} parameters")

    callbacks = [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=args.patience,
                                               restore_best_weights=True, verbose=1)]
    start = time.time()
    hist = model.fit(train, validation_data=val, epochs=epochs, callbacks=callbacks, verbose=2)
    minutes = (time.time() - start) / 60

    # Rebuild in float32 for evaluation and export, so the numbers match what the browser runs.
    keras.mixed_precision.set_global_policy("float32")
    final = build_model(n, args.arch)
    final.set_weights(model.get_weights())

    y_true = y_te.argmax(1)
    plain, flipped = predict_with_flip(final, x_te)
    acc_single = float((plain.argmax(1) == y_true).mean())
    y_pred = flipped.argmax(1)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    majority = float(np.bincount(y_true, minlength=n).max() / len(y_true))
    report = classification_report(y_true, y_pred, labels=list(range(n)), target_names=labels, digits=3,
                                   zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n)))
    print(report)
    print(f"test accuracy {acc:.3f} with mirror averaging ({acc_single:.3f} without), macro F1 {macro_f1:.3f}, "
          f"always-guess-majority baseline {majority:.3f}")

    plot_curves(hist.history, args.results_out / "training_curves.png")
    plot_confusion(cm, labels, dataset, args.results_out / "confusion_matrix.png")
    (args.results_out / "classification_report.txt").write_text(report)
    metrics = {
        "dataset": dataset,
        "train_images": int(len(x_tr)),
        "test_images": int(len(x_te)),
        "labels": labels,
        "test_accuracy": round(acc, 4),
        "test_accuracy_single_pass": round(acc_single, 4),
        "test_macro_f1": round(macro_f1, 4),
        "majority_class_baseline": round(majority, 4),
        "test_faces_per_emotion": dict(zip(labels, np.bincount(y_true, minlength=n).tolist())),
        "per_class_recall": {labels[i]: round(float(cm[i, i] / max(cm[i].sum(), 1)), 4) for i in range(n)},
        "architecture": args.arch,
        "parameters": int(final.count_params()),
        "epochs_run": len(hist.history["loss"]),
        "best_epoch": int(np.argmax(hist.history["val_accuracy"])) + 1,
        "best_val_accuracy": round(float(max(hist.history["val_accuracy"])), 4),
        "training_minutes": round(minutes, 1),
        "device": ("GPU, mixed precision" if mixed else "GPU") if gpu else "CPU",
        "quick_run": bool(args.quick),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
    }
    (args.results_out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # The Keras model too (not committed), so it can be fine-tuned later, e.g. on your own webcam faces.
    final.save(args.results_out / "emotion_cnn.keras")

    # Browser model + labels, then a few samples so TensorFlow.js can be checked against Keras.
    export_sequential(final, args.model_out, {
        "labels": labels, "input_size": SIZE, "input": "48x48 grayscale face, values 0-1",
        "dataset": dataset, "test_accuracy": metrics["test_accuracy"], "test_macro_f1": metrics["test_macro_f1"],
        "trained": date.today().isoformat(),
    })
    x_sample = x_te[:8].astype(np.float32) / 255.0
    expected = final(x_sample, training=False).numpy()
    (args.results_out / "parity_samples.json").write_text(json.dumps(
        {"inputs": x_sample.round(6).tolist(), "expected": expected.tolist()}))
    print(f"saved the browser model to {args.model_out} and results to {args.results_out}")


if __name__ == "__main__":
    main()
