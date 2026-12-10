"""Train LensCam's emotion CNN on FER-2013 and export it for TensorFlow.js.

FER-2013 (Kaggle, "msambare/fer2013") unzips to:
    fer2013/train/<emotion>/*.jpg   28,709 faces
    fer2013/test/<emotion>/*.jpg     7,178 faces
with 7 emotions: angry, disgust, fear, happy, neutral, sad, surprise. Faces are 48x48 grayscale.

    python training/train_emotion.py --data path/to/fer2013

Writes the browser model to web/models/emotion/ and the evaluation to training/results/.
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
from sklearn.metrics import classification_report, confusion_matrix, f1_score  # noqa: E402

from export_tfjs import export_sequential  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SIZE = 48


def load_data(data_dir: Path, batch: int, val_split: float, seed: int):
    common = dict(labels="inferred", label_mode="int", color_mode="grayscale",
                  image_size=(SIZE, SIZE), batch_size=batch)
    train_ds, val_ds = keras.utils.image_dataset_from_directory(
        data_dir / "train", validation_split=val_split, subset="both", seed=seed, shuffle=True, **common)
    test_ds = keras.utils.image_dataset_from_directory(data_dir / "test", shuffle=False, **common)
    assert train_ds.class_names == test_ds.class_names, "train and test folders must have the same emotions"
    return train_ds, val_ds, test_ds, train_ds.class_names


def augmenter() -> keras.Sequential:
    # Applied to training batches only. Faces get mirrored, tilted, shifted and zoomed a little,
    # which is roughly how a webcam face differs from a FER-2013 face.
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.2),
    ], name="augment")


def build_model(n_classes: int) -> keras.Sequential:
    stack: list = [keras.Input((SIZE, SIZE, 1), name="face")]
    for b, filters in enumerate([32, 64, 128, 256], start=1):
        for c in (1, 2):
            stack += [
                layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{b}_{c}"),
                layers.BatchNormalization(name=f"bn{b}_{c}"),
                layers.Activation("relu", name=f"relu{b}_{c}"),
            ]
        stack += [layers.MaxPooling2D(name=f"pool{b}"), layers.Dropout(0.25, name=f"drop{b}")]
    stack += [
        layers.GlobalAveragePooling2D(name="gap"),
        layers.Dense(128, use_bias=False, name="fc"),
        layers.BatchNormalization(name="bn_fc"),
        layers.Activation("relu", name="relu_fc"),
        layers.Dropout(0.5, name="drop_fc"),
        layers.Dense(n_classes, activation="softmax", name="emotion"),
    ]
    return keras.Sequential(stack, name="lenscam_emotion_cnn")


def class_weights(ds, n_classes: int, cap: float = 4.0) -> dict[int, float]:
    counts = np.zeros(n_classes)
    for _, y in ds:
        counts += np.bincount(y.numpy(), minlength=n_classes)
    weights = counts.sum() / (n_classes * np.maximum(counts, 1))
    return {i: float(min(w, cap)) for i, w in enumerate(weights)}, counts.astype(int).tolist()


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


def plot_confusion(cm: np.ndarray, labels: list[str], path: Path) -> None:
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels, yticklabels=labels,
                cbar=False, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Emotion CNN on the FER-2013 test set (row-normalised)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="folder that holds train/ and test/")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-out", type=Path, default=ROOT / "web" / "models" / "emotion")
    p.add_argument("--results-out", type=Path, default=ROOT / "training" / "results")
    p.add_argument("--quick", action="store_true", help="a few batches only, to check the pipeline")
    args = p.parse_args()

    keras.utils.set_random_seed(args.seed)
    args.results_out.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds, test_ds, labels = load_data(args.data, args.batch, args.val_split, args.seed)
    n = len(labels)
    weights, train_counts = class_weights(train_ds, n)
    print("emotions:", labels)
    print("training images per emotion:", dict(zip(labels, train_counts)))
    print("class weights:", {labels[i]: round(w, 2) for i, w in weights.items()})

    aug = augmenter()
    scale = lambda x, y: (tf.cast(x, tf.float32) / 255.0, y)  # noqa: E731
    train = (train_ds.map(scale, num_parallel_calls=tf.data.AUTOTUNE)
             .map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE))
    val = val_ds.map(scale, num_parallel_calls=tf.data.AUTOTUNE)
    test = test_ds.map(scale, num_parallel_calls=tf.data.AUTOTUNE)
    epochs = args.epochs
    if args.quick:
        train, val, test, epochs = train.take(3), val.take(2), test.take(2), 1
    train, val, test = (d.prefetch(tf.data.AUTOTUNE) for d in (train, val, test))

    model = build_model(n)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary(print_fn=lambda s: None)
    print(f"parameters: {model.count_params():,}")

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=7, restore_best_weights=True, verbose=1),
    ]
    start = time.time()
    hist = model.fit(train, validation_data=val, epochs=epochs, class_weight=weights, callbacks=callbacks, verbose=2)
    minutes = (time.time() - start) / 60

    # Evaluate on the untouched test set.
    y_true = np.concatenate([y.numpy() for _, y in test])
    probs = model.predict(test, verbose=0)
    y_pred = probs.argmax(axis=1)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    majority = float(np.bincount(y_true, minlength=n).max() / len(y_true))
    report = classification_report(y_true, y_pred, labels=list(range(n)), target_names=labels, digits=3,
                                   zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n)))
    print(report)
    print(f"test accuracy {acc:.3f}, macro F1 {macro_f1:.3f}, always-guess-majority baseline {majority:.3f}")

    plot_curves(hist.history, args.results_out / "training_curves.png")
    plot_confusion(cm, labels, args.results_out / "confusion_matrix.png")
    (args.results_out / "classification_report.txt").write_text(report)
    best_epoch = int(np.argmax(hist.history["val_accuracy"])) + 1
    metrics = {
        "dataset": "FER-2013 (Kaggle msambare/fer2013)",
        "train_images": int(sum(train_counts)),
        "test_images": int(len(y_true)),
        "labels": labels,
        "test_accuracy": round(acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "majority_class_baseline": round(majority, 4),
        "per_class_recall": {labels[i]: round(float(cm[i, i] / max(cm[i].sum(), 1)), 4) for i in range(n)},
        "epochs_run": len(hist.history["loss"]),
        "best_epoch": best_epoch,
        "best_val_accuracy": round(float(max(hist.history["val_accuracy"])), 4),
        "parameters": int(model.count_params()),
        "training_minutes_cpu": round(minutes, 1),
        "quick_run": bool(args.quick),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
    }
    (args.results_out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Keep the Keras model too (not committed) so it can be fine-tuned later, e.g. on your own webcam faces.
    model.save(args.results_out / "emotion_cnn.keras")

    # Browser model + labels, then a few samples so TensorFlow.js can be checked against Keras.
    export_sequential(model, args.model_out, {
        "labels": labels, "input_size": SIZE, "input": "48x48 grayscale face, values 0-1",
        "test_accuracy": metrics["test_accuracy"], "test_macro_f1": metrics["test_macro_f1"],
        "trained": date.today().isoformat(),
    })
    x_sample = np.concatenate([x.numpy() for x, _ in test.take(1)])[:8]
    expected = model(x_sample, training=False).numpy()
    (args.results_out / "parity_samples.json").write_text(json.dumps(
        {"inputs": x_sample.round(6).tolist(), "expected": expected.tolist()}))
    print(f"saved the browser model to {args.model_out} and results to {args.results_out}")


if __name__ == "__main__":
    main()
