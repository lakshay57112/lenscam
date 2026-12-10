"""Save a Keras Sequential model in the TensorFlow.js "layers" format.

The official `tensorflowjs` converter does not install with TensorFlow 2.22 / Keras 3,
so this writes the format directly for the layer types LensCam uses:
model.json (topology + weights manifest) and one binary file of float32 weights.
`verify_tfjs_export.mjs` checks that TensorFlow.js gives the same predictions.
"""

from __future__ import annotations

import json
from pathlib import Path

import keras
import numpy as np


def _activation(cfg: dict) -> str:
    act = cfg.get("activation", "linear")
    return act if isinstance(act, str) else act.get("config", {}).get("name", "linear")


def _layer_config(layer: keras.layers.Layer, first: bool, input_shape) -> dict:
    cfg = layer.get_config()
    kind = type(layer).__name__
    out: dict = {"name": layer.name, "trainable": True, "dtype": "float32"}
    if kind == "Conv2D":
        out.update(filters=cfg["filters"], kernel_size=list(cfg["kernel_size"]), strides=list(cfg["strides"]),
                   padding=cfg["padding"], data_format="channels_last", dilation_rate=list(cfg["dilation_rate"]),
                   activation=_activation(cfg), use_bias=cfg["use_bias"])
    elif kind == "BatchNormalization":
        out.update(axis=cfg["axis"] if isinstance(cfg["axis"], int) else cfg["axis"][0],
                   momentum=cfg["momentum"], epsilon=cfg["epsilon"], center=cfg["center"], scale=cfg["scale"])
    elif kind == "Activation":
        out.update(activation=_activation(cfg))
    elif kind in ("MaxPooling2D", "AveragePooling2D"):
        out.update(pool_size=list(cfg["pool_size"]), strides=list(cfg["strides"] or cfg["pool_size"]),
                   padding=cfg["padding"], data_format="channels_last")
    elif kind == "Dropout":
        out.update(rate=cfg["rate"])
    elif kind in ("Flatten", "GlobalAveragePooling2D", "GlobalMaxPooling2D"):
        out.update(data_format="channels_last")
    elif kind == "Dense":
        out.update(units=cfg["units"], activation=_activation(cfg), use_bias=cfg["use_bias"])
    else:
        raise ValueError(f"export_tfjs does not support {kind} layers yet")
    if first:
        out["batch_input_shape"] = [None, *input_shape[1:]]
    return {"class_name": kind, "config": out}


# TensorFlow.js names weights "<layer>/<variable>"; Keras 3 keeps the variable name as its last part.
_WEIGHT_ORDER = {
    "Conv2D": ["kernel", "bias"],
    "Dense": ["kernel", "bias"],
    "BatchNormalization": ["gamma", "beta", "moving_mean", "moving_variance"],
}


def export_sequential(model: keras.Sequential, out_dir: str | Path, extra_meta: dict | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = model.layers
    topology = {
        "class_name": "Sequential",
        "config": {"name": model.name, "layers": [
            _layer_config(layer, i == 0, model.input_shape) for i, layer in enumerate(layers)
        ]},
        "keras_version": "tfjs-layers 4.22 (exported by LensCam)",
        "backend": "tensorflow",
    }

    manifest, blobs = [], []
    for layer in layers:
        kind = type(layer).__name__
        if kind not in _WEIGHT_ORDER:
            assert not layer.weights, f"unexpected weights in {kind}"
            continue
        names = [n for n in _WEIGHT_ORDER[kind]
                 if not (n == "bias" and not layer.get_config().get("use_bias", True))
                 and not (n == "gamma" and not layer.get_config().get("scale", True))
                 and not (n == "beta" and not layer.get_config().get("center", True))]
        values = layer.get_weights()
        assert len(names) == len(values), f"{layer.name}: expected {names}, got {len(values)} arrays"
        for name, value in zip(names, values):
            arr = np.asarray(value, dtype="<f4")
            manifest.append({"name": f"{layer.name}/{name}", "shape": list(arr.shape), "dtype": "float32"})
            blobs.append(arr.tobytes())

    shard = "group1-shard1of1.bin"
    (out_dir / shard).write_bytes(b"".join(blobs))
    model_json = {
        "format": "layers-model",
        "generatedBy": f"keras {keras.__version__}",
        "convertedBy": "LensCam export_tfjs.py",
        "modelTopology": topology,
        "weightsManifest": [{"paths": [shard], "weights": manifest}],
    }
    (out_dir / "model.json").write_text(json.dumps(model_json))
    if extra_meta is not None:
        (out_dir / "labels.json").write_text(json.dumps(extra_meta, indent=2))
    return out_dir / "model.json"
