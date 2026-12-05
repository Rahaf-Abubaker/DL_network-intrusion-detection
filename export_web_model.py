"""
Export the trained models for the web page in docs/ (hosted on GitHub Pages).

The web page runs the model inside the visitor's browser, so it needs the model's numbers in a
format JavaScript can read. This script reads the files saved by the notebook's Deployment section
(no TensorFlow needed) and writes:
  docs/model.json     - preprocessing settings + the weights used to classify a connection,
                        and the background records for the SHAP explanation of the original model
  docs/test_data.csv  - the NSL-KDD test records the page lets you load

It then recalculates the test accuracy with exactly the same math the web page uses, so you can
check it matches the notebook.

Needs: numpy, pandas, h5py, joblib, scikit-learn     Run:  python export_web_model.py
"""
import io
import json
import shutil
import zipfile
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
DOCS = ROOT / "docs"
MODEL_FILES = {
    "Original Model": "original_model.keras",
    "Hyperparameter-Tuned Model": "tuned_model.keras",
}
SUPPORTED_ACTIVATIONS = {"relu", "linear", "softmax", "sigmoid", "tanh"}

# SHAP settings of the notebook's explainability cell (the page explains the original model only)
SEED = 42
SHAP = {"model": "Original Model", "background_size": 100, "nsamples": 2000, "num_features": 10}


def short_float(x):
    """float32 weight -> decimal with 9 significant digits (keeps float32 precision, smaller file)."""
    return float(f"{float(x):.9g}")


def layer_name(layer):
    return layer.get("name") or layer["config"]["name"]


def parent_layers(layer):
    """Names of the layers feeding into `layer`, read from the saved Keras config."""
    parents = []
    for node in layer.get("inbound_nodes", []):
        for arg in node.get("args", []):
            for tensor in arg if isinstance(arg, list) else [arg]:
                if isinstance(tensor, dict) and "keras_history" in tensor.get("config", {}):
                    parents.append(tensor["config"]["keras_history"][0])
    return parents


def load_classifier(path, input_size):
    """Read the layers on the path input -> 'classification' output from a .keras file.

    The decoder is skipped: it only rebuilds the input and is not needed to predict the class."""
    with zipfile.ZipFile(path) as z:
        config = json.loads(z.read("config.json"))
        weights_file = z.read("model.weights.h5")

    layers = config["config"]["layers"]
    by_name = {layer_name(L): L for L in layers}

    # Keras stores the weights of the n-th Dense layer under layers/dense, layers/dense_1, ...
    dense = [L for L in layers if L["class_name"] == "Dense"]
    with h5py.File(io.BytesIO(weights_file), "r") as h5:
        weights = {}
        for i, L in enumerate(dense):
            key = "dense" if i == 0 else f"dense_{i}"
            weights[layer_name(L)] = (h5[f"layers/{key}/vars/0"][()], h5[f"layers/{key}/vars/1"][()])

    # Walk back from the classification output to the input
    chain, current = [], "classification"
    while by_name[current]["class_name"] != "InputLayer":
        parents = parent_layers(by_name[current])
        if by_name[current]["class_name"] != "Dense" or len(parents) != 1:
            raise ValueError(f"Unexpected layer on the classification path: {current}")
        chain.append(current)
        current = parents[0]
    chain.reverse()

    exported, size = [], input_size
    for name in chain:
        W, b = weights[name]
        activation = by_name[name]["config"]["activation"]
        if activation not in SUPPORTED_ACTIVATIONS:
            raise ValueError(f"Activation '{activation}' in layer {name} is not supported by the web page")
        if W.shape != (size, by_name[name]["config"]["units"]) or b.shape != (W.shape[1],):
            raise ValueError(f"Weights of layer {name} have an unexpected shape {W.shape}")
        exported.append({
            "activation": activation,
            "W": [[short_float(v) for v in row] for row in W],
            "b": [short_float(v) for v in b],
        })
        size = W.shape[1]

    # Training settings shown on the page (if they were saved with the model)
    compile_config = config.get("compile_config") or {}
    learning_rate = (compile_config.get("optimizer") or {}).get("config", {}).get("learning_rate")
    # rounded because it is stored as float32 (0.001 -> 0.0010000000474974513)
    info = {"learning_rate": float(f"{learning_rate:.6g}") if isinstance(learning_rate, (int, float)) else None}
    return exported, info


def encode(records, inputs):
    """Same preprocessing as the notebook, written the way the web page does it."""
    X = np.zeros((len(records), len(inputs)))
    for i, spec in enumerate(inputs):
        if spec[0] == "num":
            X[:, i] = (records[spec[1]].to_numpy(dtype=float) - spec[2]) / spec[3]
        else:
            X[:, i] = (records[spec[1]].astype(str).to_numpy() == spec[2]).astype(float)
    return X


def predict(layers, X):
    """Same calculation as the web page: Dense layers + activations."""
    h = X
    for L in layers:
        h = h @ np.array(L["W"]) + np.array(L["b"])
        if L["activation"] == "relu":
            h = np.maximum(h, 0)
        elif L["activation"] == "softmax":
            e = np.exp(h - h.max(axis=1, keepdims=True))
            h = e / e.sum(axis=1, keepdims=True)
        elif L["activation"] == "sigmoid":
            h = 1 / (1 + np.exp(-h))
        elif L["activation"] == "tanh":
            h = np.tanh(h)
    return h


def shap_background(features):
    """The notebook's SHAP background as raw records: shap.sample(x_train, 100, random_state=42).

    x_train is the training part of train_test_split(xtr, ytr, test_size=0.2, random_state=42,
    stratify=ytr), and shap.sample keeps the first 100 rows of sklearn.utils.shuffle(x_train)."""
    train = pd.read_csv(ROOT / "train_data.csv")
    xtr, ytr = train.drop(columns=["class"]), train["class"]
    x_train_raw, _, _, _ = train_test_split(xtr, ytr, test_size=0.2, random_state=SEED, stratify=ytr)
    rows = shuffle(np.arange(len(x_train_raw)), n_samples=SHAP["background_size"], random_state=SEED)
    background = x_train_raw.iloc[rows][features]
    return [[v.item() if hasattr(v, "item") else v for v in row] for row in background.itertuples(index=False)]


def main():
    meta = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
    ohe = joblib.load(ARTIFACTS / "one_hot_encoder.joblib")
    ss = joblib.load(ARTIFACTS / "standard_scaler.joblib")
    le = joblib.load(ARTIFACTS / "label_encoder.joblib")

    categorical = meta["categorical_columns"]
    numerical = meta["numerical_columns"]
    if hasattr(ss, "feature_names_in_") and list(ss.feature_names_in_) != numerical:
        raise ValueError("Scaler columns do not match metadata.json")

    # One entry per model input, in training order:
    #   ["num", feature, mean, scale]  -> (value - mean) / scale
    #   ["cat", feature, category]     -> 1 if the feature equals this category, else 0
    mean, scale = dict(zip(numerical, ss.mean_)), dict(zip(numerical, ss.scale_))
    one_hot = {f"{col}_{cat}": (col, str(cat)) for col, cats in zip(categorical, ohe.categories_) for cat in cats}
    if list(one_hot) != list(ohe.get_feature_names_out(categorical)):
        raise ValueError("One-hot column names do not match the encoder")
    inputs = []
    for name in meta["model_input_columns"]:
        if name in mean:
            inputs.append(["num", name, float(mean[name]), float(scale[name])])
        elif name in one_hot:
            inputs.append(["cat", *one_hot[name]])
        else:
            raise ValueError(f"Model input '{name}' not found in the scaler or the encoder")

    models, details = {}, {}
    for label, file in MODEL_FILES.items():
        models[label], details[label] = load_classifier(ARTIFACTS / file, len(inputs))

    web_model = {
        "features": meta["raw_feature_columns"],
        "categories": {col: [str(c) for c in cats] for col, cats in zip(categorical, ohe.categories_)},
        "inputs": inputs,
        "classes": [str(c) for c in le.classes_],
        "models": {label: {"layers": layers, **details[label]} for label, layers in models.items()},
        "shap": {"model": SHAP["model"], "nsamples": SHAP["nsamples"], "num_features": SHAP["num_features"],
                 "seed": SEED, "background": shap_background(meta["raw_feature_columns"])},
    }
    DOCS.mkdir(exist_ok=True)
    (DOCS / "model.json").write_text(json.dumps(web_model, separators=(",", ":")), encoding="utf-8")
    shutil.copyfile(ROOT / "test_data.csv", DOCS / "test_data.csv")
    print(f"Wrote docs/model.json ({(DOCS / 'model.json').stat().st_size / 1024:.0f} KB) and docs/test_data.csv")

    # Check 1: this preprocessing gives exactly the notebook's model inputs
    test = pd.read_csv(ROOT / "test_data.csv")
    X = encode(test, inputs)
    raw = test[meta["raw_feature_columns"]]
    reference = pd.concat([raw.drop(columns=categorical),
                           pd.DataFrame(ohe.transform(raw[categorical]),
                                        columns=ohe.get_feature_names_out(categorical), index=raw.index)], axis=1)
    reference[numerical] = ss.transform(reference[numerical])
    same = np.allclose(X, reference[meta["model_input_columns"]].to_numpy(dtype=float))
    print("Preprocessing matches the notebook:", same)

    # Check 2: test accuracy with the exported weights (compare with the notebook's results)
    y = le.transform(test["class"])
    for label, layers in models.items():
        correct = int((predict(layers, X).argmax(axis=1) == y).sum())
        print(f"{label:28s} test accuracy {correct / len(y):.4f}  ({correct:,} of {len(y):,} correct)")


if __name__ == "__main__":
    main()
