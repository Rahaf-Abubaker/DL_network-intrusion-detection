"""
Network Intrusion Detection System - web app
============================================
Written by the notebook (Autoencoder_NSL_Project.ipynb, Deployment section). It loads the saved
models and preprocessing objects from artifacts/ and offers two tabs:
  - Check a connection : classify ONE network connection (load a test record and edit any value)
  - Test-set results   : run a model over the whole NSL-KDD test set and compare with the true labels

Run locally:   pip install -r requirements.txt   then   python app.py
"""
import inspect
import json
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

# ------------------------------------------------------------------
# 1. Load the saved models and preprocessing objects
# ------------------------------------------------------------------
MODELS = {
    "Original Model": tf.keras.models.load_model(str(ARTIFACTS / "original_model.keras"), compile=False),
    "Hyperparameter-Tuned Model": tf.keras.models.load_model(str(ARTIFACTS / "tuned_model.keras"), compile=False),
}
ohe = joblib.load(ARTIFACTS / "one_hot_encoder.joblib")
ss = joblib.load(ARTIFACTS / "standard_scaler.joblib")
le = joblib.load(ARTIFACTS / "label_encoder.joblib")
meta = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))

FEATURES = meta["raw_feature_columns"]        # the 41 original features, in dataset order
CATEGORICAL = meta["categorical_columns"]     # protocol_type, service, flag
NUMERICAL = meta["numerical_columns"]         # the 38 scaled features
MODEL_INPUTS = meta["model_input_columns"]    # the 122 model inputs, in training order
CLASSES = [str(c) for c in le.classes_]       # ['anomaly', 'normal']
CATEGORIES = {col: [str(c) for c in cats] for col, cats in zip(CATEGORICAL, ohe.categories_)}
DISPLAY = {"anomaly": "Attack (anomaly)", "normal": "Normal"}

test = pd.read_csv(ROOT / "test_data.csv")    # NSL-KDD test records


# ------------------------------------------------------------------
# 2. Same preprocessing as the notebook, using the saved encoder and scaler (nothing is refitted)
# ------------------------------------------------------------------
def preprocess(raw):
    """Raw records (DataFrame with the 41 feature columns) -> model input array (n, 122)."""
    raw = raw[FEATURES]
    encoded = pd.DataFrame(ohe.transform(raw[CATEGORICAL]),
                           columns=ohe.get_feature_names_out(CATEGORICAL), index=raw.index)
    x = pd.concat([raw.drop(columns=CATEGORICAL), encoded], axis=1)
    x[NUMERICAL] = ss.transform(x[NUMERICAL])
    return x[MODEL_INPUTS].to_numpy(dtype="float32")


X_TEST = preprocess(test)
Y_TEST = le.transform(test["class"])


# ------------------------------------------------------------------
# 3. Tab 1 - classify one connection
# ------------------------------------------------------------------
def load_record(index):
    """Fill the form with test record `index`."""
    if index is None or not 0 <= int(index) < len(test):
        raise gr.Error(f"Choose a record number between 0 and {len(test) - 1}.")
    row = test.iloc[int(index)]
    values = [row[c].item() if hasattr(row[c], "item") else row[c] for c in FEATURES]
    note = (f"Test record {int(index)} · true label: **{DISPLAY[row['class']]}** "
            f"(only valid while the values are unchanged)")
    return values + [note]


def random_record():
    return int(np.random.randint(len(test)))


def verdict_card(kind, title, detail):
    return (f'<div class="verdict {kind}"><div class="verdict-title">{title}</div>'
            f'<div class="verdict-detail">{detail}</div></div>')


IDLE_CARD = verdict_card("idle", "No prediction yet", "Load a record, adjust any values, then press Classify.")


def classify(model_choice, *values):
    """Classify the connection described by the form."""
    if any(v is None or v == "" for v in values):
        raise gr.Error("Please fill in every feature before classifying.")
    record = pd.DataFrame([values], columns=FEATURES)
    _, probabilities = MODELS[model_choice].predict(preprocess(record), verbose=0)
    probs = probabilities[0]
    predicted = CLASSES[int(np.argmax(probs))]
    detail = f"{float(np.max(probs)):.1%} confidence · {model_choice}"
    if predicted == "anomaly":
        card = verdict_card("attack", "⚠️ Attack detected", detail)
    else:
        card = verdict_card("normal", "✅ Normal traffic", detail)
    return card, {DISPLAY[c]: float(p) for c, p in zip(CLASSES, probs)}


# ------------------------------------------------------------------
# 4. Tab 2 - whole test set (the notebook's original GUI function)
# ------------------------------------------------------------------
def predict_test_data(model_choice):
    """Run the chosen model over the whole test set and compare with the actual classes."""
    _, probabilities = MODELS[model_choice].predict(X_TEST, batch_size=2048, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    predicted_labels = le.inverse_transform(predictions)
    actual_labels = le.inverse_transform(Y_TEST)
    accuracy = (predictions == Y_TEST).mean()

    results = pd.DataFrame({
        "Actual Class": actual_labels,
        "Predicted Class": predicted_labels,
        "Result": ["Correct" if a == p else "Incorrect" for a, p in zip(actual_labels, predicted_labels)],
    })
    summary = (
        f"Model: {model_choice}\n"
        f"Test Accuracy: {accuracy * 100:.2f}%\n"
        f"Correct Predictions: {(predictions == Y_TEST).sum()}\n"
        f"Incorrect Predictions: {(predictions != Y_TEST).sum()}\n"
        f"Total Test Records: {len(Y_TEST)}"
    )
    return summary, results


# ------------------------------------------------------------------
# 5. Look and layout
# ------------------------------------------------------------------
# The 41 features in the standard NSL-KDD groups; only the first group starts open
FEATURE_GROUPS = {
    "Basic connection features": [
        "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
        "land", "wrong_fragment", "urgent"],
    "Content features": [
        "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted",
        "num_root", "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
        "is_host_login", "is_guest_login"],
    "Traffic features (last 2 seconds)": [
        "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
        "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate"],
    "Host-based features (last 100 connections to the same host)": [
        "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
        "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"],
}
# Safety net: any feature not listed above gets its own group, so every input appears exactly once
_listed = {c for cols in FEATURE_GROUPS.values() for c in cols}
FEATURE_GROUPS = {name: [c for c in cols if c in FEATURES] for name, cols in FEATURE_GROUPS.items()}
if [c for c in FEATURES if c not in _listed]:
    FEATURE_GROUPS["Other features"] = [c for c in FEATURES if c not in _listed]

THEME = gr.themes.Soft(
    primary_hue="cyan",
    secondary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="#F1F5F9",
    block_background_fill="#FFFFFF",
    block_border_color="#E2E8F0",
    block_label_text_color="#155E75",
    block_shadow="0 1px 3px rgba(15, 23, 42, 0.06)",
    input_background_fill="#FFFFFF",
    button_primary_background_fill="linear-gradient(90deg, #0891B2, #2563EB)",
    button_primary_background_fill_hover="linear-gradient(90deg, #0E7490, #1D4ED8)",
    button_primary_text_color="#FFFFFF",
)

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
.app-header {
    background: linear-gradient(120deg, #0E7490 0%, #2563EB 100%);
    border-radius: 18px; padding: 26px 30px;
    box-shadow: 0 10px 30px rgba(37, 99, 235, 0.18);
}
.app-header h1 { color: #FFFFFF !important; margin: 0 !important; font-size: 28px !important; font-weight: 700 !important; }
.app-header p  { color: #E0F2FE !important; margin: 6px 0 0 !important; font-size: 15px !important; }
.verdict { border-radius: 16px; padding: 22px 18px; text-align: center; transition: all .3s ease; }
.verdict-title  { font-size: 24px; font-weight: 700; }
.verdict-detail { font-size: 14px; margin-top: 6px; opacity: .85; }
.verdict.attack { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
.verdict.normal { background: #F0FDF4; color: #166534; border: 1px solid #BBF7D0; }
.verdict.idle   { background: #F8FAFC; color: #64748B; border: 1px dashed #CBD5E1; }
button { transition: transform .15s ease, box-shadow .15s ease !important; }
button:hover { transform: translateY(-1px); }
"""

HEADER = """
<div class="app-header">
  <h1>🛡️ Network Intrusion Detection System</h1>
  <p>Autoencoder-based classifier trained on NSL-KDD · check a single connection or review the whole test set</p>
</div>
"""

# Gradio 6 takes the title, theme and CSS in launch(); older versions take them in gr.Blocks().
_SETTINGS = {"title": "Network Intrusion Detection System", "theme": THEME, "css": CSS}
_LAUNCH_PARAMS = inspect.signature(gr.Blocks.launch).parameters
BLOCKS_KWARGS = {k: v for k, v in _SETTINGS.items() if k not in _LAUNCH_PARAMS}
LAUNCH_KWARGS = {k: v for k, v in _SETTINGS.items() if k in _LAUNCH_PARAMS}

first = load_record(0)                          # the form starts with test record 0
initial = dict(zip(FEATURES, first[:-1]))

with gr.Blocks(**BLOCKS_KWARGS) as demo:
    gr.HTML(HEADER)
    model_choice = gr.Radio(choices=list(MODELS), value="Original Model", label="Select Model")

    with gr.Tabs():
        # ---------------- Tab 1: classify one connection ----------------
        with gr.Tab("🔍 Check a connection"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    with gr.Row():
                        index_box = gr.Number(label=f"Test record (0 – {len(test) - 1})", value=0,
                                              precision=0, scale=2)
                        load_btn = gr.Button("Load record", scale=1)
                        random_btn = gr.Button("🎲 Random record", scale=1)
                    record_note = gr.Markdown(first[-1])

                    inputs = {}
                    for i, (group, cols) in enumerate(FEATURE_GROUPS.items()):
                        with gr.Accordion(f"{group} ({len(cols)})", open=(i == 0)):
                            for start in range(0, len(cols), 4):          # 4 inputs per row
                                with gr.Row():
                                    for col in cols[start:start + 4]:
                                        if col in CATEGORIES:
                                            inputs[col] = gr.Dropdown(CATEGORIES[col], value=initial[col],
                                                                      label=col, allow_custom_value=True)
                                        else:
                                            inputs[col] = gr.Number(value=initial[col], label=col, minimum=0)

                with gr.Column(scale=2):
                    classify_btn = gr.Button("Classify connection", variant="primary", size="lg")
                    verdict = gr.HTML(IDLE_CARD)
                    confidences = gr.Label(label="Model confidence", num_top_classes=len(CLASSES))
            form = [inputs[c] for c in FEATURES]       # same order as the model pipeline expects

        # ---------------- Tab 2: whole test set ----------------
        with gr.Tab("📊 Test-set results"):
            run_btn = gr.Button("Run on the whole test set", variant="primary")
            summary = gr.Textbox(label="Model Performance", lines=5)
            table = gr.Dataframe(label="Test Dataset Predictions")

    load_btn.click(load_record, inputs=index_box, outputs=form + [record_note])
    random_btn.click(random_record, outputs=index_box).then(
        load_record, inputs=index_box, outputs=form + [record_note])
    classify_btn.click(classify, inputs=[model_choice] + form, outputs=[verdict, confidences])
    run_btn.click(predict_test_data, inputs=model_choice, outputs=[summary, table])


def launch(**kwargs):
    """Start the app, passing the look-and-feel settings to whichever place this Gradio version expects."""
    return demo.launch(**LAUNCH_KWARGS, **kwargs)


if __name__ == "__main__":
    launch()
