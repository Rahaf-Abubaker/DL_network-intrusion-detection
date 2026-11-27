# Autoencoder-Based Anomaly Detection in Network Intrusion Logs

A deep-learning model that classifies network connections from the NSL-KDD dataset as **normal** or **attack (anomaly)**. An autoencoder compresses each connection into a 16-number code and rebuilds it from that code; a classification layer predicts the class from the same code. A web app lets anyone classify a single connection or review the model's results on the whole test set.

**Live demo:** https://rahaf-abubaker.github.io/DL_network-intrusion-detection/

## Dataset

[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) (Canadian Institute for Cybersecurity, University of New Brunswick), an improved version of the KDD Cup 99 intrusion data.

| File | Records | Classes |
|---|---:|---|
| `train_data.csv` (from `KDDTrain+.arff`) | 125,973 | 67,343 normal · 58,630 anomaly |
| `test_data.csv` (from `KDDTest+.arff`) | 22,544 | 9,711 normal · 12,833 anomaly |

Each record has 41 features (for example `duration`, `protocol_type`, `service`, `src_bytes`) and a `class` label. The test file contains attack types that never appear in the training file.

## Model

```
input (122) → Dense 64 (ReLU) → Dense 16 (ReLU, latent code) ─┬→ Dense 64 (ReLU) → reconstruction (122, linear)
                                                              └→ classification (2, softmax)
```

- **Preprocessing:** `protocol_type`, `service` and `flag` one-hot encoded (84 columns); the 38 numeric features standardised, giving 122 inputs.
- **Losses:** Huber loss (δ = 1) for the reconstruction, sparse categorical cross-entropy for the classification, added together. Huber is used instead of mean squared error because a few records have extreme values that MSE would weight heavily.
- **Training:** Adam (learning rate 0.001), batch size 32, up to 30 epochs with early stopping on validation loss (patience 3); 80/20 stratified training/validation split; random seed 42.
- **Tuning:** learning rates 0.001, 0.0005 and 0.0001 compared on validation loss; the best one is evaluated on the test set against the original model.
- **Explainability:** SHAP (KernelExplainer) shows the 10 features that most affected the attack probability for a test record.

## Results (test set, 22,544 records)

| Metric | Original model (lr 0.001) | Tuned model (lr 0.0005) |
|---|---:|---:|
| Accuracy | **0.8042** | 0.7849 |
| Precision (weighted) | 0.8508 | 0.8419 |
| Recall (weighted) | 0.8042 | 0.7849 |
| F1-score (weighted) | 0.8031 | 0.7827 |
| Attacks detected (anomaly recall) | 67.8% | 64% |
| False alarms (normal traffic flagged) | 2.9% | 3% |

- **Reconstruction loss experiment:** Huber improved the original model from 80.04% (MSE) to 80.42% test accuracy.
- **Tuning:** learning rates 0.001 and 0.0005 reached almost the same validation loss (0.0138 vs 0.0134), but 0.0005 generalised worse to the test set, so the original model is the main result.
- **Validation vs test:** test scores are lower than validation scores because the test file contains attack types the model never saw during training.

## Repository structure

```
├── Autoencoder_NSL_Project.ipynb   # full pipeline: preprocessing → model → training → evaluation → tuning → SHAP → saving
├── docs/                                 # the web app published with GitHub Pages
│   ├── index.html                        #   page and user interface
│   ├── nids.js                           #   preprocessing + model calculation in the browser
│   ├── model.json                        #   exported weights and preprocessing settings
│   └── test_data.csv                     #   test records shown in the app
├── export_web_model.py                   # creates docs/model.json from the saved models (no TensorFlow needed)
├── artifacts/                            # saved by the notebook
│   ├── original_model.keras              #   model before tuning
│   ├── tuned_model.keras                 #   model after learning-rate tuning
│   ├── one_hot_encoder.joblib            #   fitted one-hot encoder
│   ├── standard_scaler.joblib            #   fitted scaler
│   ├── label_encoder.joblib              #   class labels
│   └── metadata.json                     #   column order
├── app.py                                # Gradio version of the app (for Colab or running locally)
├── requirements.txt                      # exact library versions used in Colab (Python 3.13)
├── train_data.csv, test_data.csv         # NSL-KDD data
└── KDDTrain+.arff, KDDTest+.arff         # original NSL-KDD files
```

## How to run

### Web app

Open the live demo link above. Everything runs in the browser: the model calculation happens on your device and nothing is uploaded.

To try it on your own computer, serve the `docs` folder (opening `index.html` directly does not work, because browsers block loading local files):

```bash
cd docs
python -m http.server
```

Then open http://localhost:8000.

### Notebook (Google Colab)

1. Open `Autoencoder_NSL_Project.ipynb` in Colab.
2. Put `train_data.csv` and `test_data.csv` in your Google Drive (`MyDrive`). The notebook mounts Drive and reads them from there.
3. **Runtime → Run all.** The Deployment section saves the models and preprocessing objects to `artifacts/`.

### Updating the web app after retraining

1. Copy the new `artifacts/` folder from Colab into this repository.
2. Run `python export_web_model.py`. It rewrites `docs/model.json` and prints the test accuracy, so you can check it matches the notebook.
3. Commit and push. GitHub Pages updates the site automatically.

### Gradio version (optional)

Needs the `artifacts/` folder and the Python version noted in `requirements.txt`.

```bash
pip install -r requirements.txt
python app.py
```

## Deployment

The web app is hosted with **GitHub Pages**: repository **Settings → Pages → Build and deployment → Deploy from a branch**, branch `main`, folder `/docs`. It is a static site, so it is free, never goes to sleep and loads instantly.

## Limitations

- **Binary only:** the labels are `normal` / `anomaly`, so specific attack types are not predicted.
- **Missed attacks:** about a third of the test attacks are classified as normal, mainly attack types that do not appear in the training data.
- **Slightly optimistic validation scores:** the encoder and scaler are fitted on the full training file before the validation split. The test set is not affected.
- **Approximate SHAP values:** SHAP explains the 122 encoded inputs (e.g. `service_http`) and estimates values from samples.
