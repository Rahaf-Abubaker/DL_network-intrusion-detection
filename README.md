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
input (122 features)
  → Dense 64, ReLU
  → Dense 16, ReLU  (latent code)
      ├→ Dense 64, ReLU → reconstruction (122, linear)
      └→ classification (2, softmax)
```

- **Preprocessing:** `protocol_type`, `service` and `flag` one-hot encoded (84 columns); the 38 numeric features standardised, giving 122 inputs. The training file is split into training and validation sets first, and the encoder, scaler and label encoder are fitted on the training split only, so no information from the validation or test data leaks into training.
- **Losses:** Huber loss (δ = 1) for the reconstruction, sparse categorical cross-entropy for the classification. The total loss is 0.5 × reconstruction + 1.0 × classification, so training focuses on telling normal traffic from attacks. Huber is used instead of mean squared error because a few records have extreme values that MSE would weight heavily.
- **Training:** Adam (learning rate 0.001), batch size 32, up to 30 epochs with early stopping on validation loss (patience 3); 80/20 stratified training/validation split; random seed 42.
- **Tuning:** learning rates 0.0003, 0.0006 and 0.0001 compared on validation loss; the best one (0.0003) is evaluated on the test set against the original model.
- **Explainability:** SHAP (KernelExplainer) shows the 10 features that most affected the original model's attack probability for a test record. The web app runs the same calculation in the browser for any connection.

## Results (test set, 22,544 records)

| Metric | Original model (lr 0.001) | Tuned model (lr 0.0003) |
|---|---:|---:|
| Accuracy | **0.8042** | 0.7830 |
| Precision (weighted) | 0.8438 | 0.8331 |
| Recall (weighted) | 0.8042 | 0.7830 |
| F1-score (weighted) | 0.8037 | 0.7813 |
| Attacks detected (anomaly recall) | 69.0% | 65.1% |
| False alarms (normal traffic flagged) | 4.5% | 4.3% |

- **Loss weighting:** with equal loss weights the original model reached 79.39% test accuracy; weighting the reconstruction loss by 0.5 gives 80.42%.
- **Reconstruction loss experiment:** in an earlier version (encoder and scaler fitted before the validation split, equal loss weights), Huber improved the original model from 80.04% (MSE) to 80.42% test accuracy.
- **Tuning:** 0.0003 reached the lowest validation loss of the three learning rates tried (0.0115, vs 0.0117 for 0.0006 and 0.0154 for 0.0001), but it scored lower than the original model on the test set (78.30% vs 80.42%), so the original model is the main result.
- **Validation vs test:** test scores are lower than validation scores because the test file contains attack types the model never saw during training.

## Repository structure

```
├── Autoencoder_NSL_Project.ipynb  # full pipeline: training, evaluation, tuning, SHAP
├── docs/                          # the web app (GitHub Pages)
│   ├── index.html                 #   page and user interface
│   ├── nids.js                    #   preprocessing, model calculation and SHAP in the browser
│   ├── model.json                 #   exported weights, preprocessing settings, SHAP background
│   └── test_data.csv              #   test records shown in the app
├── export_web_model.py            # creates docs/model.json from the saved models
├── artifacts/                     # saved by the notebook
│   ├── original_model.keras       #   model before tuning
│   ├── tuned_model.keras          #   model after learning-rate tuning
│   ├── one_hot_encoder.joblib     #   fitted one-hot encoder
│   ├── standard_scaler.joblib     #   fitted scaler
│   ├── label_encoder.joblib       #   class labels
│   └── metadata.json              #   column order
├── app.py                         # Gradio version of the interface (testing in Colab)
├── requirements.txt               # library versions used in Colab (Python 3.13)
├── train_data.csv, test_data.csv  # NSL-KDD data
└── KDDTrain+.arff, KDDTest+.arff  # original NSL-KDD files
```

## How to run

### Web app

Open the live demo link above. Everything runs in the browser: the model calculation happens on your device and nothing is uploaded. In **Check a connection**, *Explain this prediction* shows which features pushed the original model towards attack or normal (SHAP with the notebook's settings).

### Notebook (Google Colab)

1. Open `Autoencoder_NSL_Project.ipynb` in Colab.
2. Put `train_data.csv` and `test_data.csv` in your Google Drive (`MyDrive`). The notebook mounts Drive and reads them from there.
3. **Runtime → Run all.** The Deployment section saves the models and preprocessing objects to `artifacts/`.

`app.py` is an alternative version of the interface built with Gradio, used for testing in Colab.

## Deployment

The web app is a static site hosted on **GitHub Pages**: free, always online, and the model runs in the visitor's browser.

## Limitations

- **Binary only:** the labels are `normal` / `anomaly`, so specific attack types are not predicted.
- **Missed attacks:** about a third of the test attacks are classified as normal, mainly attack types that do not appear in the training data.
- **Approximate SHAP values:** SHAP explains the 122 encoded inputs (e.g. `service_http`) and estimates values from random samples, so the web app's values can differ slightly from the notebook's.
