# 📉 Corporate Bankruptcy Prediction with Recurrent Neural Networks

**Can six years of financial statements reveal that a company is heading for bankruptcy?**
This project turns raw balance-sheet and income-statement figures into a risk score, using a 4-layer GRU network served through an interactive Streamlit app.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%203-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
[![Streamlit](https://img.shields.io/badge/Live%20demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://daebi-bankruptcy-prediction.streamlit.app)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
[![CI](https://github.com/daebi-dev/bankruptcy-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/daebi-dev/bankruptcy-prediction/actions/workflows/ci.yml)

> University team project for a Machine Learning course.

**▶️ [Try the live demo](https://daebi-bankruptcy-prediction.streamlit.app)**, upload one of the sample files from `datasets/` (see [Quickstart](#quickstart)). The app may take a minute to wake up.

![Screenshot of the German-language Streamlit app with CSV upload and manual input](docs/app_screenshot.png)

## Highlights

| | |
|---|---|
| **ROC AUC** | **0.90** (held-out set, project report) |
| **Data** | 78,682 firm-years of US public companies (NYSE / NASDAQ, 1999–2018) |
| **Models compared** | GRU, LSTM, 1D-CNN |
| **Tuning** | Bayesian optimisation with Optuna, 1,000 trials per model |
| **Product** | Web app with CSV upload or manual entry |

## The problem

Bankruptcies are rare and costly. Rarity is what makes them hard to learn: a model that always answers "healthy" is already about 91 % accurate on our evaluation set and catches **zero** failures. So accuracy is the wrong target. We optimised for the **Matthews Correlation Coefficient (MCC)**, which only rewards a model that gets both classes right.

## What the data shows

Companies that later failed drift apart from healthy ones over several years, which is why we model sequences instead of single snapshots.

![Average six-year development of EBITDA (X4), net income (X6), retained earnings (X15) and total liabilities (X17) for alive and failed companies, relative to year 1](docs/warning_signals.png)

*Average development relative to year 1. X4 EBITDA, X6 net income, X15 retained earnings, X17 total liabilities. Axis labels are German ("Jahr" = year).*

About 7 % of the companies in the dataset failed. Company histories range from 1 to 20 years; we kept those with at least six and used the last six.

## Approach

```mermaid
flowchart LR
    A[6 years of<br>financial statements] --> B[Feature engineering<br>64 features per year]
    B --> C[RobustScaler]
    C --> D[4 × GRU, 64 units]
    D --> E[Bankruptcy<br>probability]
    E --> F[Streamlit<br>dashboard]
```

- **Time as a signal.** Each company is a six-year sequence, not a single snapshot.
- **Domain knowledge as features.** 3-year lags and rolling averages, plus the components of the Ohlson O-Score and the Altman Z-Score.
- **Handling class imbalance.** Binary focal loss (γ = 2, α = 0.2) and jitter-based oversampling, which keeps the temporal structure of a sequence intact (unlike plain SMOTE).
- **Outlier-robust scaling.** Extreme values may be exactly the distressed companies, so we scale with median and interquartile range instead of removing them.
- **Regularisation.** Dropout 0.3 and recurrent dropout 0.2.

### Tuning

Sequence lengths from 1 to 20 years were searched first, and six worked best. Optuna then explored feature presets, loss parameters, resampling and architecture, 1,000 trials per model.

![GRU optimisation history over 1,000 Optuna trials](docs/optuna_history_gru.png)

*GRU search. The objective is MCC rescaled to 0–1, so 0.5 equals random guessing.*

## What we learned

- **Scaling mattered most for the GRU**, far more than any architecture choice. For the LSTM it was the loss weight α, for the CNN the ratio features.
- **Hand-crafted features helped less than expected** for the recurrent models. Loss and resampling settings weighed more.
- **Absolute values beat relative changes.** Converting to percentage changes or log differences hurt all three baselines, probably because company size carries information.
- **Undersampling did not help**, while the best configurations all used oversampling (ratio 0.1–0.4).

<details>
<summary>Hyperparameter importance for all three models</summary>

![Hyperparameter importance for LSTM, CNN and GRU](docs/hyperparameter_importance.png)

</details>

## Results

Figures from the project report: final GRU on 526 held-out companies, 45 of them bankrupt.

| Metric | Value |
|---|---|
| ROC AUC | 0.90 |
| Average precision (PR curve) | 0.64 |
| MCC | 0.63 |
| Precision | 0.67 |
| Recall | 0.64 |
| Specificity | 0.97 |
| F1 | 0.66 |

In words: the model finds 29 of 45 bankruptcies while raising only 14 false alarms among 481 healthy companies.

**Reproduction check.** The model shipped in this repository, run on all 5,257 companies with six or more years in the included dataset, reaches ROC AUC 0.875 and MCC 0.45 (265 of 453 bankruptcies found, 355 false alarms). This set overlaps the training data and is not a test result. It is also below the reported figures, a gap we cannot explain without the training code.

**Fixed after submission:** the app never applied the fitted scalers at inference time (they are stored by feature position, the code looked them up by column name). Before the fix, the same check gave ROC AUC 0.77 and MCC 0.10.

**Architecture comparison** (six-year sequences, MCC on the −1 to +1 scale):

| GRU | LSTM | 1D-CNN |
|---|---|---|
| **0.63** | 0.61 | 0.40 |

![Training curves, confusion matrix, probability distribution, ROC and precision-recall curve of the final GRU](docs/model_metrics.png)

## Quickstart

Tested with Python 3.12 on macOS.

```bash
git clone https://github.com/daebi-dev/bankruptcy-prediction.git
cd bankruptcy-prediction
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run frontend/bankruptcy_app.py
```

The model and scalers are loaded relative to the code, so the app starts from any working directory.

**With Docker** (no local Python setup needed):

```bash
docker build -t bankruptcy-prediction .
docker run -p 8501:8501 bankruptcy-prediction
```

Then open http://localhost:8501. The user interface is in German. Then upload one of the sample companies:

| File in `datasets/` | Actual outcome | Model output |
|---|---|---|
| `healthy_C_1.csv` | alive | 2.9 %, no bankruptcy ✅ |
| `bankrupt_C_333.csv` | failed | 72.7 %, bankruptcy ✅ |
| `bankrupt_C_661.csv` | failed | 2.3 %, missed ❌ |

The third one is kept on purpose: the model does not catch every failure. These companies may have been part of the training data, so they demonstrate usage, not performance.

### Deploy to Streamlit Community Cloud

The repository is ready to deploy as is: on [share.streamlit.io](https://share.streamlit.io) choose **Create app**, select this repository and branch `main`, set the main file path to `frontend/bankruptcy_app.py` and pick Python 3.12 under *Advanced settings* (TensorFlow 2.18 has no wheels for newer Python versions). Dependencies come from `requirements.txt`; no secrets are needed.

### Tests

```bash
pip install pytest
pytest -q tests
```

The tests run the three sample companies through the same inference path as the app and check the documented scores, plus the shape of the model input (6 years × 64 features). GitHub Actions runs them on every push, then builds the Docker image and checks that the app answers on its health endpoint.

### Input format

CSV with a `year` column and **six years** of data per company, values in **millions of US dollars**. The dataset does not state its unit; we infer it from the magnitudes (the largest market value is 1,073,390, which is about $1.07 trillion in millions and only about $1.07 billion in thousands).

| Column | Meaning | Column | Meaning |
|---|---|---|---|
| X1 | Current assets | X10 | Total assets |
| X2 | Cost of goods sold | X11 | Long-term debt |
| X3 | Depreciation & amortisation | X12 | EBIT |
| X5 | Inventory | X14 | Current liabilities |
| X6 | Net income | X15 | Retained earnings |
| X7 | Total receivables | X17 | Total liabilities |
| X8 | Market value | X18 | Operating expenses |
| X9 | Net sales | | |

X4, X13 and X16 are not needed as input; the pipeline derives them.

## Project structure

```
├── frontend/
│   ├── bankruptcy_app.py        # Streamlit user interface
│   ├── application_pipeline.py  # preprocessing and inference
│   ├── featfactory.py           # feature engineering
│   ├── bfl.py                   # custom binary focal loss
│   ├── GRU_model.h5             # trained model
│   └── GRU_scalers.pkl          # fitted scalers
├── tests/                       # pytest smoke tests for the inference pipeline
├── datasets/                    # full dataset and three sample companies
├── docs/                        # figures used in this README
├── Dockerfile                   # container image for the Streamlit app
└── .github/workflows/ci.yml     # tests, Docker build and health check
```

This repository contains the **inference application and the trained model**. The training and tuning code is not included; the figures above come from the project report.

## Limitations

Knowing where a model breaks matters as much as its score.

- **Likely optimistic scores.** The reported MCC equals the best of the 1,000 tuning trials (0.814 on the plot's 0–1 scale), so model selection and evaluation do not appear to use separate data. An untouched test set would give a fairer estimate.
- **Young companies are excluded.** Firms with fewer than six years of data were filtered out.
- **Random split by company, not by time.** The dataset authors recommend a chronological split. With our architectures that performed close to random, so the results above should not be read as a forecast for future market regimes.
- **Mixed target.** "Failed" covers both Chapter 7 (liquidation) and Chapter 11 (reorganisation), which look very different financially.
- **No missing-value handling.** Empty fields in the app count as 0.
- **US listed companies only.** Do not apply it to German SMEs without retraining.
- **Not financial advice.** This is a study project.

## Next steps

- Separate, untouched test set and time-based validation
- Drift analysis
- Publish the training pipeline for full reproducibility
- Explainability (e.g. SHAP) for individual predictions

## Data

US company bankruptcy dataset by Lombardo et al., licensed [CC BY 4.0](https://github.com/sowide/bankruptcy_dataset), accessed via [Kaggle](https://www.kaggle.com/datasets/utkarshx27/american-companies-bankruptcy-prediction-dataset). `datasets/american_bankruptcy.csv` is the unmodified dataset; the three sample files are excerpts without the columns X4, X13 and X16.

> Lombardo, G., Pellegrino, M., Adosoglou, G., Cagnoni, S., Pardalos, P. M., & Poggi, A. (2022). Machine Learning for Bankruptcy Prediction in the American Stock Market: Dataset and Benchmarks. *Future Internet, 14*(8), 244. https://doi.org/10.3390/fi14080244

## License

Code and trained model: [MIT](LICENSE), © the project team. The dataset in `datasets/` is not covered by it and keeps its own CC BY 4.0 license (see [Data](#data)).
