# Experimental Data and Model Archives

[Release downloads](https://github.com/AMLagent-Lab/AMLagent/releases/tag/v1.0.0) · [Checksums](SHA256SUMS) · [Sources and processing notes](NOTICE.txt) · [Data license](CDLA-Sharing-1.0.txt)

The payment records are simulated data from [IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), published by Erik Altman and colleagues. See [Realistic Synthetic Financial Transactions for Anti-Money Laundering Models](https://arxiv.org/abs/2306.16424) for the generation method. The original and transformed data are distributed under **CDLA-Sharing-1.0**. The archives contain public synthetic data and project experiment outputs only.

| Dataset | Transactions | Flagged transactions | Purpose |
|---|---:|---:|---|
| [HI-Small](https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/HI-Small.zip) | 5,078,345 | 5,177 | High-incidence scenario with known patterns |
| [LI-Small](https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/LI-Small.zip) | 6,924,049 | 3,565 | Low-incidence scenario with known patterns |
| [HI-research](https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/HI-research.zip) | 1,048,575 | 615 | Account model selection and report generation described here |
| [Included sample](sample_transactions.csv) | 972 | See transaction labels | Transfers among 300 accounts for quick tests |

The payer accounts, payee accounts, and labels in HI-research match the first 1,048,575 HI-Small records in order. Dates and some amounts use different text formats. The files have separate paths. Combining them would double-count transactions. The full HI file has two columns named `Account`. After reading it with pandas, rename `Account.1` to `Account 1`. LI and HI-research already use this name.

## Reproduce the Experiment

Run these commands from the root of a fresh clone. Only the research archive is required. If you use an existing workspace, preserve your original data and keep graph and feature versions separate.

```bash
curl -fL -o HI-research.zip https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/HI-research.zip
grep ' HI-research.zip$' datasets/SHA256SUMS | sha256sum -c - && unzip -n HI-research.zip
python select_models.py --models xgboost random_forest
python case_reports.py
```

| File in the research archive | Contents |
|---|---|
| `1Kvertices-100Kedges/HI-Small_Trans.csv` | Individual payments with payer, payee, timestamp, amounts, currencies, and payment method |
| `data/features.csv` | 429,508 unique accounts, 19 features, and 810 positive accounts. An account is positive if any associated transaction is flagged. |
| `data/nx_graph.pkl`, `data/th_graph.pkl` | NetworkX and PyTorch Geometric graphs. The PyG graph has 644,713 directed edges. Node features and labels were checked against the feature table in row order. |
| `data/model_probabilities.csv` | Archived outputs from nine earlier model configurations without account IDs |

The [model archive](https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/model-weights.zip) contains five pkl files for two XGBoost configurations, random forest, SVM, and LightGBM, plus four pth files for GCN, GAT, GraphSAGE, and DOMINANT. These earlier runs depend on their original library versions and preprocessing. New experiments retrain from the feature table. Only load serialized files from trusted sources after verifying their checksums.

## Evaluation Method

`select_models.py` uses a stratified 60/20/20 split by account label for training, validation, and testing, with random seed 42. Standardization parameters are fitted on the training set only. Graph models use the induced subgraph of each partition. Validation average precision (AP) determines the model, and validation F1 determines the threshold. The test set evaluates only the selected model. DOMINANT produces relative reconstruction anomaly scores that depend on the batch distribution.

The comparison used Python 3.14, XGBoost CPU 3.5.0, scikit-learn 1.10.0, and pandas 3.1.2. Validation AP was 0.2964 for XGBoost and 0.2661 for random forest. On 85,902 test accounts, the selected XGBoost model identified 45 true positives, with 6 false positives and 117 false negatives. Precision was 88.24%, recall was 27.78%, and F1 was 0.4225. These results measure discrimination within the observation period and do not establish detection rates for future periods. The thesis used different data and evaluation settings.

[Download the experiment outputs](https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/assessment.zip) for model selection records, test scores by account, JSON drafts, and HTML reports. In JSON, `transaction_numbers` uses one-based row numbers in the original transaction file, excluding the header. Totals exclude self-transfers and are calculated separately by direction and currency. A single transaction can appear in multiple account reviews, so adding totals across reports can double-count payments.
