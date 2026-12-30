# AMLagent | A Multi-Agent System for Generating Suspicious Transaction Reports for Anti-Money Laundering in the Payments Sector

AMLagent supports anti-money laundering (AML) operations at payment institutions. It combines large language models, graph neural networks, and traditional machine learning in a framework where the Data Agent, Model Agent, and Analysis Agent work together. The system preprocesses transaction data, extracts account features, builds transaction graphs, and uses multiple models to identify suspicious accounts and unusual patterns of fund transfers. It analyzes transaction behavior and visualizes fund flows to produce illustrated reports that describe suspicious activity, explain the basis for risk assessments, and show the network of related transactions. These reports help payment institutions monitor suspicious transactions, assess risk, and meet regulatory reporting requirements.

## Sample Suspicious Transaction Reports

**Disbursement followed by consolidation.** The figure below shows 12 transactions across 8 accounts. The left panel describes transaction volumes, key accounts, and unusual behavior. The directed graph on the right traces the flow of funds. Reviewers can examine the time between the initial payments and subsequent consolidation, compare the amounts, and check how the accounts are connected.

![Figure 4-6 from the thesis, showing a written analysis of disbursement and consolidation alongside a fund flow diagram](docs/reports/figure-4-6.png)

<details>
<summary>View the report on consolidation followed by disbursement (Figure 4-5)</summary>

![Report on consolidation and disbursement](docs/reports/figure-4-5.png)

</details>

<details>
<summary>View the report combining consolidation, outgoing transfers, and circular transactions (Figure 4-7)</summary>

![Report on a complex transaction network](docs/reports/figure-4-7.png)

</details>



## How the Three Agents Work Together

| Task | Method | Output |
|---|---|---|
| Data Agent · Reconstruct transaction relationships | Summarize inflows, outflows, transaction timing and frequency, and interbank activity. Represent accounts as nodes and transfers as directed edges. | [Account features and transaction graph](data_tools.py) |
| Model Agent · Identify accounts for review | Compare tree-based models, graph neural networks, and anomaly detection models. Use the validation set to select a model and a threshold. | [Model selection record](examples/selection/selection.json) and account scores |
| Analysis Agent · Prepare reports | Trace each account’s incoming and outgoing payments, total amounts by currency, identify counterparties, and reconstruct the transaction timeline. | [Illustrated reports and structured drafts](case_reports.py) |

AMLagent coordinates the three agents. The public release supports tool calls by the Data Agent and provides independently reproducible workflows for model selection and report preparation. Model scores help prioritize accounts for review. After human review, staff submit reports in accordance with their institution’s requirements.

## Run the Demo

Run the following commands in a Linux terminal. The basic demo uses synthetic data to show how to generate an illustrated report from a labeled transaction network.

```bash
git clone https://github.com/AMLagent-Lab/AMLagent.git
cd AMLagent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_report.py --demo
```

Open the HTML file at the path printed in the terminal to review 7 transactions across 6 accounts. The example covers three stages of fund movement, from initial disbursement through consolidation to a further outgoing transfer.

## Select Models and Generate Reports

The extended experiments use Linux x86-64, Python 3.14, and the CPU version of PyTorch. The repository includes features for 300 accounts and 972 related transactions so you can run the experiments directly.

```bash
python -m pip install -r requirements-agent.txt
python select_models.py --list
python select_models.py --models xgboost random_forest gcn \
  --features datasets/sample_features.csv \
  --transactions datasets/sample_transactions.csv
python case_reports.py --transactions datasets/sample_transactions.csv
```

The [model selection script](select_models.py) supports nine configurations, including `xgboost`, `xgboost_1`, `random_forest`, `lightgbm`, `svm`, `gcn`, `gat`, `graphsage`, and `dominant`. Use `--models` to specify which candidates to compare. Use the small sample to verify the workflow and the [HI-research dataset](datasets/README.md) for the full comparative experiment.

1. Open `results/selection.json` to see each candidate’s average precision on the validation set, the selected model, and the threshold.
2. Open `results/predictions.csv` to see scores and review flags for accounts in the test set.
3. Open the generated HTML report and use the transaction numbers in `results/cases.json` to verify each transaction. Red nodes represent accounts flagged for review, and arrows indicate the direction of payment.

## Graph Neural Network Architecture Experiments

[Multi-GNN-main](Multi-GNN-main/) contains a standalone experimental module based on [IBM Multi-GNN](https://github.com/IBM/Multi-GNN) and distributed under the [Apache License 2.0](Multi-GNN-main/LICENSE). Use `--model` to select GIN, GAT, PNA, or RGCN and compare architectures on directed transaction graphs. See [model_settings.json](Multi-GNN-main/model_settings.json) for model parameters and the [experiment guide](Multi-GNN-main/README.md) for environment setup and training instructions.
