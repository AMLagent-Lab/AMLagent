# 实验数据与模型存档

[版本下载页](https://github.com/AMLagent-Lab/AMLagent/releases/tag/v1.0.0) · [校验文件](SHA256SUMS) · [来源与处理说明](NOTICE.txt) · [数据许可](CDLA-Sharing-1.0.txt)

支付流水采用 Erik Altman 等发布的 [IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)，均为模拟数据。数据生成方法见 [Realistic Synthetic Financial Transactions for Anti-Money Laundering Models](https://arxiv.org/abs/2306.16424)。原始及变换后的数据按 **CDLA-Sharing-1.0** 分发。以下数据包仅涵盖公开模拟数据与项目实验产物。

| 数据包 | 交易笔数 | 其中标记交易 | 用途 |
|---|---:|---:|---|
| [HI-Small](https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/HI-Small.zip) | 5,078,345 | 5,177 | 高发生率场景，附已知模式文件 |
| [LI-Small](https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/LI-Small.zip) | 6,924,049 | 3,565 | 低发生率场景，附已知模式文件 |
| [HI-research](https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/HI-research.zip) | 1,048,575 | 615 | 用于本文档的账户模型选择与报文生成 |
| [仓库内小样本](sample_transactions.csv) | 972 | 见流水标签 | 300 个账户的内部交易，供快速测试 |

HI-research 与 HI-Small 的前 1,048,575 条记录按顺序核对了付款账户、收款账户和标签。日期和部分金额的文本格式有差异。两者使用不同路径，请勿把两份流水拼接计数。完整 HI 表的两列均叫 `Account`，用 pandas 读取时请将 `Account.1` 重命名为 `Account 1`。LI 与研究表已使用该列名。

## 复现实验

在全新克隆的项目根目录运行。只需下载一个研究包。若使用已有工作目录，请保留原有数据，避免混用不同版本的图和特征。

```bash
curl -fL -o HI-research.zip https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/HI-research.zip
grep ' HI-research.zip$' datasets/SHA256SUMS | sha256sum -c - && unzip -n HI-research.zip
python select_models.py --models xgboost random_forest
python case_reports.py
```

| 研究包内文件 | 内容 |
|---|---|
| `1Kvertices-100Kedges/HI-Small_Trans.csv` | 逐笔交易，包含付款、收款、时间、金额、币种和支付方式 |
| `data/features.csv` | 429,508 个唯一账户，19 项特征，810 个正类账户。任一关联流水被标记即为正类 |
| `data/nx_graph.pkl`、`data/th_graph.pkl` | NetworkX 和 PyTorch Geometric 图。PyG 图含 644,713 条有向边，节点特征与标签已按特征表顺序核对 |
| `data/model_probabilities.csv` | 早期九组模型输出，不含账户 ID，仅作历史实验留档 |

[模型文件](https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/model-weights.zip)包括两组 XGBoost、随机森林、SVM、LightGBM 的五个 pkl 文件，以及 GCN、GAT、GraphSAGE、DOMINANT 的四个 pth 文件。它们来自早期训练，依赖当时的库版本与预处理。新实验从特征表重新训练，避免依赖历史权重。只加载来源可信且校验通过的序列化文件。

## 评估口径

`select_models.py` 按账户标签分层划分训练、验证、测试集，比例为 60%、20%、20%，固定随机种子 42。标准化参数仅由训练集拟合。图模型分别使用各分区的诱导子图。验证集平均精度 AP 用于选择模型，验证集 F1 用于确定阈值，测试集只用于评价选定模型。DOMINANT 提供相对重构异常分数，分数受批次分布影响。

本次对照实验使用 Python 3.14、XGBoost CPU 3.5.0、scikit-learn 1.10.0 和 pandas 3.1.2。XGBoost 验证 AP 为 0.2964，随机森林为 0.2661。选定 XGBoost 后，测试集 85,902 个账户中，命中 45 个正类账户，另有 6 个误报及 117 个漏报。精确率 88.24%，召回率 27.78%，F1 为 0.4225。该结果衡量同一观测期的账户区分能力，不能直接推断未来时段的检出率。论文实验另有数据和评估配置。

[下载本次输出](https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/assessment.zip) 可获得模型选择记录、逐账户测试分数、JSON 草稿和 HTML 报告。JSON 中的 `transaction_numbers` 从 1 开始，按原始流水文件的数据行顺序编号，不计表头。仅汇总非自转交易，按收付款方向与币种分别计算。一个交易可能关联多个复核账户，不能直接累加不同报文的金额。
