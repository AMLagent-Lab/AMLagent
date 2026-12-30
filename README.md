# AMLagent｜基于多智能体协同的支付反洗钱可疑交易报文生成系统

[下载 51 份图文报文](https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/assessment.zip) · [实验数据与模型权重](datasets/README.md) · [智能体实验](docs/experiments.md) · [查看结构化报文](examples/selection/case.json)

支付机构复核可疑交易时，需要解释资金从哪里来、经过哪些账户、最终流向哪里。AMLagent 围绕这三个问题，将账户特征、模型评分与逐笔交易关联起来，生成包含**复核对象、资金流向、交易依据和关系图**的报文草稿。复核人员可以沿报文中的流水序号回查原始记录。

## 可疑交易报文实例

**分散转出后集中归集**　下图展示 8 个账户之间的 12 笔交易。左侧说明交易规模、关键账户及异常行为，右侧用有向图还原资金路径。复核时可重点核对分散付款与后续归集之间的时间间隔、金额差异和账户关联。

![论文图 4-6，分散与集中交易的文字分析及资金流向](docs/reports/figure-4-6.png)

<details>
<summary>查看集中后分散转出的报文（图 4-5）</summary>

![集中与分散结构的报文](docs/reports/figure-4-5.png)

</details>

<details>
<summary>查看归集、转出与环形交易并存的报文（图 4-7）</summary>

![复杂交易结构的报文](docs/reports/figure-4-7.png)

</details>

以上三图摘自《基于自动化关系网络挖掘的反洗钱模型研究》第四章。另可[下载本版本生成的报文](https://github.com/AMLagent-Lab/AMLagent/releases/download/v1.0.0/assessment.zip)，解压后打开 `cases.html`，通过左侧目录切换账户。配套的 `cases.json` 保存结构化字段与关联流水序号。

## 三类智能体如何协作

| 任务 | 处理方法 | 交付结果 |
|---|---|---|
| 数据智能体 · 还原交易关系 | 汇总收支、时段、交易频次和跨行行为，以账户为节点、转账为有向边 | [账户特征与交易图](data_tools.py) |
| 模型智能体 · 识别复核对象 | 比较树模型、图神经网络和异常检测模型，使用验证集选择模型及阈值 | [模型选择记录](examples/selection/selection.json)与账户评分 |
| 分析智能体 · 编制报文 | 按账户回查收付双方，分币种统计金额，提取交易对手与时间线 | [图文报文和结构化草稿](case_reports.py) |

论文采用 AMLagent 统一调度三个智能体。公开版本提供数据智能体工具调用和可独立复现的模型选择、报文编制流程。模型评分用于安排复核，报文经人工核查后再按机构要求办理后续报送。

## 运行演示

在 Linux 终端执行以下命令。基础演示使用合成样本，直接展示如何从已标记的交易网络生成图文报告。

```bash
git clone https://github.com/AMLagent-Lab/AMLagent.git
cd AMLagent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_report.py --demo
```

打开终端输出的 HTML 文件，查看 6 个账户之间的 7 笔交易。示例包含分散转出、归集和再次转出三个阶段。

## 选择模型并生成报文

扩展实验使用 Linux x86-64、Python 3.14 和 CPU 版 PyTorch。仓库内附 300 个账户的特征和 972 笔关联流水，可直接运行。

```bash
python -m pip install -r requirements-agent.txt
python select_models.py --list
python select_models.py --models xgboost random_forest gcn \
  --features datasets/sample_features.csv \
  --transactions datasets/sample_transactions.csv
python case_reports.py --transactions datasets/sample_transactions.csv
```

[模型选择程序](select_models.py) 支持 `xgboost`、`xgboost_1`、`random_forest`、`lightgbm`、`svm`、`gcn`、`gat`、`graphsage`、`dominant` 九组配置。可用 `--models` 指定候选组合。小样本用于验证流程，完整对照实验请使用 [HI-research 数据包](datasets/README.md)。

1. 在 `results/selection.json` 查看候选模型的验证集平均精度、选定模型与阈值。
2. 在 `results/predictions.csv` 查看测试账户的评分和复核标记。
3. 打开生成的 HTML，结合 `results/cases.json` 中的流水序号逐笔核对。图中红色节点为复核对象，箭头表示支付方向。

## 复现实验结果

本版本使用 IBM 合成流水研究子集，覆盖 **1,048,575 笔交易、429,508 个账户、644,713 条有向边**。在同一账户划分下，XGBoost 和随机森林的验证集平均精度分别为 0.2964 和 0.2661。程序选择 XGBoost，在 85,902 个测试账户中筛出 51 个复核对象，并生成 51 份报文草稿。

| 测试集精确率 | 召回率 | F1 | 命中标记账户 | 误报 | 漏报 |
|---:|---:|---:|---:|---:|---:|
| 88.24% | 27.78% | 0.4225 | 45 | 6 | 117 |

该结果来自本版本双模型对照实验。当前阈值下仍有较多标记账户未被检出，适合研究优先复核名单的筛选效果。详见[数据来源、评估口径与下载步骤](datasets/README.md)。
