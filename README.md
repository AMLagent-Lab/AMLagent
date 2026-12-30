# AMLagent｜基于多智能体协同的支付反洗钱可疑交易报文生成系统

基于多智能体协同的支付反洗钱可疑交易报文生成系统（AMLagent）面向支付机构反洗钱业务需求，融合大语言模型、图神经网络与传统机器学习技术，构建数据智能体、模型智能体和分析智能体协同工作的反洗钱分析框架。系统通过交易数据预处理、账户特征提取、交易关系图谱构建及多模型风险识别，挖掘异常资金流转模式和可疑账户，并结合交易行为分析与资金路径可视化，生成包含可疑交易特征、风险判定依据和关联交易网络的图文报文，为支付机构开展可疑交易监测、风险研判及合规报送提供智能化辅助支持。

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



## 三类智能体如何协作

| 任务 | 处理方法 | 交付结果 |
|---|---|---|
| 数据智能体 · 还原交易关系 | 汇总收支、时段、交易频次和跨行行为，以账户为节点、转账为有向边 | [账户特征与交易图](data_tools.py) |
| 模型智能体 · 识别复核对象 | 比较树模型、图神经网络和异常检测模型，使用验证集选择模型及阈值 | [模型选择记录](examples/selection/selection.json)与账户评分 |
| 分析智能体 · 编制报文 | 按账户回查收付双方，分币种统计金额，提取交易对手与时间线 | [图文报文和结构化草稿](case_reports.py) |

采用 AMLagent 统一调度三个智能体。公开版本提供数据智能体工具调用和可独立复现的模型选择、报文编制流程。模型评分用于安排复核，报文经人工核查后再按机构要求办理后续报送。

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

## 图神经网络架构实验

[Multi-GNN-main](Multi-GNN-main/) 收录了基于 [IBM Multi-GNN](https://github.com/IBM/Multi-GNN) 的独立实验模块，遵循 [Apache 2.0 许可证](Multi-GNN-main/LICENSE)。通过 `--model` 选择 GIN、GAT、PNA 或 RGCN，在交易有向图上比较不同架构。模型参数见 [model_settings.json](Multi-GNN-main/model_settings.json)，环境配置与训练步骤见 [实验说明](Multi-GNN-main/README.md)。
