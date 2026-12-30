# AMLagent｜基于多智能体协同的支付反洗钱可疑交易报文生成系统

AMLagent 面向支付机构的可疑交易复核工作，研究如何把分散在交易流水中的账户、金额、时间和资金去向整理成可核对的报文材料。项目沿用《基于自动化关系网络挖掘的反洗钱模型研究》第四章的设计，由数据智能体构建账户关系，模型智能体识别风险账户，分析智能体还原资金路径并解释可疑原因。

**当前公开版本为研究原型。** 可离线生成含资金流向图的中文 HTML 风险分析报告，也可单独运行数据智能体实验。完整三智能体自动调度、监管报文字段映射、格式校验及报送尚未接入。报告供人工研判，不能直接用于监管报送或认定洗钱行为。

## 一个可以复核的案例

[虚构交易样本](examples/demo.csv)包含 8 笔支付。01:02 至 01:06，A01 将 39,000 元分三笔转给 A02、A03 和 A04。三个账户随后向 A05 合计转入 38,700 元。01:22，A05 向 A06 转出 38,500 元。整条路径历时 20 分钟。

<img src="examples/graph.png" width="520" alt="资金由 A01 分至三个账户，再汇入 A05 并转至 A06">

箭头表示付款方向，红色表示账户关联到样本中预先标记的交易。报告展示 6 个账户、7 笔交易。另 1 笔 A07 向 A08 的付款属于独立网络，未入选。报告中的累计支付额 116,200 元包含多次转手，同一笔资金可能重复计入，不能将其当作初始资金规模。

**复核重点**　短时间内分散转出、集中归集再转出，值得结合交易用途、账户关系及业务凭证进一步查证。仅凭这组流水无法判断交易是否合法。

## 快速运行

在 Linux 终端执行以下命令。离线示例无需大模型密钥、模型权重、数据库或额外数据集。安装依赖时需要访问软件源。

```bash
git clone https://github.com/AMLagent-Lab/AMLagent.git
cd AMLagent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_report.py --demo
```

终端应显示「找到 1 个符合条件的连通分量」。用浏览器打开根目录生成的 `report_日期_时间.html`。在 VS Code Remote SSH 中，右键下载该文件即可离线查看，关系图已嵌入文件。

示例移除自环，筛选包含标记账户且规模为 5 至 20 个节点的弱连通分量，再按账户集合回查交易。筛选使用样本的 `Is Laundering` 标签。该示例验证报告生成流程，不衡量模型预测性能。

## 多智能体设计与代码对应

| 角色 | 在协同流程中的职责 | 本仓库可运行或查阅的部分 |
| --- | --- | --- |
| AMLagent 调度 | 将任务分解为特征构建、风险识别和证据整理，协调各阶段结果 | 论文中的总体设计，公开代码按模块运行 |
| 数据智能体 | 读取交易字段，提取账户特征，构建交易有向图 | [工具调用实验](test_smolagent.ipynb) 和 [四个数据工具](data_tools.py) |
| 模型智能体 | 结合账户特征和网络结构，对账户评分并融合多模型结果 | [模型库](model_tool.py) 提供 XGBoost、LightGBM、GCN、GAT、GraphSAGE 等模型，Notebook 包含集成实验 |
| 分析智能体 | 提取可疑子图，分析账户角色、时序和资金路径，整理风险依据 | [子图分析](get_report.py)、[交易统计与规则评分](transaction_analyzer.py)、[图文报告](draw_graph_with_report.py) |

当前报告入口使用图节点已有标记、规则评分和文本模板。模型实验与报告生成分别运行。复现论文中的多模型决策时，还需核验模型预测与账户 ID 的对应关系，避免将原始标签当作预测结果。

## 可选实验

### 数据智能体界面

在上述环境中安装扩展依赖。扩展环境按 Linux x86-64、Python 3.14 和 CPU 版 PyTorch 配置。

```bash
python -m pip install -r requirements-agent.txt
python run_agent_ui.py
```

打开 <http://127.0.0.1:7860>。远程开发时在 VS Code 中转发 7860 端口。未配置模型时，输入「查看字段」可查看示例 CSV 列名。已有 `data/features.csv` 时还可输入「查看特征」。本地预览只支持这两项操作。

如需让模型自主调用工具，在启动前设置环境变量 `AML_API_BASE`、`AML_API_KEY` 和 `AML_MODEL_ID`，使用支持工具调用的 OpenAI 兼容服务。可尝试输入「请调用 get_columns 查看 examples/demo.csv 的列名，并解释付款方和收款方字段」。请在隔离环境中使用合成或获准处理的数据。提示词和工具结果可能传给模型服务，工具可读写本地文件，请勿公开暴露界面。

### 使用自备研究数据

1. 将授权使用的流水放到 `1Kvertices-100Kedges/HI-Small_Trans.csv`，列名参照 [demo.csv](examples/demo.csv)。付款和收款账户分别使用 `Account` 和 `Account 1`。
2. 创建 `data/` 目录。配置好模型服务后，在装有 Jupyter 的环境中使用同一 Python 内核运行 [test_smolagent.ipynb](test_smolagent.ipynb) 前两个单元格。检查 `data/features.csv`、`data/nx_graph.pkl` 和 `data/th_graph.pkl` 是否来自同一数据集。工具会复用已有文件，切换数据集前请备份并隔离旧结果。
3. 模型实验可查阅 [model_tool.py](model_tool.py) 的 `get_supported_models()` 和 `run_experiment()`。请按计算资源选择模型，避免直接对大图运行所有模型。
4. 使用匹配的交易表和本地可信的 NetworkX 图执行 `python generate_report.py`。图节点需包含 `Account` 与 `is_laundering` 属性。切勿加载来源不明的 pickle 文件。

[aml_graph.ipynb](aml_graph.ipynb) 保留了早期探索实验，部分单元格依赖另行配置的 Neo4j、py2neo 和本地数据。完整数据集、模型权重、历史报告、论文原文及服务凭据均不随仓库发布。
