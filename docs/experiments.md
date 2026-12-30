# 智能体与扩展实验

以下命令均从仓库根目录执行。请先创建并激活虚拟环境。

### 数据智能体界面

在上述环境中安装扩展依赖。扩展环境按 Linux x86-64、Python 3.14 和 CPU 版 PyTorch 配置。

```bash
python -m pip install -r requirements-agent.txt
python run_agent_ui.py
```

打开 <http://127.0.0.1:7860>。远程开发时在 VS Code 中转发 7860 端口。未配置模型时，输入「查看字段」可查看示例 CSV 列名。已有 `data/features.csv` 时还可输入「查看特征」。本地预览只支持这两项操作。

如需让模型自主调用工具，在启动前设置环境变量 `AML_API_BASE`、`AML_API_KEY` 和 `AML_MODEL_ID`，使用支持工具调用的 OpenAI 兼容服务。可尝试输入「请调用 get_columns 查看 examples/demo.csv 的列名，并解释付款方和收款方字段」。请在隔离环境中使用合成或获准处理的数据。提示词和工具结果可能传给模型服务，工具可读写本地文件，请勿公开暴露界面。

### 使用自备研究数据

1. 将授权使用的流水放到 `1Kvertices-100Kedges/HI-Small_Trans.csv`，列名参照 [demo.csv](../examples/demo.csv)。付款和收款账户分别使用 `Account` 和 `Account 1`。
2. 创建 `data/` 目录。配置好模型服务后，在装有 Jupyter 的环境中使用同一 Python 内核运行 [test_smolagent.ipynb](../test_smolagent.ipynb) 前两个单元格。检查 `data/features.csv`、`data/nx_graph.pkl` 和 `data/th_graph.pkl` 是否来自同一数据集。工具会复用已有文件，切换数据集前请备份并隔离旧结果。
3. 模型实验可查阅 [model_tool.py](../model_tool.py) 的 `get_supported_models()` 和 `run_experiment()`。请按计算资源选择模型，避免直接对大图运行所有模型。
4. 使用匹配的交易表和本地可信的 NetworkX 图执行 `python generate_report.py`。图节点需包含 `Account` 与 `is_laundering` 属性。切勿加载来源不明的 pickle 文件。

[aml_graph.ipynb](../aml_graph.ipynb) 保留了早期探索实验，部分单元格依赖另行配置的 Neo4j、py2neo 和本地数据。数据和权重请见[实验资源](../datasets/README.md)。
