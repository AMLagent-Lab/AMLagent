# Agents and Extended Experiments

Run the following commands from the repository root after creating and activating a virtual environment.

### Data Agent Interface

Install the additional dependencies in the environment described above. The experiments use Linux x86-64, Python 3.14, and CPU-only PyTorch.

```bash
python -m pip install -r requirements-agent.txt
python run_agent_ui.py
```

Open <http://127.0.0.1:7860>. For remote development, forward port 7860 in VS Code. Without a model connection, enter `View fields` to see the sample CSV headers. If `data/features.csv` exists, enter `View features` to see the feature names. Local preview supports these two commands.

To enable model-driven tool calls, set `AML_API_BASE`, `AML_API_KEY`, and `AML_MODEL_ID` before launch. Use an OpenAI-compatible service that supports tool calls. Try “Call get_columns on examples/demo.csv and explain the payer and payee fields.” Use synthetic or authorized data in an isolated environment. Prompts and tool results may be sent to the model service. Tools can read and write local files, so keep the interface private.

### Using Your Own Research Data

1. Place authorized transactions in `1Kvertices-100Kedges/HI-Small_Trans.csv`, following the headers in [demo.csv](../examples/demo.csv). Use `Account` for the payer and `Account 1` for the payee.
2. Create the `data/` directory. Configure the model service, then run the first two cells of [test_smolagent.ipynb](../test_smolagent.ipynb) in the same Jupyter kernel. Check that `data/features.csv`, `data/nx_graph.pkl`, and `data/th_graph.pkl` come from the same dataset. The tools reuse existing files, so back up and separate previous results before switching datasets.
3. See `get_supported_models()` and `run_experiment()` in [model_tool.py](../model_tool.py). Choose models that fit your computing resources and avoid running all models on large graphs at once.
4. Run `python generate_report.py` with a trusted local NetworkX graph and the corresponding transaction table. Nodes must have `Account` and `is_laundering` attributes. Only load pickle files from trusted sources.

[aml_graph.ipynb](../aml_graph.ipynb) contains earlier exploratory experiments. Some cells require a separate Neo4j installation, py2neo, and local data. See [experiment resources](../datasets/README.md) for datasets and weights.
