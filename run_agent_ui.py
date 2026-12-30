"""Launch the data agent from test_smolagent.ipynb without running its experiments."""
import os
from pathlib import Path

os.environ["NO_PROXY"] = os.environ.get("NO_PROXY", "") + ",localhost,127.0.0.1"
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
from smolagents import GradioUI, OpenAIModel, ToolCallingAgent
from data_tools import get_columns, build_graph, calculate_features, evaluate_features

ROOT = Path(__file__).resolve().parent


def model_config():
    return dict(model_id=os.getenv("AML_MODEL_ID", "gpt-4o-mini-ca"),
                api_base=os.getenv("AML_API_BASE"), api_key=os.getenv("AML_API_KEY"))


def create_agent():
    return ToolCallingAgent(
        model=OpenAIModel(**model_config()),
        tools=[get_columns, build_graph, calculate_features, evaluate_features],
        name="AML_Data_Agent",
    )


class LocalPreview(GradioUI):
    """Show real project data without submitting any requests to a model."""
    def _stream_response(self, message, history, session):
        import gradio as gr
        import pandas as pd

        if "field" in message.lower() or "字段" in message or "列名" in message:
            result = get_columns("examples/demo.csv")
        elif ("feature" in message.lower() or "特征" in message) and (ROOT / "data/features.csv").is_file():
            features = pd.read_csv(ROOT / "data/features.csv", nrows=0)
            result = "Columns in data/features.csv — " + ", ".join(features.columns)
        else:
            result = "Enter “View fields”. Once data/features.csv exists, enter “View features”. Set AML_API_BASE and AML_API_KEY for free-form chat."
        yield [gr.ChatMessage(role="assistant", content="**Local preview · No LLM connected**\n\n" + result)], session


if __name__ == "__main__":
    os.chdir(ROOT)
    config = model_config()
    if config.get("api_key") and config.get("api_base"):
        ui = GradioUI(create_agent())
    else:
        ui = LocalPreview(create_agent)
        ui.name = "AML Data Agent · Local Preview (No LLM Connected) · Try “View fields”"
    ui.launch(server_name="127.0.0.1", server_port=7860, share=False)
