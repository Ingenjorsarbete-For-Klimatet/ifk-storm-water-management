"""Generate an HTML diagram of the configuration models."""

from pathlib import Path

from pydantic_visualizer import PydanticVisualizer

from config import AnalysisConfig, DownloadConfig, PySwmmConfig


if __name__ == "__main__":
    visualizer = PydanticVisualizer()
    for model in (DownloadConfig, AnalysisConfig, PySwmmConfig):
        visualizer.add_model(model)
    visualizer.save_html(
        Path(__file__).resolve().parents[2] / "model_visualization/data_model.html"
    )
