"""Experiment writers shared by the script and notebook workflows."""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from utils.config import ExperimentConfig, validate_logging_backend


def create_writer(config, run_name):
    """Keep the TensorBoard default for existing YAML files."""
    if isinstance(config, ExperimentConfig):
        config = vars(config)
    backend = config.get("logging_backend", "tensorboard")
    validate_logging_backend(backend)
    if backend == "tensorboard":
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(log_dir=f"runs/{run_name}")
    return MLflowWriter(config.get("experiment_name") or "Claims reserving", run_name)


class MLflowWriter:
    """Use explicit run IDs so notebook runs never take over an active MLflow run."""

    def __init__(self, experiment_name, run_name):
        from mlflow.tracking import MlflowClient

        database = Path("mlflow.db").resolve()
        self.client = MlflowClient(tracking_uri=f"sqlite:///{database}")
        experiment = self.client.get_experiment_by_name(experiment_name)
        if experiment is None:
            experiment_id = self.client.create_experiment(
                experiment_name, artifact_location=Path("mlruns").resolve().as_uri()
            )
        else:
            experiment_id = experiment.experiment_id
        self.run_id = self.client.create_run(experiment_id, run_name=run_name).info.run_id
        self.closed = False

    def log_params(self, params):
        from mlflow.entities import Param

        self.client.log_batch(self.run_id, params=[Param(k, str(v)) for k, v in params.items()])

    def add_scalar(self, tag, value, global_step=0):
        if hasattr(value, "detach"):
            value = value.detach().item()
        self.client.log_metric(self.run_id, tag, float(value), step=global_step)

    def add_figure(self, tag, figure, global_step=None):
        path = f"{tag}/step_{global_step:06d}" if global_step is not None else tag
        try:
            self.client.log_figure(self.run_id, figure, f"{path}.png")
        finally:
            plt.close(figure)

    def add_histogram(self, tag, values, global_step):
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        fig, ax = plt.subplots()
        ax.hist(np.asarray(values).ravel(), bins=50)
        ax.set(title=tag, ylabel="Count")
        self.add_figure(f"Histograms/{tag}", fig, global_step)

    def close(self, status="FINISHED"):
        if not self.closed:
            self.client.set_terminated(self.run_id, status=status)
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close("FAILED" if exc_type else "FINISHED")
