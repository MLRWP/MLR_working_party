"""CPU integration checks with isolated local tracking stores."""

import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from utils.config import load_config_from_dict, load_config_from_yaml, save_config_to_yaml
from utils.neural_networks import BasicLogGRU, FeedForwardNet, TabularNetRegressor
from utils.tracking import create_writer


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))

    def test_yaml_round_trip_and_early_validation(self):
        config = load_config_from_dict({"logging_backend": "mlflow"})
        save_config_to_yaml(config, "config.yaml")
        self.assertEqual(load_config_from_yaml("config.yaml")["logging_backend"], "mlflow")
        Path("config.yaml").write_text("logging_backend: typo")
        with self.assertRaisesRegex(ValueError, "logging_backend"):
            load_config_from_yaml("config.yaml")

    def test_invalid_backend(self):
        with self.assertRaisesRegex(ValueError, "logging_backend"):
            create_writer({"logging_backend": "other"}, "invalid")

    def test_failed_run_and_no_tensorboard_events(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with create_writer({"logging_backend": "mlflow"}, "failed") as writer:
                raise RuntimeError("interrupted")
        self.assertEqual(writer.client.get_run(writer.run_id).info.status, "FAILED")
        self.assertFalse(Path("runs").exists())

    def test_same_training_metrics_and_predictions(self):
        for model in (BasicLogGRU, FeedForwardNet):
            with self.subTest(model=model.__name__):
                self.check_training(model)

    def check_training(self, model):
        name = model.__name__
        x = np.array([[0.1], [0.2], [0.3], [0.4]])
        if model is BasicLogGRU:
            x = x[:, None, :]
        y = pd.Series([1., 2., 3., 4.])

        def train(writer):
            torch.manual_seed(42)
            estimator = TabularNetRegressor(
                model, n_hidden=3, max_iter=2, enable_shap=False, writer=writer
            )
            return estimator.fit(x, y).predict(x)

        with create_writer({}, name) as tb:
            expected = train(tb)
        events = EventAccumulator(f"runs/{name}").Reload()
        self.assertIn("Expected", events.Tags()["histograms"])
        self.assertIn("AvsE", events.Tags()["images"])

        config = {"logging_backend": "mlflow", "experiment_name": "CPU checks"}
        with create_writer(config, name) as writer:
            np.testing.assert_allclose(train(writer), expected)
        client, run_id = writer.client, writer.run_id
        run = client.get_run(run_id)
        self.assertEqual(run.info.status, "FINISHED")
        self.assertEqual(run.info.run_name, name)
        self.assertEqual(run.data.params["n_hidden"], "3")
        for tag in ("Loss", "Learning Rate", "RMSE"):
            metrics = sorted(client.get_metric_history(run_id, tag), key=lambda m: m.step)
            self.assertEqual([m.step for m in metrics], [0, 1])
            np.testing.assert_allclose([m.value for m in metrics],
                                       [m.value for m in events.Scalars(tag)], rtol=1e-6)
        for folder in ("AvsE", "Histograms/Expected"):
            paths = {item.path for item in client.list_artifacts(run_id, folder)}
            self.assertEqual(paths, {f"{folder}/step_{i:06d}.png" for i in (0, 1)})
