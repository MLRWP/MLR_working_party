import unittest
from unittest.mock import Mock

import numpy as np
import torch

from utils.shap import ShapExplainer, log_shap_explanations


class LogLinear(torch.nn.Module):
    """A cash output with known log contributions."""

    def forward(self, x):
        return x.flatten(1).sum(1, keepdim=True).exp()


class ExplanationTests(unittest.TestCase):
    def test_log_baseline_and_sample_alignment(self):
        model = LogLinear()
        background = torch.tensor([[0.], [np.log(9.)]], dtype=torch.float32)
        explainer = ShapExplainer(model, background, ["x"])
        sample = torch.arange(8, dtype=torch.float32)[:, None]
        batch = explainer.explain(sample, max_samples=3, nsamples=100)
        np.testing.assert_allclose(batch.baselines, np.log(3.), atol=1e-6)
        np.testing.assert_allclose(batch.predictions, batch.inputs[:, 0], atol=1e-6)
        np.testing.assert_array_equal(batch.waterfall(1).data, batch.inputs[1])
        self.assertTrue(model.training)

    def test_sequence_additivity_mask_and_plots(self):
        background = torch.tensor([[[0., 0., 1.], [0., 0., 1.]]])
        sample = torch.tensor([[[1., 2., 1.], [0., 0., 0.]],
                               [[1., 1., 1.], [2., 1., 1.]]])
        explainer = ShapExplainer(LogLinear(), background, ["a", "b"])
        batch = explainer.explain(sample, nsamples=20)
        self.assertEqual(batch.plot_rows()[0].shape, (3, 2))
        np.testing.assert_array_equal(batch.values[0, 1], 0)
        np.testing.assert_allclose(batch.waterfall(1).values, [3., 2.], atol=1e-5)
        np.testing.assert_allclose(batch.baselines + batch.totals().sum(1),
                                   batch.predictions, atol=1e-5)
        self.assertIsNone(batch.waterfall(1).data)
        writer = Mock()
        log_shap_explanations(writer, explainer, sample, epoch=1)
        self.assertEqual(writer.add_figure.call_count, 5)
