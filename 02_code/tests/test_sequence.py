import unittest

import numpy as np
import pandas as pd
import torch

from utils.neural_networks import BasicLogGRU, BasicLogLSTM, BasicLogRNN, Make3D


class SequenceTests(unittest.TestCase):
    def test_padding_does_not_change_prediction_or_gradient(self):
        torch.manual_seed(7)
        rows = pd.DataFrame({"claim_no": [2, 2, 1, 1, 1], "amount": [1., 0., 2., 3., 4.]})
        transform = Make3D(["amount"])
        alone = transform.transform(rows.iloc[:2])
        mixed = transform.transform(rows)
        self.assertEqual(mixed[1, :, -1].tolist(), [1., 1., 0.])
        for layer in (BasicLogGRU, BasicLogLSTM, BasicLogRNN):
            with self.subTest(layer=layer.__name__):
                model = layer(n_input=1, n_hidden=4, n_output=1).eval()
                expected = model(alone[..., :-1])
                torch.testing.assert_close(model(alone), expected)
                torch.testing.assert_close(model(mixed)[1:], expected)
                padded = torch.nn.functional.pad(alone, (0, 0, 0, 5)).requires_grad_()
                torch.testing.assert_close(model(padded), expected)
                model(padded).sum().backward()
                self.assertEqual(padded.grad[:, 2:].abs().sum().item(), 0)
                with self.assertRaises(ValueError):
                    model(torch.zeros_like(alone))

    def test_fitted_gru_and_shap_use_the_same_unpadded_inputs(self):
        from utils.neural_networks import TabularNetRegressor
        from utils.shap import ShapExplainer

        torch.manual_seed(42)
        rows = pd.DataFrame({"claim_no": [1, 2, 2, 3, 3], "amount": [0., 1., 2., 3., 4.]})
        transform = Make3D(["amount"])
        mixed = transform.transform(rows)
        estimator = TabularNetRegressor(
            BasicLogGRU, sequence_mask=True, max_iter=3, enable_shap=False, verbose=0
        )
        estimator.fit(mixed, pd.Series([1., 2., 3.]))
        expected = estimator.predict(mixed)
        self.assertAlmostEqual(estimator.predict(transform.transform(rows.iloc[:1]))[0],
                               expected[0], places=5)
        explanation = ShapExplainer(estimator.module_, mixed, ["amount"]).explain(
            mixed, nsamples=16
        )
        np.testing.assert_allclose(np.exp(explanation.predictions), expected, rtol=1e-5)
        self.assertEqual(explanation.plot_rows()[0].shape, (5, 1))
