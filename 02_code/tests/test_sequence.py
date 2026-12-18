import unittest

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
