"""Run from 02_code with python -m unittest discover -s tests."""

import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from utils.neural_networks import TabularNetRegressor


class RegressorScoreTests(unittest.TestCase):
    def setUp(self):
        self.model = TabularNetRegressor(module=Mock())
        self.model.predict = Mock(return_value=np.array([1.0, 3.0]))

    def test_score_preserves_pairing(self):
        for targets in (np.array([1, 3]), pd.Series([1, 3]), pd.DataFrame({"y": [1, 3]})):
            with self.subTest(targets=type(targets)):
                self.assertEqual(self.model.score(None, targets), 0)
                self.assertEqual(self.model.score(None, targets[::-1]), -2)

    def test_incompatible_shapes_fail_instead_of_broadcasting(self):
        for targets in ([1], [[1, 2], [3, 4]], []):
            with self.assertRaises(ValueError):
                self.model.score(None, targets)

    def test_multiple_outputs_keep_their_row_and_column(self):
        self.model.predict.return_value = np.array([[1, 2], [3, 4]])
        self.assertEqual(self.model.score(None, [[1, 2], [3, 6]]), -1)
