"""Regression tests for the reported-claim comparison at a fixed cutoff."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from utils.data_engineering import process_data_davide
from utils.valuation import KEYS, PREDICTIONS, comparison_rows, ultimate_summary, valuation_frame


def processed_claims(later_payment=5):
    # Claim 2 is reported at the cutoff. Claim 3 is first reported afterwards.
    rows = []
    for claim, delay, payments in [
        (1, 0.2, [(35, 10), (40, 20), (41, later_payment), (42, 4)]),
        (2, 10.2, [(42, 7)]),
        (3, 11.2, [(42, 8)]),
    ]:
        for number, (period, amount) in enumerate(payments, 1):
            rows.append(dict(
                claim_no=claim, occurrence_period=30, occurrence_time=29.2,
                notidel=delay, setldel=20, payment_period=period, pmt_no=number,
                payment_size=float(amount), claim_size=sum(p for _, p in payments),
            ))
    config = {"data": SimpleNamespace(cutoff=40)}
    return process_data_davide(config, pd.DataFrame(rows))


class ValuationTests(unittest.TestCase):
    def setUp(self):
        self.data = processed_claims()
        self.frame = valuation_frame(self.data, 40)

    def test_later_payments_cannot_change_any_predictor(self):
        changed = valuation_frame(processed_claims(95), 40)
        pd.testing.assert_frame_equal(self.frame, changed)
        self.assertEqual(set(self.frame.claim_no), {1, 2})
        self.assertNotIn("payment_size", self.frame)
        self.assertNotIn("claim_size", self.frame)
        claim = self.frame.loc[self.frame.claim_no == 1]
        np.testing.assert_allclose(np.expm1(claim.log1_payment_to_prior_period), 30)
        self.assertTrue(claim.payment_count_to_prior_period.eq(2).all())
        self.assertListEqual(claim.backdate_periods.tolist(), list(range(29)))
        unpaid = self.frame.loc[self.frame.claim_no == 2]
        self.assertTrue(unpaid.has_payment_to_prior_period.eq(0).all())

    def test_join_uses_keys_and_retains_observed_cash(self):
        forecasts = self.frame[KEYS].assign(
            pred_ffnn_claims=self.frame.payment_period,
            pred_gbm_claims=self.frame.claim_no,
        )
        result = comparison_rows(
            self.data.assign(cl_incr_prediction=9.0), forecasts.iloc[::-1], 40
        )
        self.assertEqual(set(result.claim_no), {1, 2})
        future = result.loc[result.payment_period > 40]
        self.assertEqual(len(future), 58)
        self.assertTrue(future.pred_ffnn_claims.eq(future.payment_period).all())
        self.assertTrue(future.pred_gbm_claims.eq(future.claim_no).all())
        history = result.loc[result.payment_period <= 40]
        for column in PREDICTIONS:
            self.assertTrue(history[column].eq(history.payment_size).all())

    def test_reject_incomplete_duplicate_or_nonfinite_forecasts(self):
        forecasts = self.frame[KEYS].assign(pred_ffnn_claims=1., pred_gbm_claims=2.)
        data = self.data.assign(cl_incr_prediction=3.)
        for invalid in (forecasts.iloc[1:], pd.concat([forecasts, forecasts.iloc[:1]]),
                        forecasts.assign(pred_gbm_claims=np.nan)):
            with self.assertRaises(ValueError):
                comparison_rows(data, invalid, 40)
        with self.assertRaises(ValueError):
            comparison_rows(data.assign(cl_incr_prediction=np.nan), forecasts, 40)


class UltimateTests(unittest.TestCase):
    def test_paid_plus_only_future_increments_by_origin(self):
        rows = pd.DataFrame({
            "claim_no": [1, 1, 1, 2, 2, 3],
            "payment_period": [39, 40, 41, 40, 42, 40],
            "occurrence_period": [10, 10, 10, 10, 10, 20],
            "actual_payment_incremental": [60, 40, 25, 10, 5, 12],
            "ffnn_prediction_incremental": [900, 900, 30, 900, 4, 900],
            "gbm_prediction_incremental": [800, 800, 23, 800, 5, 800],
            "chain_ladder_prediction_incremental": [700, 700, 20, 700, 10, 700],
        }).sample(frac=1, random_state=42)
        result = ultimate_summary(rows, 40).set_index("occurrence_period")
        self.assertEqual(result.loc[10, "paid_to_valn_date"], 110)
        self.assertEqual(result.loc[10, "actual_ultimate"], 140)
        for model, outstanding in [("ffnn", 34), ("gbm", 28), ("chain_ladder", 30)]:
            self.assertEqual(result.loc[10, f"{model}_outstanding"], outstanding)
            self.assertEqual(result.loc[10, f"{model}_ultimate"], 110 + outstanding)
            self.assertEqual(result.loc[10, f"{model}_reserve_error"], outstanding - 30)
            self.assertEqual(result.loc[20, f"{model}_ultimate"], 12)
        with self.assertRaises(ValueError):
            ultimate_summary(pd.concat([rows, rows]), 40)
        rows.loc[rows.payment_period == 41, "gbm_prediction_incremental"] = np.nan
        with self.assertRaises(ValueError):
            ultimate_summary(rows, 40)
