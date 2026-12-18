"""Fixed-date forecasts for claims already reported at the valuation date."""

import numpy as np

KEYS = ["claim_no", "payment_period"]
PREDICTIONS = ["cl_incr_prediction", "pred_ffnn_claims", "pred_gbm_claims"]


def valuation_frame(data, cutoff):
    """Use the existing development grid, but only history observed by cutoff.

    process_data_davide provides one row per reported claim per period, including
    periods without payments. Only the future calendar coordinates are needed.
    """
    if data.duplicated(KEYS).any():
        raise ValueError("Expected one row per claim and payment period")

    snapshot = data.loc[data.payment_period == cutoff, [
        "claim_no", "occurrence_period", "occurrence_time", "notidel",
        "payment_size_cumulative", "pmt_no",
    ]].copy()
    snapshot["has_payment_to_prior_period"] = (
        snapshot.payment_size_cumulative > 1e-2
    ).astype(int)
    snapshot["log1_payment_to_prior_period"] = np.log1p(snapshot.payment_size_cumulative)
    snapshot.rename(columns={"pmt_no": "payment_count_to_prior_period"}, inplace=True)
    snapshot.drop(columns="payment_size_cumulative", inplace=True)

    future = data.loc[data.payment_period > cutoff, KEYS]
    frame = future.merge(snapshot, on="claim_no", how="inner", validate="many_to_one")
    if frame.empty:
        raise ValueError("No future periods for claims reported by the cutoff")
    frame["development_period"] = frame.payment_period - frame.occurrence_period
    # Training lags count from the first forecast period, whose prior is cutoff.
    frame["backdate_periods"] = frame.payment_period - (cutoff + 1)
    return frame.sort_values(KEYS, ignore_index=True)


def comparison_rows(data, forecasts, cutoff):
    """Join forecasts by key, preserving paid history for ultimate summaries."""
    known = data.loc[data.payment_period <= cutoff, "claim_no"]
    rows = data.loc[data.claim_no.isin(known)].copy()
    expected = rows.loc[rows.payment_period > cutoff, KEYS]
    coverage = expected.merge(
        forecasts[KEYS], on=KEYS, how="outer", validate="one_to_one", indicator=True
    )
    if not coverage["_merge"].eq("both").all():
        raise ValueError("Forecast keys differ from the reported claim development grid")

    rows = rows.merge(
        forecasts[KEYS + PREDICTIONS[1:]], on=KEYS, how="left", validate="one_to_one"
    )
    historical = rows.payment_period <= cutoff
    for column in PREDICTIONS:
        rows.loc[historical, column] = rows.loc[historical, "payment_size"]
    if not np.isfinite(rows[PREDICTIONS + ["payment_size"]].to_numpy()).all():
        raise ValueError("Non-finite forecast or payment in model comparison")
    return rows


def ultimate_summary(rows, cutoff):
    """Reconcile observed cash and future incremental forecasts by origin.

    Historical fitted values are ignored, even if supplied by a caller.
    Actuals cover the same development grid as the forecasts.
    """
    if rows.duplicated(KEYS).any() or rows[KEYS + ["occurrence_period"]].isna().any().any():
        raise ValueError("Expected unique, complete claim-period keys and origins")
    amounts = rows["actual_payment_incremental"].astype(float)
    if not np.isfinite(amounts).all():
        raise ValueError("Missing or non-finite actual payment")
    future = rows.payment_period > cutoff
    origin = rows.occurrence_period
    paid = amounts.where(~future, 0).groupby(origin).sum()
    summary = paid.to_frame("paid_to_valn_date")
    summary["actual_outstanding"] = amounts.where(future, 0).groupby(origin).sum()
    summary["actual_ultimate"] = paid + summary["actual_outstanding"]
    for model in ("chain_ladder", "ffnn", "gbm"):
        increments = rows[f"{model}_prediction_incremental"].where(future, 0).astype(float)
        if not np.isfinite(increments).all():
            raise ValueError(f"Missing or non-finite future increment for {model}")
        outstanding = increments.groupby(origin).sum()
        summary[f"{model}_outstanding"] = outstanding
        summary[f"{model}_ultimate"] = paid + outstanding
        summary[f"{model}_reserve_error"] = outstanding - summary["actual_outstanding"]
    return summary.reset_index()
