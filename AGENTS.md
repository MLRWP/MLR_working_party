# Claims reserving review guide

The refactored workflows in `02_code/` are `GRU_framework_NJC` and
`NN_vs_GBM_NJC`. Each Python script and its matching notebook should produce
equivalent results under the same configuration. Treat the original notebooks
as historical references. Shared logic lives in `02_code/utils/` and experiment
settings in `02_code/configs/`.

## Code Review Rules

- **Respect the valuation date.** Trace features back to the payment history
  available at prediction time. Flag future payments or settlement outcomes
  that influence predictors, preprocessing fits or model selection. Later
  observations can legitimately supply evaluation targets. Check each
  workflow's split logic separately. A claim holdout and a time cutoff
  answer different questions.
- **Reconcile amounts by claim and period.** Check sorting before grouped
  shifts, claim boundaries in GRU sequences and row alignment after joins.
  Flag double counting of cumulative payments, inclusion of padding in totals
  or comparisons of log-scale predictions with cash amounts. Compare models
  on the same population and forecast horizon.
- **Check both entry points.** Trace changes in YAML keys, feature ordering
  and shared utilities through the script and notebook. Check that SHAP
  labels still describe the transformed columns in model input order.
  Ignore notebook metadata and execution counts unless they affect results.

## Verification

Use Python 3.13. From the repository root, run `uv sync` for environment
setup and `uv run python -m compileall -q 02_code` for a syntax check.
Run workflow scripts from `02_code/` so relative configuration paths resolve.
Inspect the configuration and local data requirements before a full run.

For a cutoff change, use two synthetic claims with payments before, on and
after the cutoff. Change only a later payment and confirm earlier predictors
stay fixed. For aggregation changes, reconcile the totals by hand.
Prefer focused CPU checks over a full training run for routine review.

Tie each finding to a changed line, a concrete input and the resulting
impact. State which checks ran and what remains unverified. Follow
[SECURITY.md](SECURITY.md) for sensitive findings.
