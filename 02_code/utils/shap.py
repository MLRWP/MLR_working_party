"""Expected-gradient explanations of log predictions for tabular and recurrent models."""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch

SEED = 42


def create_background_dataset(X, n_samples=100):
    """Select whole observations, keeping all timesteps of a sampled claim."""
    if n_samples < 1 or not len(X):
        raise ValueError("SHAP needs at least one observation")
    if len(X) <= n_samples:
        return X
    return X[np.random.default_rng(SEED).choice(len(X), n_samples, replace=False)]


class LogModelWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.log(self.model(x) + 1e-9)


@dataclass
class ExplanationBatch:
    """Aligned values, inputs and baselines for a single sample of observations."""

    values: np.ndarray
    inputs: np.ndarray
    valid: np.ndarray
    baselines: np.ndarray
    predictions: np.ndarray
    feature_names: list

    def plot_rows(self):
        # A point represents one valid payment for sequences, one row otherwise.
        return self.values[self.valid], self.inputs[self.valid]

    def totals(self):
        if self.values.ndim == 3:
            return np.where(self.valid[..., None], self.values, 0).sum(axis=1)
        return self.values

    def waterfall(self, index=0):
        # A feature has many values over a claim history. Do not label its
        # summed attribution with any one step's value.
        return shap.Explanation(
            values=self.totals()[index],
            base_values=float(self.baselines[index]),
            data=self.inputs[index] if self.inputs.ndim == 2 else None,
            feature_names=self.feature_names,
        )


class ShapExplainer:
    """Condition recurrent explanations on observed history length.

    For L payments, use the first L payments of training histories with at
    least L observations. This prevents interpolating masks or synthetic zeros.
    Baselines can therefore vary with L.
    """

    def __init__(self, model, background_data, feature_names=None, background_size=100):
        self.model = model
        self.wrapped_model = LogModelWrapper(model)
        self.device = next(model.parameters(), torch.empty(0)).device
        self.background_data = background_data.detach().to(self.device)
        self.background_size = background_size
        self.sequence = background_data.ndim == 3
        width = background_data.shape[-1] - int(self.sequence)
        self.feature_names = list(feature_names) if feature_names is not None else [
            f"Feature_{i}" for i in range(width)
        ]
        if len(self.feature_names) != width:
            raise ValueError("Feature labels must match transformed inputs, excluding the mask")

    @staticmethod
    def _lengths(x):
        mask = x[..., -1]
        lengths = mask.sum(dim=1).long()
        expected = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
        if (lengths < 1).any() or not torch.equal(mask, expected):
            raise ValueError("Expected right-padded payment masks")
        return lengths

    def explain(self, X, max_samples=100, nsamples=200):
        sample = create_background_dataset(X, max_samples).detach().to(self.device)
        background = self.background_data
        if sample.ndim != background.ndim or sample.shape[-1] != background.shape[-1]:
            raise ValueError("SHAP sample and reference feature dimensions differ")
        if self.sequence:
            lengths = self._lengths(sample)
            available = self._lengths(background)
            inputs = sample[..., :-1]
            valid = sample[..., -1].bool().cpu().numpy()
        else:
            lengths = torch.ones(len(sample), dtype=torch.long, device=self.device)
            inputs = sample
            valid = np.ones(len(sample), dtype=bool)

        values = np.zeros(tuple(inputs.shape), dtype=float)
        baselines = np.empty(len(sample))
        predictions = np.empty(len(sample))
        training = self.model.training
        self.model.eval()
        try:
            for length in lengths.unique().tolist():
                selected = lengths == length
                indices = selected.cpu().numpy()
                if self.sequence:
                    reference = background[available >= length, :length, :-1]
                    batch = inputs[selected, :length]
                else:
                    reference, batch = background, inputs
                reference = create_background_dataset(reference, self.background_size)
                with torch.no_grad():
                    baselines[indices] = self.wrapped_model(reference).mean().item()
                    predictions[indices] = self.wrapped_model(batch).cpu().numpy().reshape(-1)
                explainer = shap.GradientExplainer(self.wrapped_model, reference)
                result = explainer.shap_values(batch, nsamples=nsamples, rseed=SEED)
                if isinstance(result, list):
                    result = result[0]
                if result.shape == (*batch.shape, 1):
                    result = result[..., 0]
                if result.shape != batch.shape:
                    raise ValueError("Expected one attribution per input for a scalar model")
                if self.sequence:
                    values[indices, :length] = result
                else:
                    values[indices] = result
        finally:
            self.model.train(training)
        return ExplanationBatch(values, inputs.cpu().numpy(), valid, baselines,
                                predictions, self.feature_names)

    def get_shap_values(self, X, max_samples=100):
        return self.explain(X, max_samples).values


def log_shap_explanations(writer, explainer, X, epoch, prefix="SHAP", max_samples=50):
    """Plot aligned valid steps globally and whole observations locally."""
    batch = explainer.explain(X, max_samples)
    values, inputs = batch.plot_rows()
    names = batch.feature_names
    residual = batch.predictions - batch.baselines - batch.totals().sum(axis=1)
    writer.add_scalar(f"{prefix}/Max_abs_log_residual", float(np.abs(residual).max()), epoch)

    def save(tag, title):
        fig = plt.gcf()
        fig.suptitle(title)
        writer.add_figure(f"{prefix}/{tag}", fig, epoch)
        plt.close(fig)

    unit = "valid payments" if batch.inputs.ndim == 3 else "observations"
    for kind, tag in [("bar", "Summary_Bar"), ("dot", "Summary_Beeswarm")]:
        plt.figure()
        shap.summary_plot(values, inputs, feature_names=names, plot_type=kind,
                          show=False, rng=np.random.default_rng(SEED))
        save(tag, f"Log prediction contributions across {unit}")
    for index, name in enumerate(names):
        shap.dependence_plot(index, values, inputs, feature_names=names,
                             interaction_index=None, show=False)
        save(f"Dependence_Plot/{name}", f"{name} contribution to log prediction")

    shap.plots.waterfall(batch.waterfall(), show=False)
    save("Waterfall", f"Log prediction {batch.predictions[0]:.3f} (residual {residual[0]:.3f})")
