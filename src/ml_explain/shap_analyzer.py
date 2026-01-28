"""SHAP analysis module for model explanations."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class ShapResult:
    """Result of SHAP analysis."""

    values: np.ndarray
    expected_value: float | np.ndarray
    feature_names: list[str]


def _is_tree_model(model: Any) -> bool:
    """Check if model supports TreeExplainer."""
    tree_classes = (
        "DecisionTreeClassifier", "DecisionTreeRegressor",
        "RandomForestClassifier", "RandomForestRegressor",
        "GradientBoostingClassifier", "GradientBoostingRegressor",
        "ExtraTreesClassifier", "ExtraTreesRegressor",
        "AdaBoostClassifier", "AdaBoostRegressor",
        "XGBClassifier", "XGBRegressor", "XGBRanker",
        "LGBMClassifier", "LGBMRegressor",
        "CatBoostClassifier", "CatBoostRegressor",
    )
    return type(model).__name__ in tree_classes


def _get_final_estimator(model: Any) -> Any:
    """Unwrap a pipeline to get the final estimator."""
    try:
        from sklearn.pipeline import Pipeline
        if isinstance(model, Pipeline):
            return model.steps[-1][1]
    except ImportError:
        pass
    return model


def compute_shap_values(
    model: Any,
    X: np.ndarray,
    feature_names: list[str] | None = None,
    max_samples: int = 100,
) -> ShapResult:
    """Compute SHAP values for a model and dataset.

    Automatically selects TreeExplainer for tree-based models
    and KernelExplainer for other models.

    Parameters
    ----------
    model : Any
        A fitted model.
    X : array-like
        Feature matrix (numpy array or pandas DataFrame).
    feature_names : list[str] or None
        Feature names.
    max_samples : int
        Maximum background samples for KernelExplainer.

    Returns
    -------
    ShapResult
        Dataclass with SHAP values, expected value, and feature names.

    Raises
    ------
    RuntimeError
        If SHAP computation fails.
    """
    import shap
    import pandas as pd

    if feature_names is None:
        if isinstance(X, pd.DataFrame):
            feature_names = list(X.columns)
        else:
            n_cols = X.shape[1] if hasattr(X, "shape") and len(X.shape) > 1 else 1
            feature_names = [f"feature_{i}" for i in range(n_cols)]

    X_arr = np.asarray(X)
    estimator = _get_final_estimator(model)

    try:
        if _is_tree_model(estimator):
            explainer = shap.TreeExplainer(estimator)
            shap_values = explainer.shap_values(X_arr)
        else:
            background = X_arr
            if len(X_arr) > max_samples:
                indices = np.random.RandomState(42).choice(
                    len(X_arr), max_samples, replace=False
                )
                background = X_arr[indices]

            predict_fn = model.predict
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                explainer = shap.KernelExplainer(predict_fn, background)
                shap_values = explainer.shap_values(X_arr)

        # For classifiers, shap_values can be a list (one per class).
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]

        expected = explainer.expected_value
        if isinstance(expected, (list, np.ndarray)):
            expected = np.asarray(expected)
            if expected.ndim > 0 and len(expected) > 1:
                expected = expected[-1]
            elif expected.ndim > 0:
                expected = expected[0]
            expected = float(expected)
        else:
            expected = float(expected)

        return ShapResult(
            values=np.asarray(shap_values),
            expected_value=expected,
            feature_names=feature_names,
        )

    except Exception as exc:
        raise RuntimeError(f"SHAP computation failed: {exc}") from exc


def plot_shap_summary(
    shap_result: ShapResult,
    output_path: str | Path,
    max_display: int = 20,
) -> Path:
    """Generate and save a SHAP summary bar plot.

    Parameters
    ----------
    shap_result : ShapResult
        Result from compute_shap_values.
    output_path : str or Path
        File path to save the plot.
    max_display : int
        Maximum features to display.

    Returns
    -------
    Path
        Path to the saved plot.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    values = shap_result.values
    if values.ndim == 3:
        mean_abs_shap = np.mean(np.abs(values), axis=(0, 2))
    else:
        mean_abs_shap = np.mean(np.abs(values), axis=0)
    n_features = len(shap_result.feature_names)
    n_display = min(max_display, n_features)

    sorted_idx = np.argsort(mean_abs_shap)[::-1][:n_display]
    sorted_names = [shap_result.feature_names[int(i)] for i in sorted_idx]
    sorted_values = mean_abs_shap[sorted_idx]

    fig, ax = plt.subplots(figsize=(10, max(4, n_display * 0.3)))
    ax.barh(range(n_display), sorted_values[::-1], color="#1f77b4")
    ax.set_yticks(range(n_display))
    ax.set_yticklabels(sorted_names[::-1])
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("SHAP Feature Importance")
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output_path


def plot_shap_waterfall(
    shap_result: ShapResult,
    idx: int,
    output_path: str | Path,
) -> Path:
    """Generate and save a SHAP waterfall plot for a single prediction.

    Parameters
    ----------
    shap_result : ShapResult
        Result from compute_shap_values.
    idx : int
        Index of the sample to explain.
    output_path : str or Path
        File path to save the plot.

    Returns
    -------
    Path
        Path to the saved plot.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sample_shap = shap_result.values[idx]
    if sample_shap.ndim == 2:
        # Multi-class: take mean absolute across classes
        sample_shap = np.mean(np.abs(sample_shap), axis=1)
    n_features = len(shap_result.feature_names)

    sorted_idx = np.argsort(np.abs(sample_shap))[::-1]
    sorted_names = [shap_result.feature_names[int(i)] for i in sorted_idx]
    sorted_values = sample_shap[sorted_idx]

    fig, ax = plt.subplots(figsize=(10, max(4, n_features * 0.3)))
    colors = ["#ff4444" if v > 0 else "#4444ff" for v in sorted_values]
    ax.barh(range(n_features), sorted_values[::-1], color=colors[::-1])
    ax.set_yticks(range(n_features))
    ax.set_yticklabels(sorted_names[::-1])
    ax.set_xlabel("SHAP value")
    ax.set_title(f"SHAP Waterfall - Sample {idx}")
    ax.axvline(x=0, color="black", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output_path
