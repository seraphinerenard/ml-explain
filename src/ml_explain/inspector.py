"""Model introspection module for detecting model type and extracting metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ModelInfo:
    """Information about an ML model."""

    model_type: str
    is_classifier: bool
    is_regressor: bool
    feature_names: list[str]
    n_features: int
    model_params: dict[str, Any]
    supports_shap: bool
    pipeline_steps: list[str] = field(default_factory=list)


def _is_sklearn_model(model: Any) -> bool:
    """Check if a model is a scikit-learn estimator."""
    try:
        from sklearn.base import BaseEstimator

        return isinstance(model, BaseEstimator)
    except ImportError:
        return False


def _is_xgboost_model(model: Any) -> bool:
    """Check if a model is an XGBoost model."""
    try:
        import xgboost as xgb

        return isinstance(model, (xgb.XGBClassifier, xgb.XGBRegressor, xgb.XGBRanker, xgb.Booster))
    except ImportError:
        return False


def _is_pipeline(model: Any) -> bool:
    """Check if a model is a scikit-learn Pipeline."""
    try:
        from sklearn.pipeline import Pipeline

        return isinstance(model, Pipeline)
    except ImportError:
        return False


def _get_model_type(model: Any) -> str:
    """Get a human-readable model type string."""
    cls = type(model)
    module = cls.__module__ or ""
    name = cls.__name__

    if _is_pipeline(model):
        final_step = model.steps[-1][1]
        inner_type = _get_model_type(final_step)
        return f"Pipeline[{inner_type}]"

    if "xgboost" in module.lower():
        return f"XGBoost.{name}"

    if "sklearn" in module or _is_sklearn_model(model):
        parts = module.split(".")
        if len(parts) >= 2:
            return f"sklearn.{parts[-1]}.{name}"
        return f"sklearn.{name}"

    return f"{module}.{name}"


def _is_classifier(model: Any) -> bool:
    """Check if a model is a classifier."""
    try:
        from sklearn.base import is_classifier

        return is_classifier(model)
    except (ImportError, Exception):
        pass

    try:
        import xgboost as xgb

        if isinstance(model, xgb.XGBClassifier):
            return True
    except ImportError:
        pass

    if _is_pipeline(model):
        return _is_classifier(model.steps[-1][1])

    return hasattr(model, "predict_proba") or hasattr(model, "classes_")


def _is_regressor(model: Any) -> bool:
    """Check if a model is a regressor."""
    try:
        from sklearn.base import is_regressor

        return is_regressor(model)
    except (ImportError, Exception):
        pass

    try:
        import xgboost as xgb

        if isinstance(model, xgb.XGBRegressor):
            return True
    except ImportError:
        pass

    if _is_pipeline(model):
        return _is_regressor(model.steps[-1][1])

    return not _is_classifier(model) and hasattr(model, "predict")


def _extract_feature_names(model: Any) -> list[str]:
    """Extract feature names from a model if available."""
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    if hasattr(model, "feature_names"):
        names = model.feature_names
        if names is not None:
            return list(names)

    if _is_pipeline(model):
        for _, step in model.steps:
            names = _extract_feature_names(step)
            if names:
                return names

    if hasattr(model, "n_features_in_"):
        n = model.n_features_in_
        return [f"feature_{i}" for i in range(n)]

    return []


def _get_n_features(model: Any) -> int:
    """Get the number of features the model expects."""
    if hasattr(model, "n_features_in_"):
        return model.n_features_in_

    feature_names = _extract_feature_names(model)
    if feature_names:
        return len(feature_names)

    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        if coef.ndim == 1:
            return coef.shape[0]
        return coef.shape[1]

    if hasattr(model, "feature_importances_"):
        return len(model.feature_importances_)

    return 0


def _supports_shap(model: Any) -> bool:
    """Check if the model supports SHAP analysis."""
    if _is_pipeline(model):
        final = model.steps[-1][1]
        return _supports_shap(final)

    tree_types = (
        "DecisionTree",
        "RandomForest",
        "GradientBoosting",
        "ExtraTrees",
        "AdaBoost",
        "XGB",
        "LightGBM",
        "CatBoost",
    )
    model_name = type(model).__name__
    if any(t.lower() in model_name.lower() for t in tree_types):
        return True

    if hasattr(model, "coef_"):
        return True

    if hasattr(model, "predict"):
        return True

    return False


def _get_pipeline_steps(model: Any) -> list[str]:
    """Get pipeline step names if model is a pipeline."""
    if _is_pipeline(model):
        return [name for name, _ in model.steps]
    return []


def inspect_model(model: Any) -> ModelInfo:
    """Inspect an ML model and return metadata.

    Parameters
    ----------
    model : Any
        A fitted scikit-learn, XGBoost, or compatible model.

    Returns
    -------
    ModelInfo
        Dataclass containing model metadata.
    """
    return ModelInfo(
        model_type=_get_model_type(model),
        is_classifier=_is_classifier(model),
        is_regressor=_is_regressor(model),
        feature_names=_extract_feature_names(model),
        n_features=_get_n_features(model),
        model_params=dict(model.get_params()) if hasattr(model, "get_params") else {},
        supports_shap=_supports_shap(model),
        pipeline_steps=_get_pipeline_steps(model),
    )
