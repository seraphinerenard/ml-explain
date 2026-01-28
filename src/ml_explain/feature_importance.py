"""Feature importance analysis module."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance as sklearn_perm_importance


def permutation_importance(
    model: Any,
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series,
    n_repeats: int = 10,
    random_state: int = 42,
    feature_names: list[str] | None = None,
) -> pd.DataFrame:
    """Compute permutation importance for a fitted model.

    Parameters
    ----------
    model : Any
        A fitted model with a ``predict`` method.
    X : array-like
        Feature matrix.
    y : array-like
        Target values.
    n_repeats : int
        Number of permutation repeats.
    random_state : int
        Random seed.
    feature_names : list[str] or None
        Feature names. Inferred from X if DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: feature, importance_mean, importance_std
        sorted by importance_mean descending.
    """
    if feature_names is None:
        if isinstance(X, pd.DataFrame):
            feature_names = list(X.columns)
        else:
            n_cols = X.shape[1] if hasattr(X, "shape") and len(X.shape) > 1 else 1
            feature_names = [f"feature_{i}" for i in range(n_cols)]

    result = sklearn_perm_importance(
        model, X, y, n_repeats=n_repeats, random_state=random_state
    )

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def builtin_importance(
    model: Any,
    feature_names: list[str] | None = None,
) -> pd.DataFrame:
    """Extract built-in feature importance from a model.

    Works with models that have ``feature_importances_`` (tree-based)
    or ``coef_`` (linear models).

    Parameters
    ----------
    model : Any
        A fitted model.
    feature_names : list[str] or None
        Feature names.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: feature, importance
        sorted by absolute importance descending.

    Raises
    ------
    AttributeError
        If the model has neither ``feature_importances_`` nor ``coef_``.
    """
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        if coef.ndim > 1:
            importances = np.mean(np.abs(coef), axis=0)
        else:
            importances = np.abs(coef)
    else:
        raise AttributeError(
            f"Model {type(model).__name__} has neither "
            "'feature_importances_' nor 'coef_' attribute."
        )

    if feature_names is None:
        if hasattr(model, "feature_names_in_"):
            feature_names = list(model.feature_names_in_)
        else:
            feature_names = [f"feature_{i}" for i in range(len(importances))]

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    )
    return df.sort_values("importance", ascending=False, key=abs).reset_index(drop=True)


def combined_importance(
    model: Any,
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series,
    feature_names: list[str] | None = None,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute combined importance from built-in and permutation methods.

    Parameters
    ----------
    model : Any
        A fitted model.
    X : array-like
        Feature matrix.
    y : array-like
        Target values.
    feature_names : list[str] or None
        Feature names.
    n_repeats : int
        Number of permutation repeats.
    random_state : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: feature, builtin_importance, perm_importance_mean,
        perm_importance_std. Sorted by perm_importance_mean descending.
    """
    if feature_names is None:
        if isinstance(X, pd.DataFrame):
            feature_names = list(X.columns)
        elif hasattr(model, "feature_names_in_"):
            feature_names = list(model.feature_names_in_)
        else:
            n_cols = X.shape[1] if hasattr(X, "shape") and len(X.shape) > 1 else 1
            feature_names = [f"feature_{i}" for i in range(n_cols)]

    perm_df = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=random_state,
        feature_names=feature_names,
    )

    try:
        builtin_df = builtin_importance(model, feature_names=feature_names)
        builtin_map = dict(zip(builtin_df["feature"], builtin_df["importance"]))
    except AttributeError:
        builtin_map = {name: np.nan for name in feature_names}

    result = pd.DataFrame(
        {
            "feature": perm_df["feature"],
            "builtin_importance": [builtin_map.get(f, np.nan) for f in perm_df["feature"]],
            "perm_importance_mean": perm_df["importance_mean"],
            "perm_importance_std": perm_df["importance_std"],
        }
    )
    return result.sort_values("perm_importance_mean", ascending=False).reset_index(drop=True)
