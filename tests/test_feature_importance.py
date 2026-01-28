"""Tests for the feature importance module."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier

from ml_explain.feature_importance import (
    permutation_importance,
    builtin_importance,
    combined_importance,
)


@pytest.fixture
def trained_rf():
    rng = np.random.RandomState(42)
    X = pd.DataFrame({
        "important": rng.randn(200),
        "noise1": rng.randn(200),
        "noise2": rng.randn(200),
    })
    y = (X["important"] > 0).astype(int)
    model = RandomForestClassifier(n_estimators=20, random_state=42)
    model.fit(X, y)
    return model, X, y


@pytest.fixture
def trained_lr():
    rng = np.random.RandomState(42)
    X = pd.DataFrame({"a": rng.randn(100), "b": rng.randn(100)})
    y = X["a"] * 3 + rng.randn(100) * 0.1
    model = LinearRegression()
    model.fit(X, y)
    return model, X, y


def test_permutation_importance_shape(trained_rf):
    model, X, y = trained_rf
    result = permutation_importance(model, X, y)
    assert isinstance(result, pd.DataFrame)
    assert "feature" in result.columns
    assert "importance_mean" in result.columns
    assert "importance_std" in result.columns
    assert len(result) == 3


def test_permutation_importance_sorted(trained_rf):
    model, X, y = trained_rf
    result = permutation_importance(model, X, y)
    assert result["importance_mean"].iloc[0] >= result["importance_mean"].iloc[-1]


def test_permutation_importance_with_numpy():
    rng = np.random.RandomState(42)
    X = rng.randn(100, 2)
    y = (X[:, 0] > 0).astype(int)
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)
    result = permutation_importance(model, X, y)
    assert len(result) == 2
    assert result["feature"].iloc[0] == "feature_0" or result["feature"].iloc[0] == "feature_1"


def test_permutation_importance_custom_names():
    rng = np.random.RandomState(42)
    X = rng.randn(80, 2)
    y = (X[:, 0] > 0).astype(int)
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)
    result = permutation_importance(model, X, y, feature_names=["foo", "bar"])
    assert set(result["feature"]) == {"foo", "bar"}


def test_builtin_importance_rf(trained_rf):
    model, _, _ = trained_rf
    result = builtin_importance(model)
    assert isinstance(result, pd.DataFrame)
    assert "feature" in result.columns
    assert "importance" in result.columns
    assert len(result) == 3


def test_builtin_importance_linear(trained_lr):
    model, _, _ = trained_lr
    result = builtin_importance(model)
    assert len(result) == 2
    assert all(result["importance"] >= 0)


def test_builtin_importance_with_names():
    rng = np.random.RandomState(42)
    X = pd.DataFrame({"x1": rng.randn(50), "x2": rng.randn(50)})
    y = (X["x1"] > 0).astype(int)
    model = RandomForestClassifier(n_estimators=5, random_state=42)
    model.fit(X, y)
    result = builtin_importance(model, feature_names=["x1", "x2"])
    assert set(result["feature"]) == {"x1", "x2"}


def test_builtin_importance_no_attribute():
    from sklearn.neighbors import KNeighborsClassifier
    rng = np.random.RandomState(42)
    X = rng.randn(50, 2)
    y = (X[:, 0] > 0).astype(int)
    model = KNeighborsClassifier()
    model.fit(X, y)
    with pytest.raises(AttributeError):
        builtin_importance(model)


def test_combined_importance_columns(trained_rf):
    model, X, y = trained_rf
    result = combined_importance(model, X, y)
    assert "feature" in result.columns
    assert "builtin_importance" in result.columns
    assert "perm_importance_mean" in result.columns
    assert "perm_importance_std" in result.columns
    assert len(result) == 3


def test_combined_importance_sorted(trained_rf):
    model, X, y = trained_rf
    result = combined_importance(model, X, y)
    assert result["perm_importance_mean"].iloc[0] >= result["perm_importance_mean"].iloc[-1]


def test_important_feature_ranks_high(trained_rf):
    model, X, y = trained_rf
    result = combined_importance(model, X, y)
    assert result.iloc[0]["feature"] == "important"


def test_combined_importance_no_builtin():
    """KNN has no builtin importance, combined should still work with NaN."""
    from sklearn.neighbors import KNeighborsClassifier
    rng = np.random.RandomState(42)
    X = pd.DataFrame({"a": rng.randn(60), "b": rng.randn(60)})
    y = (X["a"] > 0).astype(int)
    model = KNeighborsClassifier()
    model.fit(X, y)
    result = combined_importance(model, X, y)
    assert len(result) == 2
    assert result["builtin_importance"].isna().all()
