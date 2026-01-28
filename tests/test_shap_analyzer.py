"""Tests for the SHAP analyzer module."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ml_explain.shap_analyzer import (
    ShapResult,
    compute_shap_values,
    plot_shap_summary,
    plot_shap_waterfall,
    _is_tree_model,
)


@pytest.fixture
def dt_classifier_data():
    rng = np.random.RandomState(42)
    X = rng.randn(50, 3)
    y = (X[:, 0] > 0).astype(int)
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)
    return model, X, ["f0", "f1", "f2"]


@pytest.fixture
def dt_regressor_data():
    rng = np.random.RandomState(42)
    X = rng.randn(50, 2)
    y = X[:, 0] * 3 + X[:, 1]
    model = DecisionTreeRegressor(random_state=42)
    model.fit(X, y)
    return model, X, ["a", "b"]


def test_compute_shap_values_classifier(dt_classifier_data):
    model, X, names = dt_classifier_data
    result = compute_shap_values(model, X, feature_names=names)
    assert isinstance(result, ShapResult)
    assert result.values.shape[0] == X.shape[0]
    assert len(result.feature_names) == 3
    assert isinstance(result.expected_value, float)


def test_compute_shap_values_regressor(dt_regressor_data):
    model, X, names = dt_regressor_data
    result = compute_shap_values(model, X, feature_names=names)
    assert isinstance(result, ShapResult)
    assert result.values.shape == X.shape
    assert result.feature_names == ["a", "b"]


def test_shap_values_auto_feature_names():
    rng = np.random.RandomState(42)
    X = rng.randn(30, 4)
    y = (X[:, 0] > 0).astype(int)
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)
    result = compute_shap_values(model, X)
    assert len(result.feature_names) == 4
    assert result.feature_names[0] == "feature_0"


def test_plot_shap_summary(dt_classifier_data):
    model, X, names = dt_classifier_data
    result = compute_shap_values(model, X, feature_names=names)
    with tempfile.TemporaryDirectory() as tmpdir:
        output = Path(tmpdir) / "summary.png"
        path = plot_shap_summary(result, output)
        assert path.exists()
        assert path.stat().st_size > 0


def test_plot_shap_waterfall(dt_classifier_data):
    model, X, names = dt_classifier_data
    result = compute_shap_values(model, X, feature_names=names)
    with tempfile.TemporaryDirectory() as tmpdir:
        output = Path(tmpdir) / "waterfall.png"
        path = plot_shap_waterfall(result, 0, output)
        assert path.exists()
        assert path.stat().st_size > 0


def test_plot_shap_waterfall_different_idx(dt_classifier_data):
    model, X, names = dt_classifier_data
    result = compute_shap_values(model, X, feature_names=names)
    with tempfile.TemporaryDirectory() as tmpdir:
        output = Path(tmpdir) / "waterfall_5.png"
        path = plot_shap_waterfall(result, 5, output)
        assert path.exists()


def test_is_tree_model():
    assert _is_tree_model(DecisionTreeClassifier()) is True
    assert _is_tree_model(DecisionTreeRegressor()) is True
    from sklearn.linear_model import LinearRegression
    assert _is_tree_model(LinearRegression()) is False


def test_shap_result_dataclass():
    result = ShapResult(
        values=np.array([[0.1, 0.2], [0.3, 0.4]]),
        expected_value=0.5,
        feature_names=["x", "y"],
    )
    assert result.values.shape == (2, 2)
    assert result.expected_value == 0.5
    assert result.feature_names == ["x", "y"]


def test_plot_creates_parent_dirs():
    result = ShapResult(
        values=np.array([[0.1, 0.2], [0.3, 0.4]]),
        expected_value=0.5,
        feature_names=["x", "y"],
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        output = Path(tmpdir) / "subdir" / "deep" / "summary.png"
        path = plot_shap_summary(result, output)
        assert path.exists()
