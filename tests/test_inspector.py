"""Tests for the inspector module."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_explain.inspector import inspect_model, ModelInfo


@pytest.fixture
def rf_classifier():
    X = np.random.RandomState(42).randn(100, 4)
    y = (X[:, 0] > 0).astype(int)
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    return model


@pytest.fixture
def linear_regressor():
    X = np.random.RandomState(42).randn(100, 3)
    y = X[:, 0] * 2 + X[:, 1] + np.random.RandomState(42).randn(100) * 0.1
    model = LinearRegression()
    model.fit(X, y)
    return model


@pytest.fixture
def dt_classifier():
    X = np.random.RandomState(42).randn(80, 5)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)
    return model


def test_rf_classifier_detection(rf_classifier):
    info = inspect_model(rf_classifier)
    assert "RandomForest" in info.model_type
    assert info.is_classifier is True
    assert info.is_regressor is False


def test_rf_feature_count(rf_classifier):
    info = inspect_model(rf_classifier)
    assert info.n_features == 4


def test_rf_supports_shap(rf_classifier):
    info = inspect_model(rf_classifier)
    assert info.supports_shap is True


def test_rf_model_params(rf_classifier):
    info = inspect_model(rf_classifier)
    assert "n_estimators" in info.model_params
    assert info.model_params["n_estimators"] == 10


def test_linear_regressor_detection(linear_regressor):
    info = inspect_model(linear_regressor)
    assert "LinearRegression" in info.model_type
    assert info.is_regressor is True
    assert info.is_classifier is False


def test_linear_regressor_feature_count(linear_regressor):
    info = inspect_model(linear_regressor)
    assert info.n_features == 3


def test_dt_classifier_detection(dt_classifier):
    info = inspect_model(dt_classifier)
    assert "DecisionTree" in info.model_type
    assert info.is_classifier is True


def test_dt_supports_shap(dt_classifier):
    info = inspect_model(dt_classifier)
    assert info.supports_shap is True


def test_feature_names_from_dataframe():
    X = pd.DataFrame({"alpha": [1, 2, 3], "beta": [4, 5, 6]})
    y = [0, 1, 0]
    model = LogisticRegression(random_state=42)
    model.fit(X, y)
    info = inspect_model(model)
    assert info.feature_names == ["alpha", "beta"]
    assert info.n_features == 2


def test_pipeline_detection():
    X = np.random.RandomState(42).randn(50, 3)
    y = (X[:, 0] > 0).astype(int)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(random_state=42)),
    ])
    pipe.fit(X, y)
    info = inspect_model(pipe)
    assert "Pipeline" in info.model_type
    assert info.is_classifier is True
    assert len(info.pipeline_steps) == 2
    assert "scaler" in info.pipeline_steps
    assert "clf" in info.pipeline_steps


def test_pipeline_not_pipeline():
    X = np.random.RandomState(42).randn(50, 2)
    y = X[:, 0] * 3
    model = LinearRegression()
    model.fit(X, y)
    info = inspect_model(model)
    assert info.pipeline_steps == []


def test_xgboost_classifier_detection():
    try:
        import xgboost as xgb
        xgb.XGBClassifier()
    except (ImportError, Exception):
        pytest.skip("xgboost not available")
    X = np.random.RandomState(42).randn(80, 3)
    y = (X[:, 0] > 0).astype(int)
    model = xgb.XGBClassifier(n_estimators=5, random_state=42, eval_metric="logloss")
    model.fit(X, y)
    info = inspect_model(model)
    assert "XGBoost" in info.model_type
    assert info.is_classifier is True
    assert info.supports_shap is True


def test_xgboost_regressor_detection():
    try:
        import xgboost as xgb
        xgb.XGBRegressor()
    except (ImportError, Exception):
        pytest.skip("xgboost not available")
    X = np.random.RandomState(42).randn(80, 3)
    y = X[:, 0] * 2 + X[:, 1]
    model = xgb.XGBRegressor(n_estimators=5, random_state=42)
    model.fit(X, y)
    info = inspect_model(model)
    assert "XGBoost" in info.model_type
    assert info.is_regressor is True


def test_model_info_dataclass():
    info = ModelInfo(
        model_type="test",
        is_classifier=True,
        is_regressor=False,
        feature_names=["a", "b"],
        n_features=2,
        model_params={"x": 1},
        supports_shap=True,
        pipeline_steps=[],
    )
    assert info.model_type == "test"
    assert info.n_features == 2


def test_gradient_boosting_detection():
    X = np.random.RandomState(42).randn(60, 3)
    y = (X[:, 0] > 0).astype(int)
    model = GradientBoostingClassifier(n_estimators=5, random_state=42)
    model.fit(X, y)
    info = inspect_model(model)
    assert "GradientBoosting" in info.model_type
    assert info.is_classifier is True
    assert info.supports_shap is True


def test_rf_regressor_detection():
    X = np.random.RandomState(42).randn(80, 4)
    y = X[:, 0] + X[:, 1] * 2
    model = RandomForestRegressor(n_estimators=5, random_state=42)
    model.fit(X, y)
    info = inspect_model(model)
    assert "RandomForest" in info.model_type
    assert info.is_regressor is True
    assert info.is_classifier is False
