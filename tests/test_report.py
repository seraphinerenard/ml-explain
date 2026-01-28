"""Tests for the report module."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.linear_model import LinearRegression

from ml_explain.report import generate_report, ReportResult, _build_importance_table


@pytest.fixture
def rf_model_data():
    rng = np.random.RandomState(42)
    X = pd.DataFrame({
        "feat_a": rng.randn(80),
        "feat_b": rng.randn(80),
        "feat_c": rng.randn(80),
    })
    y = (X["feat_a"] > 0).astype(int)
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    return model, X, y


@pytest.fixture
def dt_regressor_data():
    rng = np.random.RandomState(42)
    X = pd.DataFrame({"x": rng.randn(60), "y": rng.randn(60)})
    target = X["x"] * 2 + X["y"]
    model = DecisionTreeRegressor(random_state=42)
    model.fit(X, target)
    return model, X, target


def test_generate_report_returns_result(rf_model_data):
    model, X, y = rf_model_data
    with tempfile.TemporaryDirectory() as tmpdir:
        result = generate_report(model, X, y, output_dir=tmpdir, no_narrate=True)
        assert isinstance(result, ReportResult)
        assert Path(result.html_path).exists()


def test_report_html_contains_model_info(rf_model_data):
    model, X, y = rf_model_data
    with tempfile.TemporaryDirectory() as tmpdir:
        result = generate_report(model, X, y, output_dir=tmpdir, no_narrate=True)
        html = Path(result.html_path).read_text()
        assert "RandomForest" in html
        assert "Feature Importance" in html
        assert "Classifier" in html


def test_report_generates_charts(rf_model_data):
    model, X, y = rf_model_data
    with tempfile.TemporaryDirectory() as tmpdir:
        result = generate_report(model, X, y, output_dir=tmpdir, no_narrate=True)
        assert len(result.charts) > 0
        for chart in result.charts:
            assert Path(chart).exists()


def test_report_regressor(dt_regressor_data):
    model, X, y = dt_regressor_data
    with tempfile.TemporaryDirectory() as tmpdir:
        result = generate_report(model, X, y, output_dir=tmpdir, no_narrate=True)
        html = Path(result.html_path).read_text()
        assert "Regressor" in html


def test_report_with_narrative_mocked(rf_model_data):
    model, X, y = rf_model_data
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("ml_explain.report.narrate_model") as mock_narrate:
            mock_narrate.return_value = "Test narrative about feature importance."
            result = generate_report(model, X, y, api_key="fake-key",
                                     output_dir=tmpdir, no_narrate=False)
            html = Path(result.html_path).read_text()
            assert "AI Interpretation" in html
            assert "Test narrative" in html
            assert result.narrative == "Test narrative about feature importance."


def test_report_no_narrate_flag(rf_model_data):
    model, X, y = rf_model_data
    with tempfile.TemporaryDirectory() as tmpdir:
        result = generate_report(model, X, y, output_dir=tmpdir, no_narrate=True)
        assert result.narrative == ""


def test_build_importance_table():
    df = pd.DataFrame({
        "feature": ["a", "b"],
        "importance": [0.8, 0.2],
    })
    html = _build_importance_table(df)
    assert "<table>" in html
    assert "a" in html
    assert "0.8000" in html


def test_report_result_dataclass():
    r = ReportResult(html_path="/tmp/test.html", charts=["/tmp/chart.png"], narrative="text")
    assert r.html_path == "/tmp/test.html"
    assert len(r.charts) == 1
    assert r.narrative == "text"


def test_report_with_numpy_arrays():
    rng = np.random.RandomState(42)
    X = rng.randn(50, 3)
    y = (X[:, 0] > 0).astype(int)
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)
    with tempfile.TemporaryDirectory() as tmpdir:
        result = generate_report(model, X, y, output_dir=tmpdir, no_narrate=True)
        assert Path(result.html_path).exists()
