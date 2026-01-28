"""Tests for the CLI module."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from ml_explain.cli import main


@pytest.fixture
def runner():
    return CliRunner()


def test_cli_help(runner):
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "ml-explain" in result.output


def test_cli_version(runner):
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "1.0.0" in result.output


def test_explain_help(runner):
    result = runner.invoke(main, ["explain", "--help"])
    assert result.exit_code == 0
    assert "--model" in result.output
    assert "--data" in result.output
    assert "--target" in result.output
    assert "--no-narrate" in result.output


def test_explain_missing_model(runner):
    result = runner.invoke(main, [
        "explain",
        "--model", "/nonexistent/model.joblib",
        "--data", "/nonexistent/data.csv",
        "--target", "y",
    ])
    assert result.exit_code != 0


def test_explain_missing_data(runner):
    import joblib
    from sklearn.tree import DecisionTreeClassifier

    rng = np.random.RandomState(42)
    X = rng.randn(30, 2)
    y = (X[:, 0] > 0).astype(int)
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "model.joblib"
        joblib.dump(model, str(model_path))

        result = runner.invoke(main, [
            "explain",
            "--model", str(model_path),
            "--data", "/nonexistent/data.csv",
            "--target", "y",
        ])
        assert result.exit_code != 0


def test_explain_wrong_target(runner):
    import joblib
    from sklearn.tree import DecisionTreeClassifier

    rng = np.random.RandomState(42)
    X = rng.randn(30, 2)
    y = (X[:, 0] > 0).astype(int)
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "model.joblib"
        joblib.dump(model, str(model_path))

        data_path = Path(tmpdir) / "data.csv"
        df = pd.DataFrame({"a": rng.randn(30), "b": rng.randn(30), "target": y})
        df.to_csv(str(data_path), index=False)

        result = runner.invoke(main, [
            "explain",
            "--model", str(model_path),
            "--data", str(data_path),
            "--target", "nonexistent_column",
        ])
        assert result.exit_code != 0


def test_explain_end_to_end(runner):
    import joblib
    from sklearn.tree import DecisionTreeClassifier

    rng = np.random.RandomState(42)
    X_data = rng.randn(50, 2)
    y_data = (X_data[:, 0] > 0).astype(int)
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_data, y_data)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "model.joblib"
        joblib.dump(model, str(model_path))

        df = pd.DataFrame({"f0": X_data[:, 0], "f1": X_data[:, 1], "target": y_data})
        data_path = Path(tmpdir) / "data.csv"
        df.to_csv(str(data_path), index=False)

        output_dir = Path(tmpdir) / "output"

        result = runner.invoke(main, [
            "explain",
            "--model", str(model_path),
            "--data", str(data_path),
            "--target", "target",
            "--output-dir", str(output_dir),
            "--no-narrate",
        ])
        assert result.exit_code == 0
        assert "Report saved to" in result.output
        assert (output_dir / "report.html").exists()
