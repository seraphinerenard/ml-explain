"""LLM narrative generation for model explainability reports."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .inspector import ModelInfo


SYSTEM_PROMPT = """You are an ML engineer writing a model explainability report. \
Given model metadata, feature importance scores, and SHAP analysis results, \
produce a clear, actionable narrative.

Guidelines:
- Lead with the most impactful finding
- Name specific features and their importance values
- Compare rankings across methods (built-in vs permutation vs SHAP) when available
- Flag any disagreements between methods
- Note potential issues (data leakage signals, unexpected top features)
- Suggest actionable next steps (feature engineering, feature removal)
- Use bullet points, keep each point to 1-2 sentences
- Write for a technical audience but remain concise
- Do NOT invent data not present in the input"""


def narrate_model(
    model_info: ModelInfo,
    importance_df: pd.DataFrame,
    shap_summary: str | None = None,
    api_key: str | None = None,
) -> str:
    """Generate a plain-English narrative interpretation using Claude.

    Parameters
    ----------
    model_info : ModelInfo
        Model metadata from inspect_model.
    importance_df : pd.DataFrame
        Feature importance DataFrame.
    shap_summary : str or None
        Text summary of SHAP analysis results.
    api_key : str or None
        Anthropic API key. If None, returns a placeholder.

    Returns
    -------
    str
        Plain-English narrative of the model's behavior.
    """
    if api_key is None:
        return _generate_fallback_narrative(model_info, importance_df, shap_summary)

    import anthropic

    client = anthropic.Anthropic(api_key=api_key)

    context_parts = [
        f"Model type: {model_info.model_type}",
        f"Is classifier: {model_info.is_classifier}",
        f"Is regressor: {model_info.is_regressor}",
        f"Number of features: {model_info.n_features}",
    ]

    if model_info.feature_names:
        context_parts.append(f"Feature names: {', '.join(model_info.feature_names[:30])}")

    if model_info.pipeline_steps:
        context_parts.append(f"Pipeline steps: {', '.join(model_info.pipeline_steps)}")

    # Add importance table
    imp_str = importance_df.head(15).to_string(index=False)
    context_parts.append(f"\nFeature Importance (top 15):\n{imp_str}")

    if shap_summary:
        context_parts.append(f"\nSHAP Analysis Summary:\n{shap_summary}")

    context = "\n".join(context_parts)

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1500,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    "Analyze this model's explainability results and provide insights:\n\n"
                    + context
                ),
            }
        ],
    )

    return response.content[0].text if response.content else ""


def _generate_fallback_narrative(
    model_info: ModelInfo,
    importance_df: pd.DataFrame,
    shap_summary: str | None = None,
) -> str:
    """Generate a basic narrative without an LLM."""
    lines = [
        f"Model Explainability Summary for {model_info.model_type}",
        f"({'Classifier' if model_info.is_classifier else 'Regressor'} "
        f"with {model_info.n_features} features)",
        "",
    ]

    if len(importance_df) > 0:
        lines.append("Top features by importance:")
        for _, row in importance_df.head(5).iterrows():
            feature = row.get("feature", "unknown")
            if "importance_mean" in row:
                val = row["importance_mean"]
                lines.append(f"  - {feature}: {val:.4f}")
            elif "importance" in row:
                val = row["importance"]
                lines.append(f"  - {feature}: {val:.4f}")
            elif "perm_importance_mean" in row:
                val = row["perm_importance_mean"]
                lines.append(f"  - {feature}: {val:.4f}")

    if shap_summary:
        lines.append("")
        lines.append("SHAP Analysis:")
        lines.append(shap_summary)

    return "\n".join(lines)
