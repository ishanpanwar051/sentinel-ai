"""Reusable CLI script generating Phase 6 SHAP summary, waterfall, and contribution artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from ml.config import ROOT_DIR, MLConfig
from ml.data.adapters import OperationalDemoDatasetAdapter
from ml.explainability.service import SHAPExplanationService
from ml.features.behavioural import extract_causal_behavioural_features
from ml.preprocessing.cleaner import clean_operational_dataframe
from ml.training.train_pipeline import _chronological_split


def run_phase6_explainability(
    output_dir: Path | None = None,
    n_synthetic: int = 20000,
    config: MLConfig | None = None,
) -> dict:
    cfg = config or MLConfig()
    out_dir = output_dir or (ROOT_DIR / "reports" / "explainability")
    out_dir.mkdir(parents=True, exist_ok=True)

    service = SHAPExplanationService(config=cfg)
    bundle = service.engine.load()

    raw_df, _, _ = OperationalDemoDatasetAdapter().load_or_generate(cfg, n_transactions=n_synthetic)
    cleaned_df, _ = clean_operational_dataframe(raw_df)
    feat_df = extract_causal_behavioural_features(cleaned_df)
    _, _, test_df = _chronological_split(feat_df, "is_fraud", val_size=cfg.val_size, test_size=cfg.test_size)

    feature_cols = [c for c in cfg.numeric_features if c in feat_df.columns] + [
        c for c in cfg.categorical_features if c in feat_df.columns
    ]
    X_test_clean = bundle["imputer"].transform(test_df[feature_cols])
    X_test = bundle["feature_transformer"].transform(X_test_clean)

    artifacts = service.generate_explanation_artifacts(
        X_eval=X_test,
        raw_df_sample=X_test_clean,
        output_dir=out_dir,
        max_summary_samples=300,
    )

    lines = [
        "# SentinelAI Phase 6 — Explainable AI (SHAP) Report",
        "",
        f"- **Model:** `{bundle['best_model_name']}` (`{bundle['model_version']}`)",
        f"- **Explainer Type:** `{type(bundle['shap_explainer']).__name__}` (CPU-friendly)",
        "",
        "## 1. Major Global Fraud Risk Factors (Mean |SHAP|)",
        "",
        "| Rank | Feature | Human Label | Mean |SHAP| | Mean Signed SHAP |",
        "| ---: | :--- | :--- | ---: | ---: |",
    ]
    for rank, item in enumerate(artifacts["global_importance"][:12], start=1):
        lines.append(
            f"| {rank} | `{item['feature']}` | {item['label']} | "
            f"{item['mean_abs_shap']:.5f} | {item['mean_signed_shap']:+.5f} |"
        )

    lines.extend(["", "## 2. Individual Transaction Explanations", ""])
    for tag, case in artifacts["local_cases"].items():
        lines.append(f"### {tag.replace('_', ' ').title()} (Probability: `{case['predicted_probability']:.2%}`)")
        lines.append(f"- **Summary:** {case['explanation_summary']}")
        lines.append("")

    lines.extend(["## 3. Methodological Limitations", ""])
    for lim in artifacts["limitations"]:
        lines.append(f"- {lim}")

    lines.extend(["", "## 4. Generated Visualizations", ""])
    for cp in artifacts["chart_paths"]:
        name = Path(cp).name
        lines.append(f"![{name}]({name})")

    md_path = out_dir / "explainability_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "global_shap_summary.json").write_text(
        json.dumps(artifacts["global_importance"], indent=2), encoding="utf-8"
    )
    return {
        "report_md": str(md_path),
        "charts": artifacts["chart_paths"],
        "top_global_features": [f["feature"] for f in artifacts["global_importance"][:5]],
    }


if __name__ == "__main__":
    print(json.dumps(run_phase6_explainability(), indent=2))
