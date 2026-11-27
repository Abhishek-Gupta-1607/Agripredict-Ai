"""
CLI entry point to execute Phase 6 SHAP Global & Local Explainability Analysis.

Usage:
    python -m ml.explainability.run_shap_analysis
"""

from ml.explainability.shap_explainer import explain_prediction, generate_global_shap_analysis


def main() -> None:
    print("Running AgriPredict AI Phase 6: SHAP Explainability Analysis...")
    summary = generate_global_shap_analysis()

    print(f"\nSHAP Model Baseline Expected Yield: {summary['baseline_yield_t_ha']} tonnes/ha")
    print(f"Test sample analyzed: {summary['sample_size_analyzed']} rows")
    print("\nTop 5 Grouped Features by Mean |SHAP|:")
    for i, item in enumerate(summary["top_5_grouped_features"], start=1):
        print(f"  {i}. {item['label']:45s}  mean|SHAP| = {item['mean_abs_shap']:.4f} t/ha")

    # Demonstrate explain_prediction(input_data) on a Punjab Wheat query
    demo_input = {
        "state": "Punjab",
        "district": "Ludhiana",
        "crop": "Wheat",
        "season": "Rabi",
        "area_hectares": 5.0,
        "prediction_year": 2020,
    }
    exp = explain_prediction(demo_input)
    print("\nSample Local Explanation (Punjab / Ludhiana / Wheat / Rabi / 5 ha):")
    print(f"  Predicted Yield: {exp['predicted_yield_t_ha']:.4f} t/ha (Baseline: {exp['baseline_yield_t_ha']:.4f} t/ha)")
    print("  Top 3 Contributing Features:")
    for item in exp["top_3_contributors"]:
        print(f"    - {item['explanation']}")
    print(f"  Disclaimer: {exp['disclaimer']}")


if __name__ == "__main__":
    main()
