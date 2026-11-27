"""
CLI entry point to execute Phase 2 Data Preprocessing end-to-end.

Usage:
    python -m ml.preprocessing.run_preprocessing
"""

import json
from ml.configs.preprocessing_config import ARTIFACTS_DIR
from ml.preprocessing.data_preprocessing import run_full_preprocessing


def main() -> None:
    print("Running AgriPredict AI Phase 2 Data Preprocessing...")
    metadata = run_full_preprocessing()

    ea = metadata["engine_a_yield"]
    eb = metadata["engine_b_recommendation"]

    print("\n=== Engine A: Crop Yield Regression ===")
    print(f"  Target crops ({len(ea['target_crops'])}): {ea['target_crops']}")
    print(f"  Cleaned rows:  {ea['total_cleaned_rows']:,}")
    print(
        f"  Train split:   {ea['train_rows']:,} rows ({ea['train_year_range'][0]}-{ea['train_year_range'][1]})"
    )
    print(
        f"  Val split:     {ea['val_rows']:,} rows ({ea['val_year_range'][0]}-{ea['val_year_range'][1]})"
    )
    print(
        f"  Test split:    {ea['test_rows']:,} rows ({ea['test_year_range'][0]}-{ea['test_year_range'][1]})"
    )
    print(f"  Transformed features: {ea['transformed_feature_count']}")

    print("\n=== Engine B: Crop Recommendation Classification ===")
    print(f"  Classes:       {eb['num_classes']} crops")
    print(f"  Cleaned rows:  {eb['total_cleaned_rows']:,}")
    print(f"  Train split:   {eb['train_rows']:,} rows (stratified 80%)")
    print(f"  Test split:    {eb['test_rows']:,} rows (stratified 20%)")
    print(f"  Transformed features: {eb['transformed_feature_count']}")

    print(f"\nMetadata saved to: {ARTIFACTS_DIR / 'preprocessing_metadata.json'}")
    print("Cleaning steps summary (Crop Production):")
    for step in metadata["cleaning_audit"]["crop_production"]["steps"]:
        print(
            f"  - {step['step']:32s}: {step['rows_before']:>7,} -> {step['rows_after']:>7,} "
            f"(removed {step['rows_removed']:>7,})"
        )


if __name__ == "__main__":
    main()
