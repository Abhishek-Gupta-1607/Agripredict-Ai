"""
Phase 1: EDA Visualizations - Generate HTML-based charts
AgriPredict AI

Since matplotlib is not available in the sandbox, we generate
summary statistics as CSV files for visualization in the frontend
and create text-based summaries for immediate analysis.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path

BASE_DIR = Path("/Users/abhishekgupta/Music/AgriPredict-AI")
RAW_DIR = BASE_DIR / "data" / "raw"
FIGURES_DIR = BASE_DIR / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Load datasets
# ============================================================
df_cp = pd.read_csv(RAW_DIR / "crop_production.csv")
df_cr = pd.read_csv(RAW_DIR / "Crop_recommendation.csv")
df_wt = pd.read_csv(RAW_DIR / "weather" / "nasa_power_daily.csv")
df_wt['date'] = pd.to_datetime(df_wt['date'], errors='coerce')

# ============================================================
# 1. Crop Production EDA Data
# ============================================================

# --- Crop-wise yield stats ---
target_crops_map = {
    'Rice': 'Rice', 'Wheat': 'Wheat', 'Maize': 'Maize',
    'Sugarcane': 'Sugarcane', 'Groundnut': 'Groundnut',
    'Cotton(lint)': 'Cotton', 'Rapeseed &Mustard': 'Mustard',
    'Gram': 'Gram/Chickpea', 'Arhar/Tur': 'Arhar/Tur (Pigeon Pea)',
    'Soyabean': 'Soybean'
}

# Filter to key crops and valid yields
df_key = df_cp[df_cp['Crop'].isin(target_crops_map.keys())].copy()
df_key = df_key[df_key['Yield'].notna() & (df_key['Yield'] > 0)]

# Extract start year from "2001-02" format
df_key['StartYear'] = df_key['Year'].str.split('-').str[0].astype(int)

crop_yield_stats = df_key.groupby('Crop').agg(
    Records=('Yield', 'count'),
    Mean_Yield=('Yield', 'mean'),
    Median_Yield=('Yield', 'median'),
    Std_Yield=('Yield', 'std'),
    Min_Yield=('Yield', 'min'),
    Max_Yield=('Yield', 'max'),
    P5_Yield=('Yield', lambda x: x.quantile(0.05)),
    P95_Yield=('Yield', lambda x: x.quantile(0.95)),
    States=('State', 'nunique'),
    Districts=('District', 'nunique')
).round(4)
crop_yield_stats.to_csv(FIGURES_DIR / "crop_yield_stats.csv")
print("1. Crop yield stats saved")

# --- Year-wise yield trends for key crops ---
yearly_trends = df_key.groupby(['Crop', 'StartYear']).agg(
    Mean_Yield=('Yield', 'mean'),
    Median_Yield=('Yield', 'median'),
    Total_Production=('Production', 'sum'),
    Total_Area=('Area', 'sum'),
    Records=('Yield', 'count')
).round(4).reset_index()
yearly_trends.to_csv(FIGURES_DIR / "yearly_yield_trends.csv", index=False)
print("2. Yearly yield trends saved")

# --- State-wise statistics for top states ---
state_stats = df_key.groupby('State').agg(
    Records=('Yield', 'count'),
    Mean_Yield=('Yield', 'mean'),
    Crops=('Crop', 'nunique'),
    Districts=('District', 'nunique')
).round(4).sort_values('Records', ascending=False)
state_stats.to_csv(FIGURES_DIR / "state_stats.csv")
print("3. State-wise stats saved")

# --- Season distribution ---
season_dist = df_cp['Season'].value_counts().reset_index()
season_dist.columns = ['Season', 'Count']
season_dist.to_csv(FIGURES_DIR / "season_distribution.csv", index=False)
print("4. Season distribution saved")

# --- Production units issue analysis ---
prod_units = df_cp.groupby('Production Units').agg(
    Records=('Yield', 'count'),
    Crops=('Crop', 'nunique')
).reset_index()
prod_units.to_csv(FIGURES_DIR / "production_units.csv", index=False)

non_tonnes = df_cp[df_cp['Production Units'] != 'Tonnes']
print(f"\n5. CRITICAL FINDING: Non-Tonnes production units:")
print(f"   Bales: {len(df_cp[df_cp['Production Units'] == 'Bales'])} records → Crops: {df_cp[df_cp['Production Units'] == 'Bales']['Crop'].unique()}")
print(f"   Nuts:  {len(df_cp[df_cp['Production Units'] == 'Nuts'])} records → Crops: {df_cp[df_cp['Production Units'] == 'Nuts']['Crop'].unique()}")

# --- Yield outlier investigation ---
print(f"\n6. YIELD OUTLIER INVESTIGATION:")
for crop in target_crops_map:
    subset = df_key[df_key['Crop'] == crop]
    if len(subset) == 0:
        continue
    p99 = subset['Yield'].quantile(0.99)
    extreme = subset[subset['Yield'] > p99]
    if len(extreme) > 0:
        print(f"   {crop}: P99={p99:.2f}, max={subset['Yield'].max():.2f}, "
              f"extreme records (>P99): {len(extreme)}")
        if subset['Yield'].max() > 10 * p99:
            print(f"      ⚠️  MAX is {subset['Yield'].max()/p99:.0f}x the P99 — likely data error!")

# --- Missing value pattern ---
missing_pattern = df_cp[df_cp['Production'].isna()][['State', 'Crop', 'Year', 'Season']].copy()
missing_by_state = missing_pattern.groupby('State').size().sort_values(ascending=False).head(10)
print(f"\n7. Missing Production values by state (top 10):")
print(missing_by_state.to_string())

# ============================================================
# 2. Crop Recommendation EDA Data
# ============================================================

# Per-crop feature means
cr_crop_means = df_cr.groupby('label')[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].mean().round(2)
cr_crop_means.to_csv(FIGURES_DIR / "cr_crop_feature_means.csv")
print("\n8. Crop recommendation feature means saved")

# Feature correlations
cr_corr = df_cr[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].corr().round(4)
cr_corr.to_csv(FIGURES_DIR / "cr_feature_correlations.csv")
print("9. Crop recommendation correlations saved")

# ============================================================
# 3. Weather EDA Data
# ============================================================

# Monthly weather averages
df_wt['month'] = df_wt['date'].dt.month
df_wt['year'] = df_wt['date'].dt.year
monthly_weather = df_wt.groupby(['district', 'month']).agg(
    Avg_Temp=('T2M', 'mean'),
    Max_Temp=('T2M_MAX', 'mean'),
    Min_Temp=('T2M_MIN', 'mean'),
    Avg_Precip=('PRECTOTCORR', 'mean'),
    Total_Precip=('PRECTOTCORR', 'sum'),
    Avg_Humidity=('RH2M', 'mean')
).round(2).reset_index()
monthly_weather.to_csv(FIGURES_DIR / "monthly_weather.csv", index=False)
print("10. Monthly weather averages saved")

# Yearly weather
yearly_weather = df_wt.groupby(['district', 'year']).agg(
    Avg_Temp=('T2M', 'mean'),
    Total_Precip=('PRECTOTCORR', 'sum'),
    Avg_Humidity=('RH2M', 'mean'),
    Max_Temp_Year=('T2M_MAX', 'max'),
    Min_Temp_Year=('T2M_MIN', 'min')
).round(2).reset_index()
yearly_weather.to_csv(FIGURES_DIR / "yearly_weather.csv", index=False)
print("11. Yearly weather saved")

# ============================================================
# 4. Cross-dataset compatibility detail
# ============================================================

# Punjab crop production records
punjab_cp = df_cp[df_cp['State'].str.lower() == 'punjab']
punjab_districts = punjab_cp['District'].unique()
print(f"\n12. Punjab districts in Crop Production: {len(punjab_districts)}")
print(f"    Districts: {sorted(punjab_districts)}")

ludhiana_cp = punjab_cp[punjab_cp['District'].str.upper() == 'LUDHIANA']
amritsar_cp = punjab_cp[punjab_cp['District'].str.upper() == 'AMRITSAR']
print(f"    Ludhiana records: {len(ludhiana_cp)}, Crops: {ludhiana_cp['Crop'].nunique()}")
print(f"    Amritsar records: {len(amritsar_cp)}, Crops: {amritsar_cp['Crop'].nunique()}")

# Save Punjab subset for merge analysis
punjab_summary = punjab_cp.groupby(['District', 'Crop', 'Season']).agg(
    Records=('Yield', 'count'),
    Mean_Yield=('Yield', 'mean')
).round(4).reset_index()
punjab_summary.to_csv(FIGURES_DIR / "punjab_crop_production.csv", index=False)
print("13. Punjab crop production summary saved")

print("\n✅ All EDA data files saved to reports/figures/")
print(f"   Files: {[f.name for f in FIGURES_DIR.glob('*.csv')]}")
