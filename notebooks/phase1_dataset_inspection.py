"""
Phase 1: Comprehensive Dataset Inspection Script
AgriPredict AI - AI-Based Crop Yield Prediction and Farm Advisory System

This script inspects all raw datasets and generates a detailed report
covering structure, quality, statistics, and suitability for ML tasks.
"""

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path

# ============================================================
# Configuration
# ============================================================
BASE_DIR = Path("/Users/abhishekgupta/Music/AgriPredict-AI")
RAW_DIR = BASE_DIR / "data" / "raw"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Helper Functions
# ============================================================
def section_header(title: str) -> str:
    """Create a formatted section header."""
    return f"\n{'='*80}\n {title}\n{'='*80}\n"

def subsection_header(title: str) -> str:
    """Create a formatted subsection header."""
    return f"\n{'-'*60}\n {title}\n{'-'*60}\n"

def inspect_dataset(df: pd.DataFrame, name: str, filepath: str) -> str:
    """
    Perform comprehensive inspection of a single dataset.
    Returns a formatted string report.
    """
    report = []
    report.append(section_header(f"DATASET: {name}"))
    
    # --- Basic Info ---
    report.append(subsection_header("1. Basic Information"))
    report.append(f"  Filename:        {os.path.basename(filepath)}")
    report.append(f"  File path:       {filepath}")
    file_size = os.path.getsize(filepath)
    if file_size > 1024*1024:
        report.append(f"  File size:       {file_size / (1024*1024):.1f} MB")
    else:
        report.append(f"  File size:       {file_size / 1024:.1f} KB")
    report.append(f"  Rows:            {len(df):,}")
    report.append(f"  Columns:         {len(df.columns)}")
    report.append(f"  Column names:    {list(df.columns)}")
    report.append(f"  Memory usage:    {df.memory_usage(deep=True).sum() / (1024*1024):.2f} MB")
    
    # --- Data Types ---
    report.append(subsection_header("2. Data Types"))
    for col in df.columns:
        report.append(f"  {col:30s}  {str(df[col].dtype):15s}")
    
    # --- First 5 Rows ---
    report.append(subsection_header("3. First 5 Rows"))
    report.append(df.head().to_string(max_colwidth=50))
    
    # --- Last 5 Rows ---
    report.append(subsection_header("4. Last 5 Rows"))
    report.append(df.tail().to_string(max_colwidth=50))
    
    # --- Missing Values ---
    report.append(subsection_header("5. Missing Values"))
    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
    missing_df = pd.DataFrame({
        'Missing Count': missing,
        'Missing %': missing_pct
    })
    report.append(missing_df.to_string())
    total_missing = df.isnull().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    report.append(f"\n  Total missing cells: {total_missing:,} out of {total_cells:,} ({total_missing/total_cells*100:.2f}%)")
    
    # --- Duplicate Analysis ---
    report.append(subsection_header("6. Duplicate Records"))
    exact_dups = df.duplicated().sum()
    report.append(f"  Exact duplicate rows: {exact_dups:,} ({exact_dups/len(df)*100:.2f}%)")
    
    # --- Numerical Columns ---
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        report.append(subsection_header("7. Summary Statistics (Numerical)"))
        stats = df[num_cols].describe().T
        stats['skewness'] = df[num_cols].skew()
        stats['kurtosis'] = df[num_cols].kurtosis()
        report.append(stats.round(4).to_string())
        
        # --- Outlier Analysis (IQR method) ---
        report.append(subsection_header("8. Outlier Analysis (IQR Method)"))
        for col in num_cols:
            series = df[col].dropna()
            if len(series) == 0:
                continue
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers = ((series < lower) | (series > upper)).sum()
            outlier_pct = outliers / len(series) * 100
            report.append(f"  {col:30s}  Q1={q1:12.2f}  Q3={q3:12.2f}  IQR={iqr:12.2f}  "
                         f"Lower={lower:12.2f}  Upper={upper:12.2f}  "
                         f"Outliers={outliers:,} ({outlier_pct:.1f}%)")
    
    # --- Categorical Columns ---
    cat_cols = df.select_dtypes(include=['object', 'string']).columns.tolist()
    if cat_cols:
        report.append(subsection_header("9. Categorical Column Analysis"))
        for col in cat_cols:
            unique_count = df[col].nunique()
            report.append(f"\n  Column: {col}")
            report.append(f"  Unique values: {unique_count}")
            if unique_count <= 30:
                vc = df[col].value_counts()
                report.append(f"  Value counts:\n{vc.to_string()}")
            else:
                report.append(f"  Top 15 values:")
                vc = df[col].value_counts().head(15)
                report.append(f"{vc.to_string()}")
                report.append(f"  Bottom 5 values:")
                vc_bottom = df[col].value_counts().tail(5)
                report.append(f"{vc_bottom.to_string()}")
    
    # --- Correlation (numerical) ---
    if len(num_cols) >= 2:
        report.append(subsection_header("10. Correlation Matrix (Top Pairs)"))
        corr = df[num_cols].corr()
        # Get top correlations (excluding self-correlation)
        pairs = []
        for i in range(len(corr.columns)):
            for j in range(i+1, len(corr.columns)):
                pairs.append({
                    'Feature 1': corr.columns[i],
                    'Feature 2': corr.columns[j],
                    'Correlation': corr.iloc[i, j]
                })
        pairs_df = pd.DataFrame(pairs)
        pairs_df['Abs Correlation'] = pairs_df['Correlation'].abs()
        pairs_df = pairs_df.sort_values('Abs Correlation', ascending=False).head(15)
        report.append(pairs_df[['Feature 1', 'Feature 2', 'Correlation']].to_string(index=False))
    
    return '\n'.join(report)


# ============================================================
# DATASET 1: Crop Production
# ============================================================
print("Loading Dataset 1: crop_production.csv ...")
cp_path = RAW_DIR / "crop_production.csv"
df_cp = pd.read_csv(cp_path)
report_cp = inspect_dataset(df_cp, "Crop Production (India Historical)", str(cp_path))

# Additional crop-production-specific analysis
cp_extra = []
cp_extra.append(subsection_header("11. Crop Production - Domain-Specific Analysis"))

# Year coverage
cp_extra.append(f"  Year range: {df_cp['Year'].unique()[:5]} ... (showing first 5)")
years = sorted(df_cp['Year'].unique())
cp_extra.append(f"  Total unique years: {len(years)}")
cp_extra.append(f"  Year range: {years[0]} to {years[-1]}")

# State coverage
states = sorted(df_cp['State'].unique())
cp_extra.append(f"\n  Total unique states/UTs: {len(states)}")
for s in states:
    count = len(df_cp[df_cp['State'] == s])
    cp_extra.append(f"    {s}: {count:,} records")

# District coverage
districts = df_cp['District'].nunique()
cp_extra.append(f"\n  Total unique districts: {districts}")

# Crop coverage
crops = sorted(df_cp['Crop'].dropna().unique())
cp_extra.append(f"\n  Total unique crops: {len(crops)}")
cp_extra.append(f"  Crops: {crops}")

# Season coverage
seasons = df_cp['Season'].unique()
cp_extra.append(f"\n  Seasons: {list(seasons)}")

# Area and Production units
cp_extra.append(f"\n  Area Units: {df_cp['Area Units'].unique()}")
cp_extra.append(f"  Production Units: {df_cp['Production Units'].unique()}")

# Zero/negative values check
cp_extra.append(f"\n  Zero Area rows: {(df_cp['Area'] == 0).sum()}")
cp_extra.append(f"  Negative Area rows: {(df_cp['Area'] < 0).sum()}")
cp_extra.append(f"  Zero Production rows: {(df_cp['Production'] == 0).sum()}")
cp_extra.append(f"  Negative Production rows: {(df_cp['Production'] < 0).sum()}")
cp_extra.append(f"  Zero Yield rows: {(df_cp['Yield'] == 0).sum()}")
cp_extra.append(f"  Negative Yield rows: {(df_cp['Yield'] < 0).sum()}")
cp_extra.append(f"  NaN Yield rows: {df_cp['Yield'].isna().sum()}")

# Yield distribution for target crops
target_crops = ['Wheat', 'Rice', 'Maize', 'Cotton', 'Sugarcane',
                'Soybean', 'Groundnut', 'Mustard', 'Gram', 'Arhar/Tur']
cp_extra.append(f"\n  Target Crop Coverage:")
for crop in target_crops:
    # Case-insensitive match
    mask = df_cp['Crop'].str.lower() == crop.lower()
    if mask.any():
        subset = df_cp[mask]
        cp_extra.append(f"    {crop}: {len(subset):,} records, "
                       f"Yield range: {subset['Yield'].min():.4f} - {subset['Yield'].max():.4f}, "
                       f"Mean yield: {subset['Yield'].mean():.4f}, "
                       f"States: {subset['State'].nunique()}, "
                       f"Districts: {subset['District'].nunique()}")
    else:
        # Try partial match
        mask2 = df_cp['Crop'].str.lower().str.contains(crop.lower(), na=False)
        if mask2.any():
            matching = df_cp[mask2]['Crop'].unique()
            cp_extra.append(f"    {crop}: Not exact match, but found similar: {list(matching)}")
        else:
            cp_extra.append(f"    {crop}: NOT FOUND in dataset")

report_cp += '\n'.join(cp_extra)


# ============================================================
# DATASET 2: Crop Recommendation
# ============================================================
print("Loading Dataset 2: Crop_recommendation.csv ...")
cr_path = RAW_DIR / "Crop_recommendation.csv"
df_cr = pd.read_csv(cr_path)
report_cr = inspect_dataset(df_cr, "Crop Recommendation", str(cr_path))

# Additional analysis
cr_extra = []
cr_extra.append(subsection_header("11. Crop Recommendation - Domain-Specific Analysis"))
cr_extra.append(f"  Crops in dataset: {sorted(df_cr['label'].unique())}")
cr_extra.append(f"  Total crops: {df_cr['label'].nunique()}")
cr_extra.append(f"\n  Samples per crop:")
for crop, count in df_cr['label'].value_counts().items():
    cr_extra.append(f"    {crop}: {count}")

cr_extra.append(f"\n  Feature ranges (agricultural context):")
for col in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']:
    if col in df_cr.columns:
        cr_extra.append(f"    {col}: min={df_cr[col].min():.2f}, max={df_cr[col].max():.2f}, "
                       f"mean={df_cr[col].mean():.2f}, std={df_cr[col].std():.2f}")

report_cr += '\n'.join(cr_extra)


# ============================================================
# DATASET 3: Weather (NASA POWER)
# ============================================================
print("Loading Dataset 3: nasa_power_daily.csv ...")
wt_path = RAW_DIR / "weather" / "nasa_power_daily.csv"
df_wt = pd.read_csv(wt_path)
report_wt = inspect_dataset(df_wt, "NASA POWER Daily Weather", str(wt_path))

# Additional analysis
wt_extra = []
wt_extra.append(subsection_header("11. Weather - Domain-Specific Analysis"))

# Date range
df_wt['date'] = pd.to_datetime(df_wt['date'], errors='coerce')
wt_extra.append(f"  Date range: {df_wt['date'].min()} to {df_wt['date'].max()}")
wt_extra.append(f"  Total days: {df_wt['date'].nunique()}")

# Geographic coverage
wt_extra.append(f"\n  States: {sorted(df_wt['state'].unique())}")
wt_extra.append(f"  Districts: {sorted(df_wt['district'].unique())}")
wt_extra.append(f"  Unique lat-lon pairs: {df_wt[['latitude','longitude']].drop_duplicates().shape[0]}")

# Records per state-district
wt_extra.append(f"\n  Records per state-district:")
for (state, district), group in df_wt.groupby(['state', 'district']):
    wt_extra.append(f"    {state} - {district}: {len(group):,} records, "
                   f"date range: {group['date'].min().date()} to {group['date'].max().date()}")

# Column descriptions
wt_extra.append(f"\n  Column descriptions (NASA POWER):")
wt_extra.append(f"    T2M:           Temperature at 2 meters (°C) - daily mean")
wt_extra.append(f"    T2M_MAX:       Max temperature at 2 meters (°C)")
wt_extra.append(f"    T2M_MIN:       Min temperature at 2 meters (°C)")
wt_extra.append(f"    PRECTOTCORR:   Precipitation corrected (mm/day)")
wt_extra.append(f"    RH2M:          Relative humidity at 2 meters (%)")

# Negative/unusual values
wt_extra.append(f"\n  Data quality checks:")
wt_extra.append(f"    Negative precipitation rows: {(df_wt['PRECTOTCORR'] < 0).sum()}")
wt_extra.append(f"    Temperature > 50°C rows: {(df_wt['T2M_MAX'] > 50).sum()}")
wt_extra.append(f"    Temperature < -10°C rows: {(df_wt['T2M_MIN'] < -10).sum()}")
wt_extra.append(f"    Humidity > 100% rows: {(df_wt['RH2M'] > 100).sum()}")
wt_extra.append(f"    Humidity < 0% rows: {(df_wt['RH2M'] < 0).sum()}")

report_wt += '\n'.join(wt_extra)


# ============================================================
# DATASET COMPATIBILITY ANALYSIS
# ============================================================
compat = []
compat.append(section_header("DATASET COMPATIBILITY ANALYSIS"))

compat.append(subsection_header("A. Crop Production ↔ Weather Data"))
cp_states = set(df_cp['State'].str.strip().str.lower())
wt_states = set(df_wt['state'].str.strip().str.lower())
common_states = cp_states & wt_states
compat.append(f"  Crop Production states (lowercase): {len(cp_states)}")
compat.append(f"  Weather states (lowercase): {len(wt_states)}")
compat.append(f"  Common states: {common_states}")
compat.append(f"  CP states not in weather: {cp_states - wt_states}")
compat.append(f"  Weather states not in CP: {wt_states - cp_states}")

cp_districts = set(df_cp['District'].str.strip().str.upper())
wt_districts = set(df_wt['district'].str.strip().str.upper())
common_districts = cp_districts & wt_districts
compat.append(f"\n  Crop Production districts: {len(cp_districts)}")
compat.append(f"  Weather districts: {len(wt_districts)}")
compat.append(f"  Common districts: {common_districts}")

# Year overlap
cp_years_raw = df_cp['Year'].unique()
# Parse year from "2001-02" format → take first year
cp_start_years = set()
for y in cp_years_raw:
    try:
        cp_start_years.add(int(str(y).split('-')[0]))
    except:
        pass
wt_years = set(df_wt['date'].dt.year.unique())
compat.append(f"\n  Crop Production year range: {min(cp_start_years)}-{max(cp_start_years)}")
compat.append(f"  Weather year range: {int(min(wt_years))}-{int(max(wt_years))}")
compat.append(f"  Overlapping years: {sorted(cp_start_years & wt_years)}")

compat.append(subsection_header("B. Crop Production ↔ Crop Recommendation"))
compat.append(f"  These datasets serve DIFFERENT ML tasks:")
compat.append(f"    - Crop Production → Yield REGRESSION (predict tonnes/hectare)")
compat.append(f"    - Crop Recommendation → Crop CLASSIFICATION (predict best crop)")
compat.append(f"  They should NOT be merged. They are independent pipelines.")
compat.append(f"  Crop Production has: State, District, Year, Season, Area, Production")
compat.append(f"  Crop Recommendation has: N, P, K, temperature, humidity, pH, rainfall")
compat.append(f"  No common join keys exist between them.")

cr_crops = set(df_cr['label'].str.strip().str.lower())
cp_crops_set = set(df_cp['Crop'].str.strip().str.lower())
compat.append(f"\n  Crops in Recommendation dataset: {sorted(cr_crops)}")
compat.append(f"  Crops also in Production dataset: {sorted(cr_crops & cp_crops_set)}")
compat.append(f"  Crops in Recommendation but NOT in Production: {sorted(cr_crops - cp_crops_set)}")

compat.append(subsection_header("C. Crop Recommendation ↔ Weather Data"))
compat.append(f"  Crop Recommendation has its own temperature, humidity, rainfall columns.")
compat.append(f"  It does NOT have state/district/date columns.")
compat.append(f"  Therefore it CANNOT be merged with weather data.")
compat.append(f"  The recommendation model will use its own built-in features.")

compat.append(subsection_header("D. Merge Strategy Summary"))
compat.append(f"  MERGEABLE:")
compat.append(f"    - Crop Production + Weather → Enrich yield model with weather features")
compat.append(f"      Join keys: State, District, Year/Season (needs date alignment)")
compat.append(f"      Type: Many-to-many (daily weather → aggregate to season level)")
compat.append(f"      LIMITATION: Weather data covers very few districts!")
compat.append(f"")
compat.append(f"  NOT MERGEABLE:")
compat.append(f"    - Crop Recommendation is a standalone classification dataset")
compat.append(f"    - No shared keys with production or weather data")

report_compat = '\n'.join(compat)


# ============================================================
# ML TASK DEFINITIONS
# ============================================================
tasks = []
tasks.append(section_header("PROPOSED ML TASK DEFINITIONS"))

tasks.append(subsection_header("Task 1: Crop Yield Prediction (Regression)"))
tasks.append(f"  Dataset: crop_production.csv (possibly enriched with weather)")
tasks.append(f"  Target: Yield (tonnes/hectare) - already pre-computed in dataset")
tasks.append(f"  Features: State, District, Crop, Season, Year, Area")
tasks.append(f"            + Weather features IF weather data coverage is sufficient")
tasks.append(f"  Model type: Supervised regression")
tasks.append(f"  Validation: Time-based split (train on earlier years, test on later)")
tasks.append(f"  Key challenge: 345K rows but Yield column has NaN values to investigate")

tasks.append(subsection_header("Task 2: Crop Recommendation (Classification)"))
tasks.append(f"  Dataset: Crop_recommendation.csv")
tasks.append(f"  Target: label (crop name)")
tasks.append(f"  Features: N, P, K, temperature, humidity, ph, rainfall")
tasks.append(f"  Model type: Supervised multi-class classification")
tasks.append(f"  Validation: Stratified k-fold cross-validation")
tasks.append(f"  Key strength: Clean dataset, 2200 rows, balanced classes (100 per crop)")

tasks.append(subsection_header("Task 3: Farm Advisory (Hybrid Engine)"))
tasks.append(f"  Sources: Rule-based engine + RAG (PDF documents) + LLM")
tasks.append(f"  PDFs available: pau_kharif.pdf, pau_rabi.pdf")
tasks.append(f"  NOT an ML training task — built in Phase 7")

report_tasks = '\n'.join(tasks)


# ============================================================
# SAVE FULL REPORT
# ============================================================
full_report = '\n'.join([
    report_cp,
    report_cr,
    report_wt,
    report_compat,
    report_tasks
])

report_path = REPORTS_DIR / "phase1_dataset_inspection_report.txt"
with open(report_path, 'w') as f:
    f.write(full_report)

print(f"\n✅ Full report saved to: {report_path}")
print(f"   Report size: {os.path.getsize(report_path) / 1024:.1f} KB")
print("\n" + "="*80)
print(" SUMMARY")
print("="*80)
print(f"\n  Dataset 1: crop_production.csv     → {len(df_cp):>10,} rows × {len(df_cp.columns)} cols  ({os.path.getsize(cp_path)/1024/1024:.1f} MB)")
print(f"  Dataset 2: Crop_recommendation.csv → {len(df_cr):>10,} rows × {len(df_cr.columns)} cols  ({os.path.getsize(cr_path)/1024:.0f} KB)")
print(f"  Dataset 3: nasa_power_daily.csv    → {len(df_wt):>10,} rows × {len(df_wt.columns)} cols  ({os.path.getsize(wt_path)/1024:.0f} KB)")
print(f"  PDFs:      pau_kharif.pdf (4.1 MB), pau_rabi.pdf (4.7 MB)")
print(f"\n  Total data points: {len(df_cp) + len(df_cr) + len(df_wt):,}")
print("\nDone.")
