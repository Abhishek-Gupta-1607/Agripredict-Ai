"""
Phase 1: Generate EDA Figures (SVG format, dependency-free)
AgriPredict AI

Generates clean vector visualizations in reports/figures/ using only
Python standard library, pandas, and numpy (works offline without matplotlib).
"""

import html
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path("/Users/abhishekgupta/Music/AgriPredict-AI")
RAW_DIR = BASE_DIR / "data" / "raw"
FIGURES_DIR = BASE_DIR / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def svg_header(width: int, height: int, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', sans-serif; background:#ffffff;">\n'
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>\n'
        f'  <text x="{width/2}" y="32" text-anchor="middle" font-size="18" font-weight="700" fill="#1e293b">{html.escape(title)}</text>\n'
    )


def generate_crop_yield_boxplot_svg(df_cp: pd.DataFrame) -> Path:
    """Horizontal boxplot-style summary (P5, Q1, Median, Q3, P95) for Tonnes crops."""
    crops = [
        "Wheat", "Rice", "Maize", "Groundnut",
        "Soyabean", "Gram", "Arhar/Tur", "Rapeseed &Mustard"
    ]
    sub = df_cp[(df_cp["Crop"].isin(crops)) & (df_cp["Production"].notna()) & (df_cp["Area"] > 0)].copy()

    stats = []
    for c in crops:
        s = sub[sub["Crop"] == c]["Yield"]
        stats.append({
            "crop": c,
            "count": len(s),
            "p5": s.quantile(0.05),
            "q1": s.quantile(0.25),
            "med": s.median(),
            "q3": s.quantile(0.75),
            "p95": s.quantile(0.95),
            "max": s.max(),
        })
    stats.sort(key=lambda x: x["med"], reverse=True)

    w, h = 900, 480
    left, right, top, bottom = 175, 60, 75, 60
    plot_w = w - left - right
    max_x = 6.5

    parts = [svg_header(w, h, "Crop Yield Distribution (P5 - Q1 - Median - Q3 - P95, Tonnes/Hectare)")]
    parts.append(f'  <text x="{w/2}" y="54" text-anchor="middle" font-size="12" fill="#64748b">Excludes Sugarcane (median 55.4 t/ha) &amp; non-Tonnes crops (Cotton, Coconut); missing Production rows excluded</text>\n')

    # Grid lines
    for tick in np.arange(0, max_x + 0.5, 1.0):
        x = left + (tick / max_x) * plot_w
        parts.append(f'  <line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{h-bottom}" stroke="#e2e8f0" stroke-width="1"/>\n')
        parts.append(f'  <text x="{x:.1f}" y="{h-bottom+20}" text-anchor="middle" font-size="11" fill="#475569">{tick:.0f}</text>\n')

    parts.append(f'  <text x="{left + plot_w/2}" y="{h-15}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Yield (Tonnes / Hectare)</text>\n')

    row_h = (h - top - bottom) / len(stats)
    for i, st in enumerate(stats):
        yc = top + (i + 0.5) * row_h
        def sx(val: float) -> float:
            return left + (min(val, max_x) / max_x) * plot_w

        x_p5, x_q1, x_med, x_q3, x_p95 = sx(st["p5"]), sx(st["q1"]), sx(st["med"]), sx(st["q3"]), sx(st["p95"])

        # Label
        parts.append(f'  <text x="{left-12}" y="{yc+4:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">{html.escape(st["crop"])}</text>\n')
        # Whisker P5-P95
        parts.append(f'  <line x1="{x_p5:.1f}" y1="{yc:.1f}" x2="{x_p95:.1f}" y2="{yc:.1f}" stroke="#94a3b8" stroke-width="2"/>\n')
        parts.append(f'  <line x1="{x_p5:.1f}" y1="{yc-6:.1f}" x2="{x_p5:.1f}" y2="{yc+6:.1f}" stroke="#94a3b8" stroke-width="2"/>\n')
        parts.append(f'  <line x1="{x_p95:.1f}" y1="{yc-6:.1f}" x2="{x_p95:.1f}" y2="{yc+6:.1f}" stroke="#94a3b8" stroke-width="2"/>\n')
        # IQR Box
        bw = max(x_q3 - x_q1, 2.0)
        parts.append(f'  <rect x="{x_q1:.1f}" y="{yc-11:.1f}" width="{bw:.1f}" height="22" rx="3" fill="#22c55e" fill-opacity="0.75" stroke="#15803d" stroke-width="1.5"/>\n')
        # Median line
        parts.append(f'  <line x1="{x_med:.1f}" y1="{yc-12:.1f}" x2="{x_med:.1f}" y2="{yc+12:.1f}" stroke="#0f172a" stroke-width="2.5"/>\n')
        # Annotation
        parts.append(f'  <text x="{x_p95+8:.1f}" y="{yc+4:.1f}" font-size="10" fill="#475569">med={st["med"]:.2f} (max={st["max"]:.1f}, n={st["count"]:,})</text>\n')

    parts.append("</svg>\n")
    out = FIGURES_DIR / "fig1_crop_yield_distribution.svg"
    out.write_text("".join(parts))
    return out


def generate_top_states_svg(df_cp: pd.DataFrame) -> Path:
    """Top 15 states by record count + missing production count stacked bar."""
    grp = df_cp.groupby("State").agg(
        total=("Yield", "size"),
        missing_prod=("Production", lambda s: s.isna().sum()),
    ).sort_values("total", ascending=False).head(15)

    w, h = 900, 520
    left, right, top, bottom = 180, 70, 70, 55
    plot_w = w - left - right
    max_val = int(grp["total"].max() * 1.1)

    parts = [svg_header(w, h, "Top 15 States by Record Count (crop_production.csv)")]
    parts.append(f'  <text x="{w/2}" y="52" text-anchor="middle" font-size="12" fill="#64748b">Green: Valid Production | Red: Missing Production (note: Haryana has 1,374 missing Production rows)</text>\n')

    for tick in range(0, 50000, 10000):
        x = left + (tick / max_val) * plot_w
        parts.append(f'  <line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{h-bottom}" stroke="#e2e8f0" stroke-width="1"/>\n')
        parts.append(f'  <text x="{x:.1f}" y="{h-bottom+18}" text-anchor="middle" font-size="11" fill="#475569">{tick//1000}k</text>\n')

    row_h = (h - top - bottom) / len(grp)
    for i, (state, row) in enumerate(grp.iterrows()):
        y = top + i * row_h + 4
        bh = row_h - 8
        valid_w = ((row["total"] - row["missing_prod"]) / max_val) * plot_w
        miss_w = (row["missing_prod"] / max_val) * plot_w

        parts.append(f'  <text x="{left-10}" y="{y + bh*0.7:.1f}" text-anchor="end" font-size="11.5" fill="#1e293b">{html.escape(state)}</text>\n')
        parts.append(f'  <rect x="{left}" y="{y:.1f}" width="{valid_w:.1f}" height="{bh:.1f}" rx="2" fill="#0ea5e9"/>\n')
        if miss_w > 0.5:
            parts.append(f'  <rect x="{left+valid_w:.1f}" y="{y:.1f}" width="{max(miss_w, 2.0):.1f}" height="{bh:.1f}" fill="#ef4444"/>\n')
        parts.append(f'  <text x="{left+valid_w+miss_w+6:.1f}" y="{y + bh*0.7:.1f}" font-size="10.5" fill="#334155">{int(row["total"]):,}</text>\n')

    parts.append("</svg>\n")
    out = FIGURES_DIR / "fig2_top_states_coverage.svg"
    out.write_text("".join(parts))
    return out


def generate_yearly_trends_svg(df_cp: pd.DataFrame) -> Path:
    """Median yield over time (1997-2019) for Wheat, Rice, Maize, Groundnut."""
    crops = [("Wheat", "#eab308"), ("Rice", "#22c55e"), ("Maize", "#3b82f6"), ("Groundnut", "#ef4444")]
    sub = df_cp[
        (df_cp["Crop"].isin([c[0] for c in crops]))
        & (df_cp["Production"].notna())
        & (df_cp["Area"] > 0)
        & (df_cp["Year"] != "2020-21")
    ].copy()
    sub["StartYear"] = sub["Year"].str.split("-").str[0].astype(int)
    trend = sub.groupby(["Crop", "StartYear"])["Yield"].median().reset_index()

    w, h = 900, 460
    left, right, top, bottom = 75, 140, 70, 60
    plot_w, plot_h = w - left - right, h - top - bottom
    min_yr, max_yr = 1997, 2019
    max_y = 3.5

    parts = [svg_header(w, h, "Median Crop Yield Trends Across India (1997-2019)")]
    parts.append(f'  <text x="{w/2}" y="52" text-anchor="middle" font-size="12" fill="#64748b">Using median yield (robust against extreme data-entry outliers); 2020-21 excluded (incomplete)</text>\n')

    for yv in np.arange(0, max_y + 0.5, 0.5):
        yp = top + plot_h - (yv / max_y) * plot_h
        parts.append(f'  <line x1="{left}" y1="{yp:.1f}" x2="{w-right}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-width="1"/>\n')
        parts.append(f'  <text x="{left-10}" y="{yp+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv:.1f}</text>\n')

    for yr in range(1997, 2020, 2):
        xp = left + ((yr - min_yr) / (max_yr - min_yr)) * plot_w
        parts.append(f'  <line x1="{xp:.1f}" y1="{top}" x2="{xp:.1f}" y2="{h-bottom}" stroke="#f1f5f9" stroke-width="1"/>\n')
        parts.append(f'  <text x="{xp:.1f}" y="{h-bottom+20}" text-anchor="middle" font-size="11" fill="#475569">{yr}</text>\n')

    parts.append(f'  <text x="22" y="{top+plot_h/2}" text-anchor="middle" transform="rotate(-90 22 {top+plot_h/2})" font-size="12" font-weight="600" fill="#334155">Median Yield (t/ha)</text>\n')

    for idx, (crop, color) in enumerate(crops):
        ct = trend[trend["Crop"] == crop].sort_values("StartYear")
        pts = []
        for _, r in ct.iterrows():
            xp = left + ((r["StartYear"] - min_yr) / (max_yr - min_yr)) * plot_w
            yp = top + plot_h - (min(r["Yield"], max_y) / max_y) * plot_h
            pts.append(f"{xp:.1f},{yp:.1f}")
        parts.append(f'  <polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(pts)}"/>\n')
        ly = top + 20 + idx * 24
        lx = w - right + 18
        parts.append(f'  <line x1="{lx}" y1="{ly}" x2="{lx+20}" y2="{ly}" stroke="{color}" stroke-width="3"/>\n')
        parts.append(f'  <text x="{lx+26}" y="{ly+4}" font-size="12" font-weight="600" fill="#1e293b">{crop}</text>\n')

    parts.append("</svg>\n")
    out = FIGURES_DIR / "fig3_yearly_yield_trends.svg"
    out.write_text("".join(parts))
    return out


def generate_cr_heatmap_svg(df_cr: pd.DataFrame) -> Path:
    """Correlation heatmap for Crop_recommendation.csv features."""
    cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    corr = df_cr[cols].corr()

    w, h = 680, 600
    left, top, cell = 130, 90, 64
    parts = [svg_header(w, h, "Feature Correlation Matrix (Crop_recommendation.csv)")]

    for i, c1 in enumerate(cols):
        parts.append(f'  <text x="{left-10}" y="{top + i*cell + cell/2 + 4:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">{c1}</text>\n')
        parts.append(f'  <text x="{left + i*cell + cell/2:.1f}" y="{top-12}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">{c1}</text>\n')
        for j, c2 in enumerate(cols):
            val = corr.loc[c1, c2]
            if val >= 0:
                r, g, b = int(255 - 220 * val), int(255 - 90 * val), int(255 - 190 * val)
            else:
                av = abs(val)
                r, g, b = int(255 - 30 * av), int(255 - 180 * av), int(255 - 180 * av)
            x, y = left + j * cell, top + i * cell
            txt_col = "#ffffff" if abs(val) > 0.6 else "#0f172a"
            parts.append(f'  <rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="rgb({r},{g},{b})" stroke="#ffffff" stroke-width="2"/>\n')
            parts.append(f'  <text x="{x+cell/2}" y="{y+cell/2+4}" text-anchor="middle" font-size="12" font-weight="600" fill="{txt_col}">{val:.2f}</text>\n')

    parts.append(f'  <text x="{w/2}" y="{h-20}" text-anchor="middle" font-size="12" fill="#64748b">Strongest correlation: P &amp; K (+0.74). All 22 crops have exactly 100 balanced samples each.</text>\n')
    parts.append("</svg>\n")
    out = FIGURES_DIR / "fig4_crop_recommendation_corr.svg"
    out.write_text("".join(parts))
    return out


def generate_weather_monthly_svg(df_wt: pd.DataFrame) -> Path:
    """Monthly temperature and rainfall pattern for Punjab (Ludhiana & Amritsar)."""
    df_wt["month"] = pd.to_datetime(df_wt["date"]).dt.month
    df_wt["year"] = pd.to_datetime(df_wt["date"]).dt.year
    monthly = df_wt.groupby("month").agg(
        t_mean=("T2M", "mean"),
        t_max=("T2M_MAX", "mean"),
        t_min=("T2M_MIN", "mean"),
        rain_yr_avg=("PRECTOTCORR", lambda s: s.sum() / (df_wt["year"].nunique() * 2)),
    ).reset_index()

    w, h = 900, 460
    left, right, top, bottom = 75, 85, 70, 60
    plot_w, plot_h = w - left - right, h - top - bottom
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    parts = [svg_header(w, h, "Punjab Weather Climatology (Ludhiana & Amritsar, 1997-2020)")]
    parts.append(f'  <text x="{w/2}" y="52" text-anchor="middle" font-size="12" fill="#64748b">Bars: Mean Monthly Rainfall (mm) | Lines: Mean/Max/Min Temperature (°C) — Note Monsoon peak Jul-Aug (Kharif) vs Cool Nov-Mar (Rabi)</text>\n')

    max_rain = 200.0
    max_temp = 45.0

    for t in range(0, 50, 10):
        yp = top + plot_h - (t / max_temp) * plot_h
        parts.append(f'  <line x1="{left}" y1="{yp:.1f}" x2="{w-right}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-width="1"/>\n')
        parts.append(f'  <text x="{left-10}" y="{yp+4:.1f}" text-anchor="end" font-size="11" fill="#dc2626">{t}°C</text>\n')

    for r_tick in range(0, 220, 50):
        yp = top + plot_h - (r_tick / max_rain) * plot_h
        parts.append(f'  <text x="{w-right+10}" y="{yp+4:.1f}" text-anchor="start" font-size="11" fill="#0284c7">{r_tick} mm</text>\n')

    step_x = plot_w / 12
    tmean_pts, tmax_pts, tmin_pts = [], [], []
    for i, row in monthly.iterrows():
        cx = left + (i + 0.5) * step_x
        bar_h = (min(row["rain_yr_avg"], max_rain) / max_rain) * plot_h
        parts.append(f'  <rect x="{cx-16:.1f}" y="{top+plot_h-bar_h:.1f}" width="32" height="{bar_h:.1f}" rx="2" fill="#38bdf8" fill-opacity="0.55"/>\n')
        parts.append(f'  <text x="{cx:.1f}" y="{h-bottom+20}" text-anchor="middle" font-size="11.5" fill="#1e293b">{months[i]}</text>\n')
        tmean_pts.append(f"{cx:.1f},{top + plot_h - (row['t_mean']/max_temp)*plot_h:.1f}")
        tmax_pts.append(f"{cx:.1f},{top + plot_h - (row['t_max']/max_temp)*plot_h:.1f}")
        tmin_pts.append(f"{cx:.1f},{top + plot_h - (row['t_min']/max_temp)*plot_h:.1f}")

    parts.append(f'  <polyline fill="none" stroke="#ef4444" stroke-width="2" stroke-dasharray="4,3" points="{" ".join(tmax_pts)}"/>\n')
    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.5" points="{" ".join(tmean_pts)}"/>\n')
    parts.append(f'  <polyline fill="none" stroke="#f97316" stroke-width="2" stroke-dasharray="4,3" points="{" ".join(tmin_pts)}"/>\n')

    parts.append("</svg>\n")
    out = FIGURES_DIR / "fig5_punjab_weather_climatology.svg"
    out.write_text("".join(parts))
    return out


def main() -> None:
    df_cp = pd.read_csv(RAW_DIR / "crop_production.csv")
    df_cr = pd.read_csv(RAW_DIR / "Crop_recommendation.csv")
    df_wt = pd.read_csv(RAW_DIR / "weather" / "nasa_power_daily.csv")

    files = [
        generate_crop_yield_boxplot_svg(df_cp),
        generate_top_states_svg(df_cp),
        generate_yearly_trends_svg(df_cp),
        generate_cr_heatmap_svg(df_cr),
        generate_weather_monthly_svg(df_wt),
    ]
    for f in files:
        print(f"Generated: {f}")


if __name__ == "__main__":
    main()
