import time
import requests
import pandas as pd
from pathlib import Path

OUT = Path("data/raw/weather")
OUT.mkdir(parents=True, exist_ok=True)

# EDIT THIS LIST: (state, district, latitude, longitude)
# District names must match the spelling in your crop dataset.
DISTRICTS = [
    ("Punjab", "Ludhiana", 30.90, 75.85),
    ("Punjab", "Amritsar", 31.63, 74.87),
]
START_YEAR, END_YEAR = 1997, 2020
PARAMS = "T2M,T2M_MAX,T2M_MIN,PRECTOTCORR,RH2M"
URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


def fetch_year(lat, lon, year):
    r = requests.get(URL, params={
        "start": f"{year}0101", "end": f"{year}1231",
        "latitude": lat, "longitude": lon,
        "community": "ag", "parameters": PARAMS, "format": "json",
    }, timeout=60)
    r.raise_for_status()
    data = r.json()["properties"]["parameter"]
    df = pd.DataFrame(data)
    df.index.name = "date"
    return df.reset_index()


frames = []
for state, district, lat, lon in DISTRICTS:
    for year in range(START_YEAR, END_YEAR + 1):
        try:
            df = fetch_year(lat, lon, year)
            df["state"], df["district"] = state, district
            df["latitude"], df["longitude"] = lat, lon
            frames.append(df)
            print("ok", district, year)
        except Exception as e:
            print("FAILED", district, year, e)
        time.sleep(1)

if not frames:
    raise SystemExit("No data downloaded. Check your internet or the error messages above.")

out = pd.concat(frames, ignore_index=True)
out["date"] = pd.to_datetime(out["date"], format="%Y%m%d")
out = out.replace(-999, pd.NA)
out.to_csv(OUT / "nasa_power_daily.csv", index=False)
print("Saved:", OUT / "nasa_power_daily.csv", out.shape)
