"""
Step 5 - Fetch monthly weather for Ha Noi and Ho Chi Minh City (Open-Meteo, ERA5 reanalysis).

Edit the SETTINGS block below, then run:
    pip install requests pandas

Hourly data is downloaded and aggregated to daily, then monthly values, following
standard practice for monthly climate summaries (WMO):
    temperature, humidity  -> monthly mean of daily means
    rain                   -> monthly total (mm), plus mm per day and % of rainy and
                              heavy-rain days (>= 10 mm; ETCCDI index R10mm)

Anomalies: for each city separately, a month's value minus the average of the SAME
calendar month in the baseline years (e.g. Jan 2024 minus the average January).
Anomalies are kept in raw units so results read naturally ("1 degree C warmer than
a usual January", "10 percentage points more heavy-rain days"). Z-score versions
(anomaly divided by the standard deviation of that calendar month) are added for
sensitivity checks.

Outputs in OUT_DIR (05_weather_openmeteo):
    weather_daily.csv    city, date, temp_mean/min/max_c, rh_mean_pct, apparent_temp_mean_c,
                         precip_mm, rain_hours
    weather_monthly.csv  city, month, days, temp_mean_c, temp_min_c (mean daily min),
                         temp_max_c (mean daily max), rh_mean_pct, apparent_temp_mean_c,
                         precip_total_mm, precip_mm_per_day, rainy_days, rainy_day_pct,
                         heavy_rain_days, heavy_rain_day_pct, rain_hours, precip_max_day_mm,
                         then for each metric in ANOMALY_METRICS:
                         <metric>_anom  (raw units)   and   <metric>_z  (z-score)
                         *_pct columns are 0-100, so their anomalies are percentage points.
No API key needed. Docs: https://open-meteo.com/en/docs/historical-weather-api
"""

# =========================== SETTINGS ===========================
# Use the SAME period as fetch_trends.py so the months line up.
END_DATE        = "2025-12-31"           # "YYYY-MM-DD"; None = 7 days ago (archive lags ~5 days)
START_DATE      = "2016-01-01"           # "YYYY-MM-DD"; None = END_DATE minus YEARS
YEARS           = 10                      # only used when START_DATE is None

CITIES = {                               # name: (latitude, longitude)
    "ha_noi":      (21.0285, 105.8542),
    "ho_chi_minh": (10.8231, 106.6297),
}
RAINY_DAY_MM    = 1.0                    # WMO convention: a "rainy day" has >= 1.0 mm
HEAVY_RAIN_MM   = 10.0                   # a "heavy-rain day" has >= 10 mm
RAIN_HOUR_MM    = 0.1                    # an hour with any measurable rain
DROP_PARTIAL_MONTHS = True

# Anomalies: metric minus that city's average for the same calendar month.
ANOMALY_METRICS = ["apparent_temp_mean_c", "heavy_rain_day_pct",
                   "rainy_day_pct", "precip_mm_per_day"]
BASELINE_START  = None                   # "YYYY-MM"; None = first month of the data
BASELINE_END    = None                   # "YYYY-MM"; None = last month of the data
MIN_BASELINE_YEARS = 5                   # fewer years of a calendar month -> anomaly left empty

TIMEZONE        = "Asia/Ho_Chi_Minh"

import datetime as dt
import pathlib
import time

import pandas as pd
import requests

from pathlib import Path
try:
    ROOT = Path(__file__).resolve().parent.parent     
except NameError:
    ROOT = Path.cwd().parent
OUT_DIR         = ROOT / "data/05_weather_openmeteo"
# ================================================================


API = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = {
    "temperature_2m": "temp_c",
    "relative_humidity_2m": "rh_pct",
    "apparent_temperature": "apparent_temp_c",
    "precipitation": "precip_mm",
}


def period():
    end = dt.date.fromisoformat(END_DATE) if END_DATE else dt.date.today() - dt.timedelta(days=7)
    if START_DATE:
        start = dt.date.fromisoformat(START_DATE)
    else:
        try:
            start = end.replace(year=end.year - YEARS)
        except ValueError:
            start = end.replace(year=end.year - YEARS, day=28)
    return start, end


def fetch_hourly(lat, lon, start, end):
    params = {"latitude": lat, "longitude": lon,
              "start_date": start.isoformat(), "end_date": end.isoformat(),
              "hourly": ",".join(HOURLY_VARS), "timezone": TIMEZONE}
    for attempt in range(1, 6):
        r = requests.get(API, params=params, timeout=120)
        if r.status_code == 200:
            break
        print(f"  HTTP {r.status_code}, retry {attempt}/5")
        time.sleep(10 * attempt)
    r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"]).rename(columns=HOURLY_VARS)
    h["time"] = pd.to_datetime(h["time"])
    return h.set_index("time")


def to_daily(h):
    return pd.DataFrame({
        "temp_mean_c": h["temp_c"].resample("D").mean(),
        "temp_min_c": h["temp_c"].resample("D").min(),
        "temp_max_c": h["temp_c"].resample("D").max(),
        "rh_mean_pct": h["rh_pct"].resample("D").mean(),
        "apparent_temp_mean_c": h["apparent_temp_c"].resample("D").mean(),
        "precip_mm": h["precip_mm"].resample("D").sum(min_count=1),
        "rain_hours": (h["precip_mm"] >= RAIN_HOUR_MM).resample("D").sum(),
    })


def to_monthly(d, start, end):
    g = d.resample("MS")
    m = pd.DataFrame({
        "days": g["temp_mean_c"].count(),
        "temp_mean_c": g["temp_mean_c"].mean(),
        "temp_min_c": g["temp_min_c"].mean(),
        "temp_max_c": g["temp_max_c"].mean(),
        "rh_mean_pct": g["rh_mean_pct"].mean(),
        "apparent_temp_mean_c": g["apparent_temp_mean_c"].mean(),
        "precip_total_mm": g["precip_mm"].sum(),
        "rainy_days": (d["precip_mm"] >= RAINY_DAY_MM).resample("MS").sum(),
        "heavy_rain_days": (d["precip_mm"] >= HEAVY_RAIN_MM).resample("MS").sum(),
        "rain_hours": g["rain_hours"].sum(),
        "precip_max_day_mm": g["precip_mm"].max(),
    })
    m["precip_mm_per_day"] = m["precip_total_mm"] / m["days"]
    m["rainy_day_pct"] = m["rainy_days"] / m["days"] * 100
    m["heavy_rain_day_pct"] = m["heavy_rain_days"] / m["days"] * 100
    if DROP_PARTIAL_MONTHS:
        m = m[m["days"] == m.index.days_in_month]
    m.index = m.index.strftime("%Y-%m")
    m.index.name = "month"
    return m.round(2)


def add_anomalies(m):
    """m: one city's monthly table indexed by 'YYYY-MM'. Adds <metric>_anom and <metric>_z."""
    cal = pd.Series(m.index.str[5:7], index=m.index)     # calendar month "01".."12"
    in_base = pd.Series(True, index=m.index)
    if BASELINE_START:
        in_base &= m.index >= BASELINE_START
    if BASELINE_END:
        in_base &= m.index <= BASELINE_END
    base, base_cal = m[in_base], cal[in_base]
    enough = cal.map(base_cal.value_counts()).fillna(0) >= MIN_BASELINE_YEARS
    for col in ANOMALY_METRICS:
        clim_mean = cal.map(base[col].groupby(base_cal).mean())
        clim_sd = cal.map(base[col].groupby(base_cal).std())
        anom = (m[col] - clim_mean).where(enough)
        m[f"{col}_anom"] = anom.round(2)
        m[f"{col}_z"] = (anom / clim_sd.where(clim_sd > 0)).round(2)
    return m


def main():
    start, end = period()
    out = pathlib.Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    daily_all, monthly_all = [], []
    for city, (lat, lon) in CITIES.items():
        print(f"{city}: {start} -> {end}")
        d = to_daily(fetch_hourly(lat, lon, start, end))
        m = add_anomalies(to_monthly(d, start, end))
        d.index.name = "date"
        daily_all.append(d.round(2).reset_index().assign(city=city))
        monthly_all.append(m.reset_index().assign(city=city))
        time.sleep(1)
    for name, parts in (("daily", daily_all), ("monthly", monthly_all)):
        t = pd.concat(parts, ignore_index=True)
        t = t[["city"] + [c for c in t.columns if c != "city"]]
        t.to_csv(out / f"weather_{name}.csv", index=False)
        print("wrote", out / f"weather_{name}.csv")


if __name__ == "__main__":
    main()