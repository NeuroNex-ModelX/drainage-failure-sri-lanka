"""Save the next-3-day rain forecast for every DS division to outputs/forecast_latest.csv.

The dashboard's Rain watch shows this file whenever the live Open-Meteo request fails
(for example, error 429 when Streamlit Cloud's shared server is rate-limited).
Run it from the repository folder, then commit the CSV:

    python tools/fetch_forecast.py
    git add outputs/forecast_latest.csv
    git commit -m "Refresh saved forecast"
    git push
"""
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ds = pd.read_csv(os.path.join(ROOT, "data", "processed", "ds_list.csv"))
pts = list(zip(ds["pcode"], ds["lat"], ds["lon"]))

rows = []
for i in range(0, len(pts), 100):
    chunk = pts[i:i + 100]
    params = {"latitude": ",".join(f"{a:.4f}" for _, a, _ in chunk),
              "longitude": ",".join(f"{b:.4f}" for _, _, b in chunk),
              "daily": "precipitation_sum", "forecast_days": 3, "timezone": "Asia/Colombo"}
    for attempt in range(4):
        r = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=60)
        if r.status_code not in (429, 502, 503, 504):
            break
        print(f"  busy ({r.status_code}), waiting {15 * (attempt + 1)} s ...")
        time.sleep(15 * (attempt + 1))
    r.raise_for_status()
    js = r.json()
    js = js if isinstance(js, list) else [js]
    for (p, _, _), loc in zip(chunk, js):
        for d, v in zip(loc["daily"]["time"], loc["daily"]["precipitation_sum"]):
            rows.append({"pcode": p, "date": d, "rain_mm": v})
    print(f"divisions {i + 1}-{i + len(chunk)} done")
    time.sleep(2)

out = pd.DataFrame(rows)
out["fetched_at"] = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M")
path = os.path.join(ROOT, "outputs", "forecast_latest.csv")
out.to_csv(path, index=False)
print(f"Saved {path}: {out['pcode'].nunique()} divisions, {len(out)} rows, max 3-day rain "
      f"{out.groupby('pcode')['rain_mm'].sum().max():.0f} mm")
