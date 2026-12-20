import csv, pathlib, time
import requests

URL = "https://opensky-network.org/api/states/all"
BOX = dict(lamin=50.0, lamax=55.0, lomin=2.0, lomax=7.0)   # 5x5 degrees = 1 credit per poll
INTERVAL = 10                 # seconds (anonymous resolution)
DURATION = 45 * 60            # 45 minutes -> about 270 polls
OUT = pathlib.Path("data/raw/opensky_states.csv")

COLUMNS = ["poll_time", "icao24", "callsign", "origin_country", "time_position",
           "last_contact", "lon", "lat", "baro_alt", "on_ground", "velocity",
           "true_track", "vertical_rate", "sensors", "geo_alt", "squawk", "spi",
           "position_source"]

OUT.parent.mkdir(parents=True, exist_ok=True)
start, polls, rows = time.time(), 0, 0

with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(COLUMNS)
    while time.time() - start < DURATION:
        t0 = time.time()
        try:
            r = requests.get(URL, params=BOX, timeout=20)
            if r.status_code == 429:
                print("Rate limit reached - stopping. Data so far is saved.")
                break
            r.raise_for_status()
            data = r.json()
            for s in data.get("states") or []:
                writer.writerow([data["time"]] + s[:17])
                rows += 1
            polls += 1
            f.flush()
            print(f"poll {polls}: {len(data.get('states') or [])} aircraft, {rows} rows total")
        except requests.RequestException as e:
            print("request failed, retrying:", e)
        time.sleep(max(0, INTERVAL - (time.time() - t0)))

print(f"Done. {polls} polls, {rows} rows saved to {OUT}")