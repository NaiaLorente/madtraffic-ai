"""
sensor_heatmap.py
=================

Generates a sensor density heatmap of Madrid from the
`ubicacion_sensores` table of the project's DuckDB file.

Outputs (next to this script):
    - sensor_heatmap.html  : interactive Leaflet / folium map
    - sensor_heatmap.png   : static screenshot, only if selenium is
                             available; otherwise take it by hand
                             from the HTML.

Usage:
    python sensor_heatmap.py

Dependencies:
    pip install duckdb folium
    pip install selenium pillow   # only for the automatic PNG export
"""

import os
import sys
import duckdb
import folium
from folium.plugins import HeatMap


# ── Configuration ────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "data", "trafico_madrid.duckdb")
OUT_HTML = os.path.join(HERE, "sensor_heatmap.html")
OUT_PNG = os.path.join(HERE, "sensor_heatmap.png")

# Madrid bounding box (loose, to filter out any rogue coordinate)
LAT_MIN, LAT_MAX = 40.30, 40.55
LON_MIN, LON_MAX = -3.85, -3.55
MADRID_CENTRE = [40.4168, -3.7038]


# ── 1. Load sensor coordinates from DuckDB ───────────────────────────
print(f"Opening DuckDB at: {DB_PATH}")
if not os.path.exists(DB_PATH):
    sys.exit(f"ERROR: database file not found at {DB_PATH}")

con = duckdb.connect(DB_PATH, read_only=True)

query = """
    SELECT latitud, longitud
    FROM ubicacion_sensores
    WHERE latitud  IS NOT NULL
      AND longitud IS NOT NULL
      AND latitud  BETWEEN ? AND ?
      AND longitud BETWEEN ? AND ?
"""
rows = con.execute(query, [LAT_MIN, LAT_MAX, LON_MIN, LON_MAX]).fetchall()
con.close()

if not rows:
    sys.exit("ERROR: no sensor rows returned. Check the DuckDB build.")

print(f"Loaded {len(rows):,} sensor coordinates.")


# ── 2. Build the folium map ──────────────────────────────────────────
# CartoDB Positron is clean and reproduces well in print.
# Swap to "CartoDB dark_matter" if you prefer the dark style of the
# rest of the frontend.
m = folium.Map(
    location=MADRID_CENTRE,
    zoom_start=12,
    tiles="CartoDB positron",
    control_scale=True,
)


# Translucent gradient: deep blue (few) → red (many).
heat = HeatMap(
    data=[[lat, lon] for lat, lon in rows],
    radius=14,
    blur=22,
    min_opacity=0.35,
    max_zoom=14,
    gradient={
        0.00: "#2563EB",   # deep blue  — sparse coverage
        0.30: "#06B6D4",   # cyan
        0.50: "#10B981",   # green
        0.70: "#F59E0B",   # amber
        0.90: "#EF4444",   # red
        1.00: "#7F1D1D",   # dark red   — densest coverage
    },
    name="Sensor density",
)
heat.add_to(m)

# Lock the initial view so the screenshot frames Madrid neatly
m.fit_bounds([[40.34, -3.84], [40.52, -3.56]])

m.save(OUT_HTML)
print(f"Saved interactive map → {OUT_HTML}")


# ── 3. Try to export a static PNG automatically ─────────────────────
# folium's _to_png() spins up a headless browser via selenium.
# If selenium is not installed, the script still finishes successfully
# and the user can take a screenshot from the HTML by hand.
def _try_export_png(folium_map, out_path):
    try:
        png_bytes = folium_map._to_png(delay=5)
        with open(out_path, "wb") as f:
            f.write(png_bytes)
        print(f"Saved static screenshot → {out_path}")
        return True
    except Exception as exc:
        print("Automatic PNG export skipped.")
        print(f"  Reason: {exc}")
        print("  Open the HTML in a browser and take a screenshot manually,")
        print(f"  then save it as {out_path}.")
        return False


_try_export_png(m, OUT_PNG)

print("Done.")
