"""Shared settings and helpers for the MODIS/VIIRS harmonization pipeline.

Folder names from the FIRMS archive download map to sensors like this:
    DL_FIRE_M-C61_*   -> MODIS C6.1 (Terra + Aqua, split by the `satellite` column)
    DL_FIRE_SV-C2_*   -> VIIRS S-NPP
    DL_FIRE_J1V-C2_*  -> VIIRS NOAA-20
    DL_FIRE_J2V-C2_*  -> VIIRS NOAA-21 (optional, not downloaded yet)
"""
from pathlib import Path
import re

# ---- grid definitions -------------------------------------------------------
# 1 km analysis cells on a sinusoidal grid (the same idea as MODIS' own tiling):
#   y_km = lat * KM_PER_DEG,  x_km = lon * cos(lat) * KM_PER_DEG
# so each cell is ~1 km x 1 km everywhere, unlike a fixed-degree grid.
KM_PER_DEG = 111.19
CELL_KM = 1.0

# 0.25 deg tiles are what the web app stores/sums; 2 deg blocks are the regions
# used to estimate calibration factors (a tile alone has too few fires).
TILE_DEG = 0.25
BLOCK_DEG = 2.0

# ---- filtering --------------------------------------------------------------
# MODIS confidence is 0-100; VIIRS is l/n/h. MODIS >= 30 ("nominal"+"high")
# is matched with VIIRS n + h.
MODIS_MIN_CONF = 30

# ---- products ---------------------------------------------------------------
PRODUCT_TO_SENSOR = {
    "M-C61": "modis",
    "SV-C2": "snpp",
    "J1V-C2": "noaa20",
    "J2V-C2": "noaa21",
}
VIIRS_PRIORITY = ["snpp", "noaa20", "noaa21"]   # which VIIRS to trust first when several exist


def find_products(data_dir):
    """Return {sensor: {dir, product, archive:[csv], nrt:[csv]}} for DL_FIRE_* folders."""
    out = {}
    for d in sorted(Path(data_dir).glob("DL_FIRE_*")):
        m = re.match(r"DL_FIRE_(.+)_(\d+)$", d.name)
        if not m or not d.is_dir():
            continue
        sensor = PRODUCT_TO_SENSOR.get(m.group(1))
        if sensor is None:
            print(f"[warn] unknown product folder, skipped: {d.name}")
            continue
        out[sensor] = {
            "dir": d,
            "product": m.group(1),
            "archive": sorted(d.glob("fire_archive_*.csv")),
            "nrt": sorted(d.glob("fire_nrt_*.csv")),
        }
    return out


def sql_path(p):
    """Path -> string safe to embed in a DuckDB SQL literal (also on Windows)."""
    return Path(p).as_posix().replace("'", "''")
