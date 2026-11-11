#!/usr/bin/env python3
"""Step 2: raw hotspot rows -> fire cell-days -> monthly counts per 0.25 deg tile.

Pipeline
  1. read every CSV with DuckDB (never loads 15M rows into pandas)
  2. keep vegetation-fire rows (type == 0) with comparable confidence
     (MODIS >= 30, VIIRS nominal/high)
  3. standard-processing (archive) rows win over NRT rows for the same dates;
     NRT files have no `type` column, so NRT rows in/next to cells where the archive
     found a static source (type 1/2/3) are dropped too
  4. snap each detection to a 1 km cell and collapse to "fire cell-days":
     one row per (sensor, cell, day) no matter how many pixels/overpasses saw it
  5. count cell-days per tile per month for each sensor group:
        modis_terra, modis_aqua, modis_both (Terra OR Aqua), snpp, noaa20, ...
  6. months a sensor did not cover are NaN (unknown), covered months with no
     fire are 0

Outputs (in --work-dir)
  cell_days.parquet   compact cell-day table (kept so you can re-aggregate)
  tile_month.parquet  dense tile x month table (this feeds step 3)
  coverage.json       first/last date seen per sensor group
"""
import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from config import (BLOCK_DEG, CELL_KM, KM_PER_DEG, MODIS_MIN_CONF, TILE_DEG,
                    find_products, sql_path)


def csv_columns(con, f):
    src = f"read_csv('{sql_path(f)}', header=true, all_varchar=true)"
    return [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()]


def load_sensor(con, sensor, info, min_conf, keep_type0, mask_static=True):
    """Load all files of one sensor into temp table `pts`, then append cell-days."""
    con.execute("DROP TABLE IF EXISTS pts")
    con.execute("""CREATE TABLE pts (lat DOUBLE, lon DOUBLE, d DATE, grp VARCHAR,
                   conf_ok BOOLEAN, type_ok BOOLEAN, is_static BOOLEAN, frp DOUBLE, proc VARCHAR,
                   cx BIGINT, cy BIGINT)""")

    if sensor == "modis":
        grp_expr = ("CASE WHEN lower(satellite) LIKE 't%' THEN 'modis_terra' "
                    "WHEN lower(satellite) LIKE 'a%' THEN 'modis_aqua' END")
    else:
        grp_expr = f"'{sensor}'"

    for proc, files in (("SP", info["archive"]), ("NRT", info["nrt"])):
        for f in files:
            cols = csv_columns(con, f)
            # NRT files have no `type` column, so static sources (volcanoes, gas flares,
            # offshore) can only be recognised there through the archive (see mask below).
            has_type = "type" in cols
            is_static = 'COALESCE(TRY_CAST("type" AS INTEGER), 0) <> 0' if has_type else "FALSE"
            type_ok = f"NOT ({is_static})" if keep_type0 else "TRUE"
            conf_ok = (f"CASE WHEN TRY_CAST(confidence AS DOUBLE) IS NOT NULL "
                       f"THEN TRY_CAST(confidence AS DOUBLE) >= {min_conf} "
                       f"ELSE lower(trim(confidence)) IN ('n','h','nominal','high') END")
            con.execute(f"""
                INSERT INTO pts
                SELECT CAST(latitude AS DOUBLE), CAST(longitude AS DOUBLE),
                       CAST(acq_date AS DATE), {grp_expr}, {conf_ok}, {type_ok}, {is_static},
                       TRY_CAST(frp AS DOUBLE), '{proc}',
                       CAST(floor(CAST(longitude AS DOUBLE) * cos(radians(CAST(latitude AS DOUBLE)))
                                  * {KM_PER_DEG} / {CELL_KM}) AS BIGINT),
                       CAST(floor(CAST(latitude AS DOUBLE) * {KM_PER_DEG} / {CELL_KM}) AS BIGINT)
                FROM read_csv('{sql_path(f)}', header=true, all_varchar=true)
            """)
            print(f"  {sensor:<7} {proc:<3} {f.name}   columns: {len(cols)}   type column: {'yes' if has_type else 'NO'}")

    # standard processing wins: drop NRT rows on dates the archive already covers
    sp_max = con.execute("SELECT max(d) FROM pts WHERE proc = 'SP'").fetchone()[0]
    if sp_max is not None:
        dropped = con.execute(
            f"SELECT count(*) FROM pts WHERE proc = 'NRT' AND d <= DATE '{sp_max}'").fetchone()[0]
        con.execute(f"DELETE FROM pts WHERE proc = 'NRT' AND d <= DATE '{sp_max}'")
        print(f"  {sensor:<7} SP archive ends {sp_max}; dropped {dropped:,} overlapping NRT rows")

    # first/last date per group BEFORE filtering (this is what the sensor covered)
    cov = {g: (str(a), str(b)) for g, a, b in con.execute(
        "SELECT grp, min(d), max(d) FROM pts WHERE grp IS NOT NULL GROUP BY 1").fetchall()}

    # NRT rows carry no `type`: drop those falling in (or next to) a 1 km cell where the
    # archive saw a non-vegetation source (type 1/2/3). Otherwise a gas flare that fires
    # every night would look like a permanent "fire" exactly in the most recent months.
    n_static_nrt = 0
    if mask_static and info["nrt"]:
        n_static = con.execute("SELECT count(DISTINCT (cx, cy)) FROM pts WHERE proc = 'SP' AND is_static").fetchone()[0]
        if n_static:
            con.execute("""
                CREATE OR REPLACE TEMP TABLE static_cells AS
                SELECT DISTINCT cx + dx AS cx, cy + dy AS cy
                FROM (SELECT DISTINCT cx, cy FROM pts WHERE proc = 'SP' AND is_static),
                     (VALUES (-1), (0), (1)) AS a(dx), (VALUES (-1), (0), (1)) AS b(dy)""")
            n_static_nrt = con.execute(
                "SELECT count(*) FROM pts WHERE proc = 'NRT' AND (cx, cy) IN (SELECT cx, cy FROM static_cells)"
            ).fetchone()[0]
            con.execute("DELETE FROM pts WHERE proc = 'NRT' AND (cx, cy) IN (SELECT cx, cy FROM static_cells)")
            print(f"  {sensor:<7} {n_static:,} static-source cells in archive; "
                  f"dropped {n_static_nrt:,} NRT rows in/next to them")

    raw_n, kept_n = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE grp IS NOT NULL AND conf_ok AND type_ok) FROM pts").fetchone()
    print(f"  {sensor:<7} {raw_n:,} rows -> {kept_n:,} after confidence/type filter")

    con.execute("""
        INSERT INTO cell_days
        SELECT grp, cx, cy, d, max(frp), count(*), bool_or(proc = 'NRT')
        FROM pts
        WHERE grp IS NOT NULL AND conf_ok AND type_ok AND lat IS NOT NULL AND lon IS NOT NULL
        GROUP BY grp, cx, cy, d
    """)
    return cov


def valid_months(dmin, dmax, tol_days):
    """Months fully covered by [dmin, dmax] (a few days of slack at either end)."""
    dmin, dmax = pd.Timestamp(dmin), pd.Timestamp(dmax)
    tol = pd.Timedelta(days=tol_days)
    months = pd.date_range(dmin.replace(day=1), dmax, freq="MS")
    ends = months + pd.offsets.MonthEnd(0)
    ok = (dmin <= months + tol) & (dmax >= ends - tol)
    return pd.DatetimeIndex(months[ok])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--modis-min-conf", type=float, default=MODIS_MIN_CONF)
    ap.add_argument("--include-all-types", action="store_true",
                    help="do not drop volcano / static-source / offshore rows")
    ap.add_argument("--no-static-mask", action="store_true",
                    help="do not drop NRT detections near static sources found in the archive")
    ap.add_argument("--tol-days", type=int, default=3,
                    help="slack when deciding whether a month is fully covered")
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    products = find_products(args.data_dir)
    if "modis" not in products or not any(s in products for s in ("snpp", "noaa20", "noaa21")):
        raise SystemExit("Need the MODIS folder and at least one VIIRS folder.")

    con = duckdb.connect()
    con.execute("PRAGMA temp_directory='" + sql_path(work / "duckdb_tmp") + "'")
    con.execute("""CREATE TABLE cell_days (grp VARCHAR, cx BIGINT, cy BIGINT, d DATE,
                   frp_max DOUBLE, n_det INTEGER, is_nrt BOOLEAN)""")

    coverage = {}
    for sensor, info in products.items():
        coverage.update(load_sensor(con, sensor, info, args.modis_min_conf, not args.include_all_types,
                                    mask_static=not args.no_static_mask))

    # Terra OR Aqua on the same cell-day counts once
    con.execute("""
        INSERT INTO cell_days
        SELECT 'modis_both', cx, cy, d, max(frp_max), sum(n_det), bool_or(is_nrt)
        FROM cell_days WHERE grp IN ('modis_terra', 'modis_aqua') GROUP BY cx, cy, d
    """)
    con.execute(f"COPY cell_days TO '{sql_path(work / 'cell_days.parquet')}' (FORMAT PARQUET)")

    # ---- cell -> tile -> month ------------------------------------------------
    long = con.execute(f"""
        WITH c AS (
            SELECT grp, d, frp_max, is_nrt,
                   (cy + 0.5) * {CELL_KM} / {KM_PER_DEG} AS lat_c,
                   (cx + 0.5) * {CELL_KM} / ({KM_PER_DEG} * cos(radians((cy + 0.5) * {CELL_KM} / {KM_PER_DEG}))) AS lon_c
            FROM cell_days)
        SELECT grp,
               CAST(floor(lat_c / {TILE_DEG}) AS INTEGER) AS ti,
               CAST(floor(lon_c / {TILE_DEG}) AS INTEGER) AS tj,
               CAST(date_trunc('month', d) AS DATE) AS month,
               count(*) AS cells, sum(frp_max) AS frp, bool_or(is_nrt) AS nrt
        FROM c GROUP BY 1, 2, 3, 4
    """).df()
    long["month"] = pd.to_datetime(long["month"])
    n_cd = con.execute("SELECT grp, count(*) FROM cell_days GROUP BY 1 ORDER BY 1").fetchall()
    print("\nfire cell-days per group:", {g: f"{n:,}" for g, n in n_cd})

    # ---- which months each group really covers --------------------------------
    cov_months = {g: valid_months(a, b, args.tol_days) for g, (a, b) in coverage.items()}
    cov_months["modis_both"] = cov_months["modis_terra"].union(cov_months["modis_aqua"])
    modis_full = cov_months["modis_terra"].intersection(cov_months["modis_aqua"])
    groups = [g for g in ["modis_terra", "modis_aqua", "modis_both", "snpp", "noaa20", "noaa21"]
              if g in cov_months]

    all_months = pd.date_range(min(m.min() for m in cov_months.values()),
                               max(m.max() for m in cov_months.values()), freq="MS")
    tiles = long[["ti", "tj"]].drop_duplicates().sort_values(["ti", "tj"]).reset_index(drop=True)
    n_t, n_m = len(tiles), len(all_months)
    print(f"tiles with at least one detection: {n_t:,}   months: {n_m}   dense rows: {n_t * n_m:,}")

    idx = pd.MultiIndex.from_arrays(
        [np.repeat(tiles["ti"].to_numpy(), n_m), np.repeat(tiles["tj"].to_numpy(), n_m),
         np.tile(all_months.to_numpy(), n_t)], names=["ti", "tj", "month"])
    out = pd.DataFrame(index=idx)
    month_level = idx.get_level_values("month")

    for g in groups:
        sub = long[long["grp"] == g].set_index(["ti", "tj", "month"])
        valid = month_level.isin(cov_months[g])
        cells = sub["cells"].reindex(idx).fillna(0).to_numpy(np.float32)
        frp = sub["frp"].reindex(idx).fillna(0).to_numpy(np.float32)
        # NRT is a property of the sensor-MONTH, not of a tile: a tile with no NRT detection in an
        # NRT-period month is still NRT-period (its "zero" comes from NRT data), so flag every tile.
        nrt_months = pd.DatetimeIndex(sub.reset_index().loc[lambda t: t["nrt"], "month"].unique())
        out[g] = np.where(valid, cells, np.nan).astype(np.float32)
        out[f"{g}_frp"] = np.where(valid, frp, np.nan).astype(np.float32)
        out[f"{g}_nrt"] = month_level.isin(nrt_months) & valid
    out["modis_full"] = month_level.isin(modis_full)   # both Terra and Aqua were operating

    out = out.reset_index()
    out["year"] = out["month"].dt.year.astype(np.int16)
    out["lat"] = ((out["ti"] + 0.5) * TILE_DEG).astype(np.float32)
    out["lon"] = ((out["tj"] + 0.5) * TILE_DEG).astype(np.float32)
    k = int(round(BLOCK_DEG / TILE_DEG))
    out["block_id"] = (np.floor_divide(out["ti"], k).astype(str) + "_" +
                       np.floor_divide(out["tj"], k).astype(str))
    out["tile_id"] = out["ti"].astype(str) + "_" + out["tj"].astype(str)

    out.to_parquet(work / "tile_month.parquet", index=False)
    with open(work / "coverage.json", "w") as fh:
        json.dump({"first_last_date": coverage,
                   "valid_months": {g: [m.strftime("%Y-%m") for m in v] for g, v in cov_months.items()},
                   "modis_full_months": [m.strftime("%Y-%m") for m in modis_full]}, fh, indent=1)

    print("\nsaved:", work / "tile_month.parquet")
    for g in groups:
        c = out[g]
        print(f"  {g:<12} months covered {c.notna().groupby(out['month']).any().sum():>3}   "
              f"total cell-days {np.nansum(c):>14,.0f}")
    print("Both Terra+Aqua cover:", modis_full.min().strftime("%Y-%m"), "->", modis_full.max().strftime("%Y-%m"),
          "(earlier MODIS months are Terra-only)")


if __name__ == "__main__":
    main()