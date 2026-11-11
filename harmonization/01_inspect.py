#!/usr/bin/env python3
"""Step 1: look at the raw FIRMS CSVs before trusting any assumption.

Prints, for every file: columns, row count, date range, rows per year, and the
value counts of satellite / confidence / type / version / daynight.
Run this first and compare with what 02_build_tile_month.py expects.

    python 01_inspect.py                 # looks for DL_FIRE_* next to this script
    python 01_inspect.py --data-dir D:/path/to/harmonization
"""
import argparse
from pathlib import Path

import duckdb

from config import find_products, sql_path

REQUIRED = ["latitude", "longitude", "acq_date", "satellite", "confidence", "frp", "daynight"]
CATEGORICAL = ["satellite", "instrument", "version", "daynight", "type", "confidence"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()

    products = find_products(args.data_dir)
    if not products:
        raise SystemExit(f"No DL_FIRE_* folders found in {args.data_dir}")

    con = duckdb.connect()
    for sensor, info in products.items():
        print("=" * 78)
        print(f"{sensor.upper()}   folder: {info['dir'].name}")
        for kind, files in (("archive (standard processing)", info["archive"]),
                            ("nrt (near real time)", info["nrt"])):
            if not files:
                print(f"\n  [{kind}] no file found")
                continue
            for f in files:
                src = f"read_csv('{sql_path(f)}', header=true, all_varchar=true)"
                cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()]
                n, dmin, dmax = con.execute(
                    f"SELECT count(*), min(CAST(acq_date AS DATE)), max(CAST(acq_date AS DATE)) FROM {src}"
                ).fetchone()
                print(f"\n  [{kind}] {f.name}   {f.stat().st_size / 1e6:.1f} MB")
                print(f"  rows: {n:,}   dates: {dmin} -> {dmax}")
                print(f"  columns: {cols}")
                missing = [c for c in REQUIRED if c not in cols]
                if missing:
                    print(f"  [WARN] missing required columns: {missing}")

                for c in CATEGORICAL:
                    if c in cols:
                        rows = con.execute(
                            f'SELECT "{c}", count(*) AS n FROM {src} GROUP BY 1 ORDER BY n DESC LIMIT 8'
                        ).fetchall()
                        print(f"  {c:<10}: " + ", ".join(f"{v}={k:,}" for v, k in rows))

                yr = con.execute(
                    f"SELECT year(CAST(acq_date AS DATE)) y, count(*) FROM {src} GROUP BY 1 ORDER BY 1"
                ).fetchall()
                print("  rows/year : " + ", ".join(f"{y}:{k:,}" for y, k in yr))

                blanks = {}
                for c in ("latitude", "longitude", "confidence", "frp"):
                    if c in cols:
                        b = con.execute(
                            f"SELECT count(*) FROM {src} WHERE \"{c}\" IS NULL OR trim(\"{c}\") = ''"
                        ).fetchone()[0]
                        if b:
                            blanks[c] = b
                print(f"  blank values: {blanks or 'none'}")

    print("\nThings to confirm from the output above:")
    print("  * MODIS `satellite` is Terra/Aqua (the build script splits on its first letter)")
    print("  * VIIRS `confidence` is l/n/h and MODIS is numeric 0-100")
    print("  * archive and nrt date ranges meet (or overlap slightly) and `version` differs (xxx vs xxxNRT)")
    print("  * `type` exists: 0 = vegetation fire (kept), 1 volcano, 2 static source, 3 offshore (dropped)")


if __name__ == "__main__":
    main()
