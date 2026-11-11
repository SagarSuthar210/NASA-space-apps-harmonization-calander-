#!/usr/bin/env python3
"""Step 4 (quick check): do the most recent months look sensible next to history?

Reads outputs/harmonized_tile_month.parquet, sums all tiles per month, and for the last
N months prints the harmonized value, where it ranks among the same calendar month in
earlier years, and whether it came from NRT data. The NRT months are the ones the app's
"current month vs history" view depends on, so a wildly low or high value here is a red flag.

    python 04_sanity_recent.py
    python 04_sanity_recent.py --months 12
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--months", type=int, default=10)
    args = ap.parse_args()

    h = pd.read_parquet(Path(args.out_dir) / "harmonized_tile_month.parquet",
                        columns=["year_month", "modis_cells", "viirs_equiv", "harmonized", "is_nrt"])
    nat = h.groupby("year_month").agg(
        harmonized=("harmonized", lambda s: s.sum(min_count=1)),
        modis=("modis_cells", lambda s: s.sum(min_count=1)),
        viirs_equiv=("viirs_equiv", lambda s: s.sum(min_count=1)),
        nrt=("is_nrt", "any"))
    nat["year"] = nat.index.str[:4].astype(int)
    nat["cal"] = nat.index.str[5:].astype(int)
    nat = nat[nat["harmonized"].notna()]

    rows = []
    for ym in nat.index[-args.months:]:
        r = nat.loc[ym]
        hist = nat[(nat["cal"] == r["cal"]) & (nat["year"] < r["year"]) & (nat["year"] >= 2003)]["harmonized"]
        med = hist.median()
        rows.append({
            "month": ym, "harmonized": round(r["harmonized"]), "MODIS": round(r["modis"]) if pd.notna(r["modis"]) else "-",
            "VIIRS_equiv": round(r["viirs_equiv"]) if pd.notna(r["viirs_equiv"]) else "-",
            "hist_median": round(med), "x_median": round(r["harmonized"] / med, 2) if med > 0 else float("nan"),
            "rank_in_history": f"{(hist < r['harmonized']).mean():.0%}", "NRT": "yes" if r["nrt"] else "",
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nrank_in_history = share of earlier years (2003+) whose same calendar month was LOWER.")
    print("Look for: NRT months whose value is near 0, or far outside the range of earlier years,")
    print("while MODIS / VIIRS_equiv for the same months look normal -> NRT undercounting.")


if __name__ == "__main__":
    main()
