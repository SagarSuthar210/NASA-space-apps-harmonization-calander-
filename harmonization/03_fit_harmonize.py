#!/usr/bin/env python3
"""Step 3: learn f(VIIRS cell-days) -> MODIS-equivalent cell-days, validate it, apply it.

Training pairs  : one row per (tile, month) where both sensors were observing,
                  standard-processing data only (NRT months are excluded).
                  x = VIIRS fire cell-days, y = MODIS (Terra+Aqua) fire cell-days.
Candidate models: raw (no correction), global ratio, per-calendar-month ratio,
                  block x month ratio (shrunk towards the national month ratio),
                  Poisson power-law  y ~ exp(a_month) * x^b.
Validation      : leave-one-year-out, forward split (train early / test late years),
                  and cross-sensor transfer (S-NPP fit applied to NOAA-20).
Key metrics     : block-month error/bias and *anomaly agreement*: does the
                  calibrated VIIRS flag the same unusual months as real MODIS,
                  measured against a pure-MODIS historical median?

Outputs (--out-dir): harmonized_tile_month.parquet, cv_results.csv, calibration.json, fig_*.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import VIIRS_PRIORITY


# =============================================================================
# models: all of them map x (VIIRS cell-days) to MODIS-equivalent cell-days,
# and all of them return 0 when x == 0.
# =============================================================================
class Raw:
    name = "raw"

    def fit(self, tr):
        return self

    def predict(self, df):
        return df["x"].to_numpy(float)

    def to_dict(self):
        return {"type": self.name}


class GlobalRatio:
    name = "global_ratio"

    def fit(self, tr):
        self.k = float(tr["y"].sum() / max(tr["x"].sum(), 1.0))
        return self

    def predict(self, df):
        return self.k * df["x"].to_numpy(float)

    def to_dict(self):
        return {"type": self.name, "k": self.k}


class MonthRatio:
    name = "month_ratio"

    def fit(self, tr):
        g = tr.groupby("cal_month")[["x", "y"]].sum()
        self.k_all = float(tr["y"].sum() / max(tr["x"].sum(), 1.0))
        self.k = (g["y"] / g["x"].where(g["x"] > 0)).dropna().to_dict()
        return self

    def predict(self, df):
        k = df["cal_month"].map(self.k).fillna(self.k_all).to_numpy(float)
        return k * df["x"].to_numpy(float)

    def to_dict(self):
        return {"type": self.name, "k_all": self.k_all, "k_by_month": {int(m): v for m, v in self.k.items()}}


class BlockMonthRatio:
    """k[block, month] = (sum_y + tau * k_national[month]) / (sum_x + tau).
    A block with little data falls back to the national month ratio."""
    name = "block_month_ratio"

    def __init__(self, tau=200.0):
        self.tau = tau

    def fit(self, tr):
        self.k_all = float(tr["y"].sum() / max(tr["x"].sum(), 1.0))
        nat = tr.groupby("cal_month")[["x", "y"]].sum()
        self.k_nat = (nat["y"] / nat["x"].where(nat["x"] > 0)).dropna().to_dict()
        blk = tr.groupby(["block_id", "cal_month"])[["x", "y"]].sum().reset_index()
        prior = blk["cal_month"].map(self.k_nat).fillna(self.k_all)
        blk["k"] = (blk["y"] + self.tau * prior) / (blk["x"] + self.tau)
        self.table = blk.set_index(["block_id", "cal_month"])["k"]
        return self

    def predict(self, df):
        idx = pd.MultiIndex.from_arrays([df["block_id"].to_numpy(), df["cal_month"].to_numpy()])
        k = self.table.reindex(idx).to_numpy(float)
        fallback = df["cal_month"].map(self.k_nat).fillna(self.k_all).to_numpy(float)
        return np.where(np.isnan(k), fallback, k) * df["x"].to_numpy(float)

    def to_dict(self):
        return {"type": self.name, "tau": self.tau, "k_all": self.k_all,
                "k_national_by_month": {int(m): v for m, v in self.k_nat.items()},
                "k_by_block_month": {f"{b}|{int(m)}": float(v) for (b, m), v in self.table.items()}}


class PoissonPower:
    """E[y] = exp(a_month + b*log(x)) for x > 0, fitted as a Poisson GLM (IRLS).
    The month intercepts make the calibrated total equal the MODIS total in every
    calendar month of the training years; b < 1 captures saturation at high counts."""
    name = "poisson_power"

    @staticmethod
    def _design(cal_month, x):
        X = np.zeros((len(x), 13))
        X[np.arange(len(x)), np.asarray(cal_month, int) - 1] = 1.0
        X[:, 12] = np.log(x)
        return X

    def fit(self, tr):
        t = tr[tr["x"] > 0]
        X, y = self._design(t["cal_month"].to_numpy(), t["x"].to_numpy(float)), t["y"].to_numpy(float)
        k0 = max(y.sum() / max(t["x"].sum(), 1.0), 1e-3)
        beta = np.r_[np.full(12, np.log(k0)), 1.0]
        for _ in range(60):
            eta = np.clip(X @ beta, -25, 25)
            mu = np.exp(eta)
            z = eta + (y - mu) / np.maximum(mu, 1e-9)
            XtW = X.T * mu
            new = np.linalg.solve(XtW @ X + 1e-6 * np.eye(13), XtW @ z)
            done = np.max(np.abs(new - beta)) < 1e-8
            beta = new
            if done:
                break
        present = np.unique(t["cal_month"].to_numpy()) - 1
        beta[[m for m in range(12) if m not in present]] = beta[present].mean()   # months never seen
        self.a, self.b = beta[:12], float(beta[12])
        # Rows with x == 0 but y > 0 (MODIS saw a cell-day VIIRS did not) are not in the GLM,
        # so rescale each calendar month so the calibrated total equals the MODIS total
        # over ALL training rows. f(0) stays 0.
        self.c = np.ones(12)
        raw = self._raw_predict(tr["cal_month"].to_numpy(), tr["x"].to_numpy(float))
        for m in range(1, 13):
            sel = tr["cal_month"].to_numpy() == m
            if sel.any() and raw[sel].sum() > 0:
                self.c[m - 1] = tr["y"].to_numpy(float)[sel].sum() / raw[sel].sum()
        return self

    def _raw_predict(self, cal_month, x):
        pred = np.zeros(len(x))
        pos = x > 0
        pred[pos] = np.exp(np.clip(self.a[cal_month[pos].astype(int) - 1] + self.b * np.log(x[pos]), -25, 25))
        return pred

    def predict(self, df):
        cm = df["cal_month"].to_numpy(int)
        return self._raw_predict(cm, df["x"].to_numpy(float)) * self.c[cm - 1]

    def to_dict(self):
        return {"type": self.name, "intercept_by_month": self.a.tolist(), "exponent": self.b,
                "month_scale": self.c.tolist()}


MODELS = [Raw, GlobalRatio, MonthRatio, BlockMonthRatio, PoissonPower]


# =============================================================================
# data prep
# =============================================================================
def make_pairs(df, sensor, target, retire=None):
    ok = df[sensor].notna() & df[target].notna() & ~df[f"{sensor}_nrt"] & ~df[f"{target}_nrt"]
    if target == "modis_both":
        ok &= df["modis_full"]                      # Terra and Aqua both operating
    if retire is not None:
        ok &= df["month"] < retire
    d = df.loc[ok, ["tile_id", "block_id", "month", "year"]].copy()
    d["cal_month"] = d["month"].dt.month
    d["x"] = df.loc[ok, sensor].astype(float)
    d["y"] = df.loc[ok, target].astype(float)
    return d[(d["x"] > 0) | (d["y"] > 0)].reset_index(drop=True)   # zero/zero rows carry no information


def baseline_median(df, target, start, end):
    """Block x calendar-month median of the real MODIS series over the pure-MODIS baseline."""
    m = df[(df["month"] >= start) & (df["month"] <= end) & df[target].notna()]
    if target == "modis_both":
        m = m[m["modis_full"]]
    b = m.groupby(["block_id", "month"])[target].sum().reset_index()
    b["cal_month"] = b["month"].dt.month
    return b.groupby(["block_id", "cal_month"])[target].median().rename("med").reset_index()


# =============================================================================
# scoring
# =============================================================================
def r2(y, p):
    sst = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / sst) if sst > 0 else np.nan


def anomaly_frame(d, med, min_med):
    g = d.groupby(["block_id", "month"])[["y", "pred"]].sum().reset_index()
    g["cal_month"] = g["month"].dt.month
    g = g.merge(med, on=["block_id", "cal_month"], how="inner")
    g = g[g["med"] >= min_med].copy()
    g["a_true"] = (g["y"] + 1) / (g["med"] + 1)      # +1 keeps empty medians finite
    g["a_pred"] = (g["pred"] + 1) / (g["med"] + 1)
    return g


def score(d, med, thr, min_med):
    y, p = d["y"].to_numpy(), d["pred"].to_numpy()
    out = {"n_tile_months": len(d),
           "tile_mae": float(np.mean(np.abs(p - y))),
           "tile_corr_log": float(np.corrcoef(np.log1p(y), np.log1p(p))[0, 1]) if len(y) > 2 else np.nan}
    for lvl, keys in (("block", ["block_id", "month"]), ("national", ["month"])):
        g = d.groupby(keys)[["y", "pred"]].sum()
        out[f"{lvl}_wmape"] = float(np.abs(g["pred"] - g["y"]).sum() / g["y"].sum())
        out[f"{lvl}_bias"] = float(g["pred"].sum() / g["y"].sum() - 1)
        out[f"{lvl}_r2"] = r2(g["y"].to_numpy(), g["pred"].to_numpy())
    a = anomaly_frame(d, med, min_med)
    out["n_anom_block_months"] = len(a)
    if len(a) > 5:
        hi_t, hi_p = a["a_true"] >= thr, a["a_pred"] >= thr
        tp = float((hi_t & hi_p).sum())
        prec, rec = tp / max(hi_p.sum(), 1), tp / max(hi_t.sum(), 1)
        out["anom_spearman"] = float(a["a_true"].corr(a["a_pred"], method="spearman"))
        out["anom_within25"] = float(((a["a_pred"] / a["a_true"] - 1).abs() <= 0.25).mean())
        out["flag_precision"], out["flag_recall"] = prec, rec
        out["flag_f1"] = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return out


# =============================================================================
# experiments
# =============================================================================
def loyo(pairs, Model):
    parts = []
    for yr in sorted(pairs["year"].unique()):
        te, tr = pairs[pairs["year"] == yr], pairs[pairs["year"] != yr]
        if len(tr) and len(te):
            parts.append(te.assign(pred=Model().fit(tr).predict(te)))
    return pd.concat(parts, ignore_index=True)


def fit_predict(train, test, Model):
    return test.assign(pred=Model().fit(train).predict(test))


# =============================================================================
# application to the full tile-month table
# =============================================================================
def apply_models(df, models, target, retire):
    df = df.copy()
    cal = df["month"].dt.month.to_numpy()
    sensors = list(models)
    for s in sensors:
        tmp = pd.DataFrame({"block_id": df["block_id"].to_numpy(), "cal_month": cal,
                            "x": df[s].fillna(0).to_numpy(float)})
        df[f"equiv_{s}"] = np.where(df[s].notna(), models[s].predict(tmp), np.nan)

    n = len(df)
    v_eq, v_raw = np.full(n, np.nan), np.full(n, np.nan)
    v_sensor, v_nrt = np.full(n, "", dtype=object), np.zeros(n, bool)
    for s in reversed(sensors):                      # higher priority overwrites
        m = df[s].notna().to_numpy()
        v_eq[m] = df.loc[m, f"equiv_{s}"].to_numpy()
        v_raw[m] = df.loc[m, s].to_numpy()
        v_sensor[m] = s
        v_nrt[m] = df.loc[m, f"{s}_nrt"].to_numpy()

    modis = df[target].to_numpy(float).copy()
    if retire is not None:
        modis[(df["month"] >= retire).to_numpy()] = np.nan
    has_m, has_v = ~np.isnan(modis), ~np.isnan(v_eq)
    full = df["modis_full"].to_numpy() if target == "modis_both" else np.ones(n, bool)

    df["modis_cells"], df["viirs_cells"], df["viirs_sensor"] = modis, v_raw, v_sensor
    df["viirs_equiv"] = v_eq
    df["harmonized"] = np.where(has_m, modis, v_eq)
    df["source_flag"] = np.where(has_m, np.where(full, "modis_observed", "modis_terra_only"),
                                 np.where(has_v, "viirs_calibrated", "missing"))
    df["is_nrt"] = np.where(has_m, df[f"{target}_nrt"].to_numpy(), v_nrt)
    df["year_month"] = df["month"].dt.strftime("%Y-%m")
    return df


# =============================================================================
# plots
# =============================================================================
def fig_scatter(pairs, loyo_pred, sensor, model_name, path):
    raw = pairs.groupby(["block_id", "month"])[["x", "y"]].sum()
    cal = loyo_pred.groupby(["block_id", "month"])[["y", "pred"]].sum()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    lim = [1, max(raw["x"].max(), raw["y"].max()) * 1.5]
    for a, (xs, ys, ttl) in zip(ax, [(raw["x"], raw["y"], f"{sensor}: raw"),
                                      (cal["pred"], cal["y"], f"{sensor}: calibrated ({model_name}, leave-one-year-out)")]):
        m = (xs > 0) & (ys > 0)
        a.scatter(xs[m], ys[m], s=7, alpha=0.35)
        a.plot(lim, lim, "k--", lw=1)
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("VIIRS " + ("cell-days" if "raw" in ttl else "MODIS-equivalent cell-days"))
        a.set_title(ttl, fontsize=10)
    ax[0].set_ylabel("MODIS cell-days (2 deg block-month)")
    ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_timeseries(df, sensors, target, path):
    cols = [target] + sensors + [f"equiv_{s}" for s in sensors] + ["harmonized"]
    nat = df.groupby("month")[cols].sum(min_count=1)
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax[0].plot(nat.index, nat[target], label="MODIS (Terra+Aqua)", color="k", lw=1.3)
    for s in sensors:
        ax[0].plot(nat.index, nat[s], label=f"{s} raw", lw=1)
    ax[0].set_title("Raw monthly fire cell-days (note the jump when VIIRS starts)")
    ax[0].legend(ncol=3, fontsize=8)
    ax[1].plot(nat.index, nat[target], label="MODIS observed", color="k", lw=1.3)
    for s in sensors:
        ax[1].plot(nat.index, nat[f"equiv_{s}"], label=f"{s} -> MODIS-equivalent", lw=1)
    ax[1].set_title("After calibration the VIIRS series sits on the MODIS scale")
    ax[1].legend(ncol=3, fontsize=8)
    for a in ax:
        a.set_ylabel("cell-days / month (all tiles)")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_ratio(all_pairs, path):
    fig, ax = plt.subplots(len(all_pairs), 1, figsize=(9, 3.6 * len(all_pairs)), squeeze=False)
    for a, (s, pairs) in zip(ax[:, 0], all_pairs.items()):
        g = pairs.groupby("month")[["x", "y"]].sum()
        g = g[g["y"] > 0]
        ratio = (g["x"] / g["y"])
        data = [ratio[ratio.index.month == m].to_numpy() for m in range(1, 13)]
        a.boxplot([d if len(d) else [np.nan] for d in data])
        a.set_xticks(range(1, 13))
        a.set_xticklabels(list("JFMAMJJASOND"))
        a.axhline(1, color="grey", lw=0.8)
        a.set_ylabel(f"{s} / MODIS cell-days")
        a.set_title(f"{s}: how many VIIRS cell-days per MODIS cell-day, by calendar month (one point per year)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_anomaly(raw_pred, cal_pred, med, min_med, sensor, model_name, thr, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    for a, (d, ttl) in zip(ax, [(raw_pred, "uncorrected VIIRS vs MODIS-era median"),
                                 (cal_pred, f"calibrated ({model_name}) vs MODIS-era median")]):
        f = anomaly_frame(d, med, min_med)
        a.scatter(f["a_true"], f["a_pred"], s=7, alpha=0.35)
        lim = [0.05, max(f["a_true"].max(), f["a_pred"].max()) * 1.3]
        a.plot(lim, lim, "k--", lw=1)
        a.axhline(thr, color="r", lw=0.6); a.axvline(thr, color="r", lw=0.6)
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("anomaly from real MODIS  (month / historical median)")
        a.set_title(f"{sensor}: {ttl}", fontsize=9)
    ax[0].set_ylabel("anomaly computed from VIIRS")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--target", default="modis_both", choices=["modis_both", "modis_aqua", "modis_terra"],
                    help="MODIS series the VIIRS data is mapped onto (modis_aqua matches VIIRS overpass time)")
    ap.add_argument("--model", default="auto", choices=["auto"] + [m.name for m in MODELS])
    ap.add_argument("--split-year", type=int, default=2020, help="forward test: train < year, test >= year")
    ap.add_argument("--baseline-start", default="2002-07", help="first month with Terra+Aqua")
    ap.add_argument("--baseline-end", default="2011-12", help="last pure-MODIS month before VIIRS")
    ap.add_argument("--anomaly-threshold", type=float, default=1.5)
    ap.add_argument("--min-median", type=float, default=20.0,
                    help="ignore block-months whose historical median is below this many cell-days")
    ap.add_argument("--modis-retire", default=None,
                    help="YYYY-MM: pretend MODIS ended here (fit only on earlier data; later months use VIIRS)")
    args = ap.parse_args()

    work, out = Path(args.work_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(work / "tile_month.parquet")
    df["month"] = pd.to_datetime(df["month"])
    retire = pd.Timestamp(args.modis_retire + "-01") if args.modis_retire else None
    target = args.target
    sensors = [s for s in VIIRS_PRIORITY if s in df.columns and df[s].notna().any()]
    print(f"target: {target}   VIIRS sensors: {sensors}   retire: {args.modis_retire}")

    med = baseline_median(df, target, pd.Timestamp(args.baseline_start + "-01"),
                          pd.Timestamp(args.baseline_end + "-01"))
    print(f"baseline medians for {len(med):,} (block, calendar-month) cells")

    pairs = {s: make_pairs(df, s, target, retire) for s in sensors}
    for s in sensors:
        p = pairs[s]
        print(f"{s}: {len(p):,} non-empty tile-month pairs, "
              f"{p['month'].min():%Y-%m} -> {p['month'].max():%Y-%m}, "
              f"raw VIIRS/MODIS total ratio {p['x'].sum() / p['y'].sum():.2f}")
    sensors = [s for s in sensors if len(pairs[s]) > 50]
    if not sensors:
        raise SystemExit("Not enough overlapping VIIRS/MODIS months to fit anything.")

    rows, preds = [], {}
    sc = lambda d: score(d, med, args.anomaly_threshold, args.min_median)

    for s in sensors:
        p = pairs[s]
        for M in MODELS:
            d = loyo(p, M)
            preds[(s, M.name)] = d
            rows.append({"experiment": "leave_one_year_out", "sensor": s, "model": M.name, **sc(d)})
        split = max(args.split_year, int(p["year"].min()) + 3)
        tr, te = p[p["year"] < split], p[p["year"] >= split]
        if len(tr) > 50 and len(te) > 50:
            for M in MODELS:
                rows.append({"experiment": f"forward_train<{split}", "sensor": s, "model": M.name,
                             **sc(fit_predict(tr, te, M))})

    for src, dst in (("snpp", "noaa20"), ("noaa20", "noaa21")):
        if src in pairs and dst in pairs and len(pairs[src]) > 50 and len(pairs[dst]) > 50:
            if src == "snpp":
                split = args.split_year
                tr, te = pairs[src][pairs[src]["year"] < split], pairs[dst][pairs[dst]["year"] > split]
            else:
                tr, te = pairs[src], pairs[dst]
            if len(tr) > 50 and len(te) > 50:
                for M in MODELS:
                    rows.append({"experiment": f"transfer_{src}_to_{dst}", "sensor": dst, "model": M.name,
                                 **sc(fit_predict(tr, te, M))})

    res = pd.DataFrame(rows)
    res.to_csv(out / "cv_results.csv", index=False)
    show = ["model", "block_wmape", "block_bias", "block_r2", "national_wmape", "national_bias",
            "tile_corr_log", "anom_spearman", "anom_within25", "flag_f1"]
    for (exp, s), g in res.groupby(["experiment", "sensor"], sort=False):
        print(f"\n--- {exp} | {s} ---")
        print(g[show].to_string(index=False, float_format=lambda v: f"{v:7.3f}"))

    # ---- choose + fit final models on all standard-processing overlap data ----
    final, chosen = {}, {}
    for s in sensors:
        if args.model == "auto":
            r = res[(res["experiment"] == "leave_one_year_out") & (res["sensor"] == s) & (res["model"] != "raw")].copy()
            r["rank"] = r["block_wmape"] + r["block_bias"].abs()
            name = r.sort_values("rank").iloc[0]["model"]
        else:
            name = args.model
        chosen[s] = name
        final[s] = next(M for M in MODELS if M.name == name)().fit(pairs[s])
    print("\nselected models:", chosen)

    # ---- apply to the whole table -----------------------------------------
    hz = apply_models(df, final, target, retire)
    cols = ["tile_id", "lat", "lon", "block_id", "year_month", "modis_cells", "viirs_cells", "viirs_sensor",
            "viirs_equiv", "harmonized", "source_flag", "is_nrt"]
    hz[cols].to_parquet(out / "harmonized_tile_month.parquet", index=False)
    with open(out / "calibration.json", "w") as fh:
        json.dump({"target": target, "retire": args.modis_retire,
                   "models": {s: final[s].to_dict() for s in sensors}}, fh)

    # continuity check across sensors (does the S-NPP -> NOAA-20 hand-over jump?)
    if "snpp" in sensors and "noaa20" in sensors:
        both = hz[hz["snpp"].notna() & hz["noaa20"].notna() & ~hz["snpp_nrt"] & ~hz["noaa20_nrt"]]
        if len(both):
            a, b = both["equiv_snpp"].sum(), both["equiv_noaa20"].sum()
            print(f"S-NPP vs NOAA-20 MODIS-equivalent totals where both exist: {a:,.0f} vs {b:,.0f} "
                  f"(NOAA-20 / S-NPP = {b / a:.3f})")

    # ---- figures ---------------------------------------------------------------
    for s in sensors:
        fig_scatter(pairs[s], preds[(s, chosen[s])], s, chosen[s], out / f"fig_scatter_{s}.png")
        fig_anomaly(preds[(s, "raw")], preds[(s, chosen[s])], med, args.min_median, s, chosen[s],
                    args.anomaly_threshold, out / f"fig_anomaly_{s}.png")
    fig_timeseries(hz, sensors, target, out / "fig_timeseries_national.png")
    fig_ratio(pairs, out / "fig_ratio_by_month.png")

    print("\nsource_flag counts:", hz["source_flag"].value_counts().to_dict())
    print("saved to", out.resolve())


if __name__ == "__main__":
    main()
